# -*- coding: utf-8 -*-
"""
数字人视频增强:AI 按 SRT 判断位置,在口播主轴上全屏切入 b-roll / Motion Graphics。

数据流:
  数字人 mp4 + SRT
    → AI 读带时间戳的全文,产出"插入计划"(在哪一段插什么)
    → broll: 走现有图库搜索+真实性/相关性判定;bullets/number/chart: 生成动效
    → MoviePy 合成:插入片段全屏盖住数字人,**原声全程不断**
    → 烧字幕 → 输出

用法:
  python digital_human.py <视频> --srt <字幕.srt>        # 全流程出片
  python digital_human.py <视频> --srt <字幕.srt> --plan-only   # 只出插入计划,不渲染
  python digital_human.py <视频>                          # 无SRT时 faster_whisper 兜底转录
  可选: --no-subtitle 不烧字幕

设计要点:
  · 数字人是主轴,插入只"盖画面"不动音频 —— 所以口播绝不会断。
  · 插入位置必须落在 SRT 句子边界,不切半句。
  · 图表/数字只用口播里真实出现过的数据,不编造(沿用项目既有原则)。
"""
import os
import sys
import json
import time
import argparse
import traceback
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from loguru import logger  # noqa: E402

# —— 插入规则(写进 prompt 同时在代码里硬校验,双保险)——
MIN_INSERT = 2.0          # 单段最短(秒)
MAX_INSERT = 5.0          # 单段最长
MIN_GAP = 3.0             # 相邻插入最小间隔
MAX_COVERAGE = 0.45       # 插入总时长上限占比(保数字人主体地位)
FONT_PATH = "resource/fonts/STHeitiMedium.ttc"


# ══════════════════════════════════════════════════════════════════════════
# SRT 读取(优先用户提供;无则 faster_whisper 兜底)
# ══════════════════════════════════════════════════════════════════════════
def _srt_time_to_sec(t: str) -> float:
    t = t.strip().replace(".", ",")
    hh, mm, rest = t.split(":")
    ss, ms = rest.split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def _strip_direction_tags(text: str) -> str:
    """
    去掉数字人 TTS 的语气标记([curious] / [sighs] / (laughs) 之类)。
    这些是给合成引擎看的提示词,不是台词 —— 留着会被当成正文烧进字幕、
    也会污染 AI 判断插入点时读到的语义。
    """
    import re
    text = re.sub(r"[\[(（【][^\])）】]{0,24}[\])）】]", " ", text or "")
    return " ".join(text.split())


def load_subtitles(video_path: str, srt_path: str = "") -> list:
    """返回 [{'idx','start','end','text'}, ...]"""
    from app.services import subtitle as sub

    if not srt_path:
        # 兜底:转录。准确度不如人工 SRT(术语/品牌名/数字易错),仅作没有字幕时的应急。
        logger.warning("未提供 --srt,改用 faster_whisper 转录(术语/数字可能有误差)")
        srt_path = os.path.join(PROJECT_ROOT, "storage", "_dh_auto.srt")
        os.makedirs(os.path.dirname(srt_path), exist_ok=True)
        audio_tmp = os.path.join(PROJECT_ROOT, "storage", "_dh_audio.mp3")
        from app.services import video as vsvc
        import subprocess
        ff = vsvc.get_ffmpeg_binary()
        subprocess.run([ff, "-y", "-i", video_path, "-vn", "-ar", "16000", "-ac", "1",
                        audio_tmp, "-loglevel", "error"], check=True, timeout=600)
        sub.create(audio_tmp, srt_path)

    if not os.path.isfile(srt_path):
        raise FileNotFoundError(f"找不到字幕文件: {srt_path}")

    rows = sub.file_to_subtitles(srt_path)
    out = []
    for idx, times, text in rows:
        if "-->" not in times:
            continue
        a, b = times.split("-->")
        clean = _strip_direction_tags(text)
        if not clean:
            continue
        out.append({
            "idx": idx,
            "start": _srt_time_to_sec(a),
            "end": _srt_time_to_sec(b),
            "text": clean,
        })
    if not out:
        raise ValueError(f"字幕文件解析为空: {srt_path}")
    return out


# ══════════════════════════════════════════════════════════════════════════
# AI 规划插入点
# ══════════════════════════════════════════════════════════════════════════
def plan_inserts(subs: list, video_duration: float) -> list:
    from app.services import llm

    lines = "\n".join(
        f"[{s['idx']}] {s['start']:.1f}-{s['end']:.1f}s | {s['text']}" for s in subs
    )
    budget = video_duration * MAX_COVERAGE

    prompt = f"""You are a senior short-form video editor. Below is the timed transcript of a
talking-head (digital presenter) video, {video_duration:.1f} seconds long.

Your job: decide WHERE to cut away from the presenter to a full-screen insert, and WHAT to show.

⚠️ CRITICAL JSON RULE: inside any JSON string value, NEVER use ASCII double quotes " —
use single quotes ' instead. Unescaped " breaks parsing.

INSERT TYPES (choose the one that fits what is being said):
- "broll"   : real stock footage. Give a short English search query of a FILMABLE scene
              (e.g. 'trader looking at stock charts', 'person using banking app on phone').
              Use for concrete things/places/actions.
- "bullets" : a list of points popping up one by one. Use ONLY when the speaker enumerates
              steps/tips/risks. Provide 2-4 SHORT items (max ~5 words each) + a short label.
- "number"  : one big number emphasised. Use when a specific figure/amount/percentage is
              spoken. Provide 'value' (the figure as spoken) + short 'label'.
- "chart"   : a growing line chart. Use ONLY when a trend/rise/fall over time is described.
              Provide 'points' (4-7 numbers showing the SHAPE of the trend) + 'label'.

LANGUAGE RULE:
The transcript language determines the text language for motion graphics.
- "broll" queries stay in ENGLISH (stock footage APIs need English keywords).
- "bullets" items, "number" label, "chart" label: write in THE SAME LANGUAGE as the transcript.
  For example, if the transcript is in Indonesian, write items/labels in Indonesian.

STRICT RULES:
1. You MUST produce at least 5 inserts. Spread them throughout the video.
   Insert where it helps: concrete nouns, data, enumerations, trends, actions described.
   KEEP THE PRESENTER (no insert) for: greetings, self-introduction, and the closing call-to-action.
   For a ~60s video, 5-7 inserts is ideal.
2. Each insert lasts {MIN_INSERT}-{MAX_INSERT} seconds.
3. Leave at least {MIN_GAP}s of presenter between two inserts. Never chain inserts back to back.
4. TOTAL insert time must not exceed {budget:.0f} seconds (the presenter must stay the main subject).
5. start/end MUST match subtitle line boundaries from the list below — never cut mid-sentence.
6. NEVER invent data. 'number' must be a figure actually spoken. 'chart' points only describe
   the SHAPE of a trend that is actually described. If no real figure is spoken, don't use
   'number'/'chart'.
7. Prefer "broll" for most inserts; use motion graphics only where they truly add clarity.

TRANSCRIPT:
{lines}

Return ONLY valid JSON:
{{
  "inserts": [
    {{"start": 5.2, "end": 8.0, "type": "broll", "query": "trader looking at charts", "reason": "why"}},
    {{"start": 14.0, "end": 18.0, "type": "bullets", "label": "Sebelum deposit",
      "items": ["Periksa lisensi", "Cek ulasan pengguna"], "reason": "why"}},
    {{"start": 24.0, "end": 27.0, "type": "number", "value": "5.8 Crore", "label": "kerugian penipuan", "reason": "why"}},
    {{"start": 33.0, "end": 37.0, "type": "chart", "label": "USD/INR", "points": [1,2,1.5,3,4], "reason": "why"}}
  ]
}}"""

    print(f"\n🤖 AI 规划插入点(共 {len(subs)} 句字幕, 片长 {video_duration:.1f}s, "
          f"插入预算 ≤{budget:.0f}s)...")
    raw = llm._generate_response(prompt)
    data = _extract_json(raw)
    inserts = (data or {}).get("inserts", []) or []
    result = sanitize_inserts(inserts, subs, video_duration)
    if len(result) < 5:
        logger.warning(f"AI 只规划了 {len(result)} 个插入(要求>=5),素材可能不够丰富")
    return result


def _extract_json(text: str):
    """LLM 回复可能裹 ```json``` 或夹带说明文字,逐级降级解析。"""
    import re
    if not text:
        return None
    cleaned = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip(), flags=re.M)

    candidates = [cleaned]
    m = re.search(r"\{[\s\S]*\}", cleaned)      # 从夹带文字里抠出最外层 {}
    if m:
        candidates.append(m.group(0))

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    logger.error(f"插入计划 JSON 解析失败,原始前300字符: {cleaned[:300]!r}")
    return None


def sanitize_inserts(inserts: list, subs: list, video_duration: float) -> list:
    """
    代码侧硬校验 —— 不能只靠 prompt 约束。LLM 常见越界:时长超标、首尾越界、
    互相重叠、总覆盖率过高。这里统一夹紧,保证成片一定可用。
    """
    bounds = sorted({round(s["start"], 2) for s in subs} | {round(s["end"], 2) for s in subs})

    def snap(t):
        return min(bounds, key=lambda b: abs(b - t)) if bounds else t

    cleaned, budget = [], video_duration * MAX_COVERAGE
    used = 0.0
    for ins in sorted(inserts, key=lambda x: float(x.get("start", 0) or 0)):
        try:
            st, en = float(ins.get("start")), float(ins.get("end"))
        except (TypeError, ValueError):
            continue
        st, en = snap(st), snap(en)
        st = max(0.0, st)
        en = min(video_duration, en)
        dur = en - st
        if dur < MIN_INSERT:
            continue
        if dur > MAX_INSERT:
            # 超长要截断,但**必须回吸到字幕边界**——直接 st+MAX_INSERT 会落在句子
            # 中间,画面切回数字人时话说到一半,正是规则5要避免的。
            cap = st + MAX_INSERT
            fit = [b for b in bounds if st + MIN_INSERT <= b <= cap]
            en = max(fit) if fit else cap
            dur = en - st
        if cleaned and st - cleaned[-1]["end"] < MIN_GAP:   # 间隔不足则丢弃
            logger.info(f"丢弃插入 {st:.1f}s({ins.get('type')}): 与上一段间隔 <{MIN_GAP}s")
            continue
        if used + dur > budget:                  # 超预算就停
            logger.info(f"插入预算用尽({used:.1f}/{budget:.1f}s),丢弃其余 {ins.get('type')}")
            break
        ins = dict(ins, start=round(st, 2), end=round(en, 2))
        cleaned.append(ins)
        used += dur

    logger.info(f"插入计划: {len(cleaned)} 段, 合计 {used:.1f}s "
                f"({used / max(video_duration, 1) * 100:.0f}% 覆盖)")
    return cleaned


# ══════════════════════════════════════════════════════════════════════════
# 素材准备
# ══════════════════════════════════════════════════════════════════════════
def _fit_cover(clip, size):
    """按 cover 缩放裁切铺满目标画幅(不留黑边),与 combine_videos 的处理一致。"""
    tw, th = size
    scale = max(tw / clip.w, th / clip.h)
    clip = clip.resized(scale)
    return clip.cropped(x_center=clip.w / 2, y_center=clip.h / 2, width=tw, height=th)


def fetch_broll(query: str, duration: float, size, topic_text: str,
                used_urls: set, cooldown: set):
    """搜索→下载→真实性/相关性判定→cover 铺满。失败返回 (None, None)。"""
    from app.services import material
    from app.services import tagging
    from moviepy import VideoFileClip

    try:
        items = material.search_videos_multi(query, minimum_duration=int(max(2, duration)))
    except Exception as e:
        logger.warning(f"broll 搜索失败 '{query}': {e}")
        return None, None

    # 先挑非冷却候选(跨视频去重),不够再放宽 —— 沿用 providers 的两段式策略
    ordered = [i for i in items if i.url not in used_urls and i.url not in cooldown] + \
              [i for i in items if i.url not in used_urls and i.url in cooldown]

    for item in ordered[:8]:
        try:
            path = material.save_video(item.url)
            if not path or not os.path.isfile(path):
                continue
            if not tagging.classify_footage(path, topic=topic_text):
                logger.info(f"broll 判定不通过,换下一个: {os.path.basename(path)}")
                continue
            clip = VideoFileClip(path, audio=False)
            if clip.duration < duration:          # 太短则循环补足
                from moviepy import concatenate_videoclips
                n = int(duration / clip.duration) + 1
                clip = concatenate_videoclips([clip] * n)
            clip = clip.subclipped(0, duration)
            return _fit_cover(clip, size), item.url
        except Exception as e:
            logger.warning(f"broll 处理失败: {e}")
            continue
    return None, None


# ══════════════════════════════════════════════════════════════════════════
# 合成
# ══════════════════════════════════════════════════════════════════════════
def compose(video_path: str, inserts: list, out_path: str,
            srt_path: str = "", burn_subtitle: bool = True, subs: list = None):
    from moviepy import VideoFileClip, CompositeVideoClip
    from app.services import motion_graphics as mg
    from app.services import usage_history

    main = VideoFileClip(video_path)          # 保留原声
    size = (main.w, main.h)
    logger.info(f"数字人主轴: {main.w}x{main.h}, {main.duration:.1f}s")

    cooldown = set()
    try:
        cooldown = usage_history.get_cooldown_urls(8)
    except Exception:
        pass
    used_urls, recorded = set(), []

    overlays, opened = [], []
    for i, ins in enumerate(inserts, 1):
        st, en = ins["start"], ins["end"]
        dur = en - st
        kind = (ins.get("type") or "").lower()
        clip = None
        try:
            if kind == "broll":
                q = ins.get("query", "")
                clip, url = fetch_broll(q, dur, size, q, used_urls, cooldown)
                if url:
                    used_urls.add(url)
                    recorded.append(url)
                if clip is None:
                    logger.warning(f"[{i}] broll 无可用素材,跳过该插入: '{q}'")
                    continue
            else:
                clip = mg.build_clip(ins, dur, size=size, font_path=FONT_PATH)
        except Exception as e:
            logger.warning(f"[{i}] 插入生成失败({kind}),跳过: {e}")
            continue

        overlays.append(clip.with_start(st).with_duration(dur))
        opened.append(clip)
        logger.info(f"[{i}] {kind:8s} {st:6.1f}-{en:5.1f}s  "
                    f"{ins.get('query') or ins.get('label') or ins.get('value') or ''}")

    if not overlays:
        logger.warning("没有任何可用插入,输出等同原片")

    final = CompositeVideoClip([main] + overlays, size=size)
    final = final.with_audio(main.audio)      # 原声全程不断
    final = final.with_duration(main.duration)

    tmp_out = out_path
    clean_srt = ""
    if burn_subtitle and subs:
        clean_srt = os.path.join(os.path.dirname(out_path), "_clean.srt")
        _write_clean_srt(subs, clean_srt)
        tmp_out = out_path.replace(".mp4", "_nosub.mp4")

    from app.services.video import _write_videofile_with_codec_fallback, _get_effective_video_codec
    codec = _get_effective_video_codec()
    logger.info(f"渲染中(codec={codec})...")
    _write_videofile_with_codec_fallback(
        final, tmp_out, codec, fps=30, audio_codec="aac", threads=4, logger=None
    )
    for c in opened + [final, main]:
        try:
            c.close()
        except Exception:
            pass

    # 烧字幕:用 ffmpeg subtitles 滤镜,比 MoviePy 逐帧叠字快得多
    if tmp_out != out_path:
        _burn_srt(tmp_out, clean_srt, out_path)
        try:
            os.remove(tmp_out)
        except OSError:
            pass

    if recorded:
        try:
            seq = usage_history.reserve_video_seq()
            usage_history.record_stock_urls(recorded, seq, task_id="digital_human")
        except Exception as e:
            logger.warning(f"记录素材使用历史失败: {e}")
    return out_path


def _write_clean_srt(subs: list, path: str) -> str:
    """
    烧字幕必须用清洗过的 SRT —— ffmpeg 直接读原文件的话,[curious]/[sighs]
    这类 TTS 语气标记会原样烧进画面(实测踩过)。这里按已清洗的 subs 重写一份。
    """
    def fmt(t):
        h = int(t // 3600); m = int(t % 3600 // 60); sec = t % 60
        return f"{h:02d}:{m:02d}:{sec:06.3f}".replace(".", ",")

    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(subs, 1):
            block = "{}\n{} --> {}\n{}\n\n".format(
                i, fmt(s["start"]), fmt(s["end"]), s["text"]
            )
            f.write(block)
    return path


def _burn_srt(src: str, srt_path: str, dst: str):
    """ffmpeg 烧字幕。样式与现有成片一致:白字+黑描边+底部上移,避开动效内容区。"""
    import subprocess
    from app.services.video import get_ffmpeg_binary
    ff = get_ffmpeg_binary()
    # ffmpeg 的 subtitles 滤镜对 Windows 路径挑剔:转义盘符冒号和反斜杠
    esc = srt_path.replace("\\", "/").replace(":", "\\:")
    # Outline 必须是 1,不能用 2 —— libass 把 Outline 按 PlayRes 缩放(1080x1920 下约 6.7 倍),
    # Outline=2 会变成 ~13px 的粗黑描边;当一句字幕换行成 3 行时,相邻行的粗描边在行间隙里
    # 相互叠压,看上去像"错位重影文字"(深色背景上尤其明显,亮背景被画面内容盖住不易察觉)。
    # 实测:Outline=1 干净,Outline=2 必现重影。
    style = ("FontName=Arial,FontSize=9,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,"
             "Alignment=2,MarginV=60")
    cmd = [ff, "-y", "-i", src, "-vf", f"subtitles='{esc}':force_style='{style}'",
           "-c:a", "copy", "-c:v", _ffmpeg_codec(), dst, "-loglevel", "error"]
    logger.info("烧字幕中...")
    subprocess.run(cmd, check=True, timeout=1800)


def _ffmpeg_codec() -> str:
    from app.services.video import _get_effective_video_codec
    c = _get_effective_video_codec()
    return c if c else "libx264"


# ══════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="数字人视频增强:AI 插入 b-roll + Motion Graphics")
    ap.add_argument("video", help="数字人视频 mp4")
    ap.add_argument("--srt", default="", help="对应字幕(强烈建议提供,自带精确时间戳)")
    ap.add_argument("--plan-only", action="store_true", help="只出插入计划,不渲染")
    ap.add_argument("--no-subtitle", action="store_true", help="不烧字幕")
    args = ap.parse_args()

    video = os.path.abspath(args.video)
    if not os.path.isfile(video):
        raise SystemExit(f"找不到视频: {video}")

    from moviepy import VideoFileClip
    with VideoFileClip(video) as v:
        duration = v.duration

    print(f"\n{'='*60}")
    print(f"🎬 数字人视频增强")
    print(f"📼 {os.path.basename(video)}  ({duration:.1f}s)")
    print(f"{'='*60}")

    subs = load_subtitles(video, args.srt)
    print(f"📝 字幕 {len(subs)} 句")

    inserts = plan_inserts(subs, duration)
    if not inserts:
        raise SystemExit("AI 未产出任何可用插入点(见上方日志)")

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "output", f"digital_human_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    plan_file = os.path.join(out_dir, "plan.json")
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump({"video": video, "duration": duration, "inserts": inserts},
                  f, ensure_ascii=False, indent=2)

    total = sum(i["end"] - i["start"] for i in inserts)
    print(f"\n{'='*60}")
    print(f"📋 插入计划({len(inserts)} 段, 合计 {total:.1f}s = {total/duration*100:.0f}% 覆盖)")
    print(f"{'='*60}")
    for i, ins in enumerate(inserts, 1):
        detail = ins.get("query") or ins.get("value") or ins.get("label") or ""
        if ins.get("items"):
            detail = " / ".join(ins["items"])
        print(f"  [{i}] {ins['start']:6.1f}-{ins['end']:5.1f}s  {ins['type']:8s} {detail}")
        if ins.get("reason"):
            print(f"        └ {ins['reason'][:90]}")
    print(f"\n💾 {plan_file}")

    if args.plan_only:
        print("\n⏸  --plan-only: 未渲染。确认计划 OK 后去掉该参数即可出片。")
        return

    name = os.path.splitext(os.path.basename(video))[0]
    out_path = os.path.join(out_dir, f"{name}_enhanced.mp4")
    t0 = time.time()
    compose(video, inserts, out_path,
            srt_path=args.srt, burn_subtitle=not args.no_subtitle, subs=subs)
    print(f"\n✅ 完成 ({time.time()-t0:.0f}s) → {out_path}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code and e.code != 0:
            print(f"\n🛑 {e}")
    except Exception:
        traceback.print_exc()
