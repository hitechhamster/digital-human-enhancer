# -*- coding: utf-8 -*-
"""
Motion Graphics(动态图形)生成:用代码产出"会动的图文",用于在数字人口播视频里
按 AI 规划的位置全屏切入。

三种形态(与用户选定一致):
  make_bullets_clip  要点列表逐条弹出   —— 讲"三个步骤/四个风险"时用
  make_number_clip   数字/数据强调      —— 讲具体金额、百分比时用
  make_chart_clip    走势图表动画       —— 讲汇率/金价/趋势时用(PIL 逐帧画折线"生长")

配色沿用项目新闻包装:深墨底 + WikiFX 品牌黄,保证和既有成片同一视觉体系。
走势图用 PIL 手绘而非 matplotlib:不引入 ~50MB 新依赖,且金融风(深底/涨跌色/网格)
比 matplotlib 默认学术样式更贴品牌调性。
"""
import os

import numpy as np
from loguru import logger
from moviepy import (
    ColorClip,
    CompositeVideoClip,
    ImageSequenceClip,
    TextClip,
)
from PIL import Image, ImageDraw

# —— 与 video.py 新闻包装同源的品牌配色 ——
INK_BG = "#16191c"          # 深墨底
ACCENT = "#1c3a5b"          # 墨蓝
BRAND_YELLOW = "#F2B705"    # WikiFX 品牌黄
TEXT_WHITE = "#FFFFFF"
TEXT_DIM = "#C7D0DA"
UP_GREEN = "#26a65b"
DOWN_RED = "#e2483d"

FPS = 30


def _hex_to_rgb(color: str) -> tuple:
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _bg_clip(size, duration):
    """深墨底背景 + 顶部品牌黄细条(和新闻包装呼应)。"""
    w, h = size
    base = ColorClip(size=size, color=_hex_to_rgb(INK_BG)).with_duration(duration)
    bar = (
        ColorClip(size=(w, max(6, int(h * 0.006))), color=_hex_to_rgb(BRAND_YELLOW))
        .with_duration(duration)
        .with_position(("center", int(h * 0.055)))
    )
    return [base, bar]


# ══════════════════════════════════════════════════════════════════════════
# 1) 要点列表逐条弹出
# ══════════════════════════════════════════════════════════════════════════
def make_bullets_clip(items, duration, size=(1080, 1920), font_path="", title=""):
    """
    items: ["Verify license", "Check reviews", ...]
    每条要点错开时间淡入,营造"逐条弹出"节奏。
    """
    w, h = size
    items = [str(i).strip() for i in (items or []) if str(i).strip()][:5]
    if not items:
        raise ValueError("make_bullets_clip: items 为空")

    layers = _bg_clip(size, duration)
    font_size = max(38, int(h * 0.032))
    title_size = max(44, int(h * 0.038))

    top = int(h * 0.30)
    if title:
        t = (
            TextClip(text=str(title).upper(), font=font_path, font_size=title_size,
                     color=BRAND_YELLOW, method="caption", size=(int(w * 0.82), None))
            .with_duration(duration)
            .with_position(("center", int(h * 0.20)))
        )
        layers.append(t)

    # 每条要点占一行:黄色圆点 + 文字,按 stagger 依次出现
    line_gap = int(h * 0.085)
    stagger = min(0.55, max(0.25, (duration * 0.5) / max(len(items), 1)))
    for idx, text in enumerate(items):
        start = min(idx * stagger, max(0.0, duration - 0.4))
        remain = max(0.4, duration - start)
        y = top + idx * line_gap

        dot = (
            ColorClip(size=(int(h * 0.012), int(h * 0.012)), color=_hex_to_rgb(BRAND_YELLOW))
            .with_duration(remain)
            .with_start(start)
            .with_position((int(w * 0.13), y + int(font_size * 0.45)))
        )
        line = (
            # text_align="left":要点必须左对齐,否则每行居中会和固定位置的圆点错开,
            # 左边缘参差不齐很难看。
            TextClip(text=text, font=font_path, font_size=font_size, color=TEXT_WHITE,
                     method="caption", text_align="left", horizontal_align="left",
                     size=(int(w * 0.66), None))
            .with_duration(remain)
            .with_start(start)
            .with_position((int(w * 0.19), y))
        )
        # 淡入让"弹出"更自然(MoviePy2 的 with_effects 在此版本对 TextClip 兼容性一般,
        # 用 crossfadein 风格的简单淡入:直接靠错开出现已足够,保持实现稳。)
        layers.extend([dot, line])

    return CompositeVideoClip(layers, size=size).with_duration(duration)


# ══════════════════════════════════════════════════════════════════════════
# 2) 数字 / 数据强调
# ══════════════════════════════════════════════════════════════════════════
def make_number_clip(value, label, duration, size=(1080, 1920), font_path=""):
    """
    value: "5.8 Crore" / "96.42" / "11.5%"
    label: "lost to scam" 之类的说明
    大字号数字居中 + 下方说明,顶部品牌黄条。
    """
    w, h = size
    value = str(value).strip()
    if not value:
        raise ValueError("make_number_clip: value 为空")

    layers = _bg_clip(size, duration)

    # 数字尽量大,但按字符数收敛,避免长数字撑出画面
    num_size = max(90, int(h * 0.115))
    if len(value) > 10:
        num_size = int(num_size * 0.72)
    elif len(value) > 6:
        num_size = int(num_size * 0.85)

    num = (
        TextClip(text=value, font=font_path, font_size=num_size, color=BRAND_YELLOW,
                 method="caption", size=(int(w * 0.86), None))
        .with_duration(duration)
        .with_position(("center", int(h * 0.40)))
    )
    layers.append(num)

    if label:
        lab = (
            TextClip(text=str(label), font=font_path, font_size=max(34, int(h * 0.028)),
                     color=TEXT_DIM, method="caption", size=(int(w * 0.78), None))
            .with_duration(duration)
            .with_position(("center", int(h * 0.53)))
        )
        layers.append(lab)

    return CompositeVideoClip(layers, size=size).with_duration(duration)


# ══════════════════════════════════════════════════════════════════════════
# 3) 走势图表动画(PIL 逐帧画折线"生长")
# ══════════════════════════════════════════════════════════════════════════
def _draw_chart_frame(points, progress, size, label, tmp_font=None):
    """画一帧:折线按 progress(0~1) 生长。返回 PIL Image。"""
    w, h = size
    img = Image.new("RGB", (w, h), _hex_to_rgb(INK_BG))
    d = ImageDraw.Draw(img)

    # 顶部品牌黄条
    d.rectangle([0, int(h * 0.055), w, int(h * 0.055) + max(6, int(h * 0.006))],
                fill=_hex_to_rgb(BRAND_YELLOW))

    # 绘图区
    x0, x1 = int(w * 0.12), int(w * 0.88)
    y0, y1 = int(h * 0.34), int(h * 0.62)

    # 网格
    grid = _hex_to_rgb("#2a2f35")
    for i in range(5):
        gy = y0 + (y1 - y0) * i / 4
        d.line([(x0, gy), (x1, gy)], fill=grid, width=2)

    vals = [float(p) for p in points]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0

    def xy(i, v):
        x = x0 + (x1 - x0) * (i / max(len(vals) - 1, 1))
        y = y1 - (y1 - y0) * ((v - lo) / span)
        return x, y

    # 折线生长:按 progress 取到第几段
    total_seg = max(len(vals) - 1, 1)
    grown = progress * total_seg
    line_color = _hex_to_rgb(UP_GREEN if vals[-1] >= vals[0] else DOWN_RED)

    pts = [xy(0, vals[0])]
    for i in range(1, len(vals)):
        if grown >= i:
            pts.append(xy(i, vals[i]))
        elif grown > i - 1:
            # 段内插值,让生长连续而非跳变
            frac = grown - (i - 1)
            xa, ya = xy(i - 1, vals[i - 1])
            xb, yb = xy(i, vals[i])
            pts.append((xa + (xb - xa) * frac, ya + (yb - ya) * frac))
            break
        else:
            break

    if len(pts) >= 2:
        d.line(pts, fill=line_color, width=max(5, int(h * 0.005)), joint="curve")
    # 线头圆点
    if pts:
        hx, hy = pts[-1]
        r = max(8, int(h * 0.007))
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=line_color)

    return img


def make_chart_clip(points, label, duration, size=(1080, 1920), font_path=""):
    """
    points: [1, 3, 2, 5, 4] —— 只用口播里真实出现过的走势,不编造具体价格。
    label:  "USD/INR" 之类的标题
    """
    w, h = size
    pts = [p for p in (points or []) if isinstance(p, (int, float))]
    if len(pts) < 2:
        raise ValueError("make_chart_clip: points 至少需要 2 个数值")

    n_frames = max(2, int(duration * FPS))
    # 前 80% 时间画完折线,后 20% 定格,读得清
    frames = []
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        progress = min(1.0, t / 0.8)
        frames.append(_draw_chart_frame(pts, progress, size, label))

    seq = ImageSequenceClip([np.array(f) for f in frames], fps=FPS)
    layers = [seq.with_duration(duration)]

    if label:
        lab = (
            TextClip(text=str(label).upper(), font=font_path,
                     font_size=max(44, int(h * 0.036)), color=BRAND_YELLOW,
                     method="caption", size=(int(w * 0.82), None))
            .with_duration(duration)
            .with_position(("center", int(h * 0.24)))
        )
        layers.append(lab)

    return CompositeVideoClip(layers, size=size).with_duration(duration)


# ══════════════════════════════════════════════════════════════════════════
# 统一入口:按 insert 计划里的 type 产出对应动效 clip
# ══════════════════════════════════════════════════════════════════════════
def build_clip(insert: dict, duration: float, size=(1080, 1920), font_path=""):
    """insert: plan_inserts 产出的一项。返回 MoviePy clip,失败抛异常由调用方降级。"""
    kind = (insert.get("type") or "").strip().lower()
    if kind == "bullets":
        return make_bullets_clip(insert.get("items"), duration, size, font_path,
                                 title=insert.get("label", ""))
    if kind == "number":
        return make_number_clip(insert.get("value"), insert.get("label", ""),
                                duration, size, font_path)
    if kind == "chart":
        return make_chart_clip(insert.get("points"), insert.get("label", ""),
                               duration, size, font_path)
    raise ValueError(f"build_clip: 未知 motion graphics 类型 {kind!r}")
