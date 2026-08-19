# Digital Human Video Enhancer

AI-powered tool that automatically inserts **b-roll footage** and **motion graphics** into talking-head / digital human videos, guided by SRT subtitles.

## What it does

1. Reads the SRT subtitle file (or transcribes via faster-whisper)
2. AI (DeepSeek) analyzes the script and plans insert points
3. Fetches relevant b-roll from Pexels / Pixabay (with real-footage filtering via Gemini)
4. Generates motion graphics (bullet lists, number emphasis, chart animations)
5. Composites everything onto the original video, preserving the original audio track

## Usage

```bash
# Full pipeline
python digital_human.py video.mp4 --srt subtitles.srt

# Plan only (no rendering, just outputs plan.json)
python digital_human.py video.mp4 --srt subtitles.srt --plan-only

# Without subtitles (auto-transcribe)
python digital_human.py video.mp4
```

## Setup

1. Copy `config.example.toml` to `config.toml`
2. Fill in API keys:
   - `llm_api_key` — DeepSeek API key (for insert planning)
   - `pexels_api_keys` — Pexels API key (for b-roll search)
   - `pixabay_api_keys` — Pixabay API key (optional, more b-roll sources)
   - `gemini_api_key` — Google Gemini API key (for real-footage classification)
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Ensure `ffmpeg` is on PATH

## Output

Results go to `output/digital_human_<timestamp>/`:
- `*_enhanced.mp4` — the final video
- `plan.json` — AI insert plan (reviewable / editable for re-runs)

## Motion Graphics Types

- **bullets** — animated bullet list (items appear one by one)
- **number** — large number/data emphasis with scale animation
- **chart** — line chart with animated "growth" effect

## Cost

~¥0.03 per video (1× DeepSeek planning + ~25× Gemini classify calls + stock searches).
