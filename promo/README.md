# QTS promo videos

Two promo films for QTS, English and Simplified Chinese (1920×1080, 60 fps, about 2:40–3:00), plus covers, subtitles
and upload texts. Every number in the films is traced in `SOURCES.md`; upload texts and résumé lines are in
`DESCRIPTION.md`.

The renderer is a small compositor of its own (Python + skia + PyAV + ffmpeg): scenes draw vector graphics, the
model's own maps and the product's own masked / replaced footage; footage frames and boxes are matched by PTS.

## Layout

| Path | What |
|---|---|
| `src/script.py` | narration lines (EN / ZH), voices |
| `src/tts.py` | edge-tts → `work/tts/<lang>/` (mp3 + word timings, cached) |
| `src/film.py` | scene timing from the narration, subtitles (cue splitting, timing from word boundaries) |
| `src/scenes.py` | the eleven scenes |
| `src/kit.py`, `src/media.py` | drawing kit (palette, fonts, shapes); PTS-indexed footage access, privacy blur, redaction |
| `src/audio.py` | synthesized score + sound effects, ducking, loudness normalisation to −14 LUFS |
| `src/render.py` | plan / stills / video / audio |
| `src/cover.py`, `src/fonts.py` | covers; static font instances |
| `prep/` | data preparation, run in the yolo-ocr checkout (CPU only) |
| `work/`, `out/` | generated, not in git |

## Rebuild

The footage, evaluation sets, runs and weights live in the yolo-ocr checkout (not in git), so rendering runs on the
machine that has it. `QTS_REPO` points at that checkout (default `~/Codes/yolo-ocr`); `promo/` can sit anywhere.

```bash
# environment (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python skia-python numpy av opencv-python-headless scipy pillow fonttools edge-tts

# fonts: Inter[opsz,wght].ttf, JetBrainsMono[wght].ttf (Google Fonts, OFL) and NotoSansCJKsc-{Regular,Medium,Bold,Black}.otf into work/fonts
.venv/bin/python src/fonts.py work/fonts

# data preparation, from the yolo-ocr checkout with its own .venv (W = absolute path of promo/work)
python promo/prep/dump_maps.py --video data/eval_src/yt_J6ZHrNRN6UQ/src.mp4 --query "Bill's Mun Rocket" --start 141 --end 150 --out $W/maps/ksp_bill.npz
bash promo/prep/fuzzy.sh $W/fuzzy
bash promo/prep/mask_windows.sh $W/e2e
python promo/prep/case_compare.py $W/case_compare.json
PYTHONPATH=src .venv-ocr/bin/python -m qts.eval.ocr_worker --images data/eval/case_p2_tneg/frames/f006184.png --cpu --out $W/ocr/f006184.jsonl
python promo/prep/ksp_iou.py $W/ksp_iou.json ksp_a
python promo/prep/train_curve.py runs/qts_s3/train.log $W/train_curve.json
python tools/synth/preview.py --out $W/synth/deg --n 40 --T 2 --seed 100
python tools/synth/preview.py --out $W/synth/clean --n 12 --T 2 --seed 100 --clean
bash promo/prep/codec_demo.sh $W clip_00108

# narration (network), then render
.venv/bin/python src/tts.py en && .venv/bin/python src/tts.py zh
nice -n 19 .venv/bin/python src/render.py en plan                  # timeline + subtitle cues
nice -n 19 .venv/bin/python src/render.py en stills --every 4      # storyboard stills in work/render/en/stills
nice -n 19 .venv/bin/python src/render.py en video --jobs 8        # out/qts_promo_en.mp4 + .srt
nice -n 19 .venv/bin/python src/render.py zh video --jobs 8
nice -n 19 .venv/bin/python src/render.py zh audio                 # re-mix audio only, re-mux onto work/render/zh/video.mp4
.venv/bin/python src/cover.py                                      # out/cover_en.jpg, out/cover_zh.jpg
```

`render.py video` renders 8-second chunks in parallel (libx264 CRF 16, BT.709), concatenates them, mixes the audio
(narration + synthesized score ducked by 11 dB under the voice + effects), normalises it to −14 LUFS (gain + peak
limiter, then two-pass linear `loudnorm`) and writes the SRT next to the MP4.

## Checks before release

```bash
ffprobe -v error -show_entries stream=width,height,r_frame_rate,nb_frames,codec_name -show_entries format=duration out/qts_promo_en.mp4
ffmpeg -i out/qts_promo_en.mp4 -af ebur128=peak=true -f null - 2>&1 | tail -12
ffmpeg -i out/qts_promo_en.mp4 -vf "fps=0.5,scale=480:-1,tile=4x4" work/qa/en_%02d.jpg     # contact sheets, 2 s apart
```

Look at every sheet for the banned name (it must never be readable), the video platform's watermark, account names,
text overflow and black frames.
