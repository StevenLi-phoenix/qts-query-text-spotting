# QTS: find a given string in video, frame by frame

English · [中文](README.zh-CN.md) · Weights: [Hugging Face](https://huggingface.co/Steven10429/qts-query-text-spotting)

<p align="center"><img src="docs/assets/hero_ksp.gif" width="560" alt="Top: an animated English subtitle; bottom: QTS tracks it frame by frame and replaces it with the Chinese translation"></p>
<p align="center"><sub>Query <code>Bill's Mun Rocket</code> → tracked corners → translation pasted in place. Footage: Kerbas, "Can you Beat KSP Science Mode in 10 Kerbal Days?" (YouTube).</sub></p>

QTS (query-conditioned text spotting) is one end-to-end network: give it a video frame and a string, and it returns
every place that string appears on screen as a four-corner box with a score. A tracker turns the boxes into per-frame
polygons that follow the text, so you can mask exactly that text, or paste a translation on top of an animated subtitle
at the same position, size, angle and perspective.

It was built for a concrete failure: a game recording was rejected three times by a video platform's moderation for a
banned player name that general-purpose OCR kept missing on blurred, overlapping and fast-moving 3D name plates.
QTS replaces "read everything, then search" with "look for this string", trained from scratch, and runs on the Neural
Engine of a Mac mini M4.

## Results

Final weights (step 180k), real recordings only; the OCR-pipeline baseline (RapidOCR detection + recognition + fuzzy
substring matching) is scored by the same code.

| | QTS | OCR pipeline |
|---|---:|---:|
| Animated subtitles, strict AP@IoU 0.7 | **0.999** | 0.114 |
| Animated subtitles, instances covered ≥ 90% | **99.6%** | 81.1% |
| Game recording, one-edit variants of the target name found | **93.3%** | 75.4% |
| Game recording, full pipeline (detect → track → margin): target instances covered ≥ 90% | **100%** (0 missed) | — |
| Corner error, mean / P90 (× text height), recording · subtitles | 0.098 / 0.149 · 0.089 / 0.151 | — |
| Latency per frame | **14 ms** (Mac mini M4 Neural Engine) | ~150 ms (GPU) |

- Model: 5.6M parameters, trained from scratch (no pretrained weights) for 180k steps on synthetic data only.
- Deployment: a whole word list is compiled into one Core ML graph (the frame encoder runs once, every query head
  stays on the Neural Engine): 1 query 22.5 ms per frame including I/O, 45 queries 210 ms (PyTorch on MPS: ~520 ms).
- Limits, measured: screen UI text and subtitles only. Street-scene and document text (LSVT, ICDAR 2015, HierText) is
  out of distribution, recall 0.28–0.53. Details in [Limits](#limits).

## How it works

- **Query by glyphs, not by a character set.** Each character of the query is rendered to a 32×32 bitmap with a fixed
  font stack and encoded by a small CNN + transformer, so any Unicode string works without a vocabulary.
- **Match, then locate.** A CSP backbone gives stride-4/8 features; an alignment head scores every cell against every
  query character (1×1 convolutions with the query as weights, softmax over characters + "no match"), an in-order
  chain check rewards the characters appearing in sequence, and an aggregator outputs a match map plus 12 geometry
  channels from which connected components decode into quads. No NMS, no recognition step.
- **Synthetic data, real evaluation.** Training clips are text rendered over game-video backgrounds (UI layouts,
  chat boxes, name plates, thrown/rotated/scaled subtitles, wrapped paragraphs), then degraded by real H.264 encoding.
  The query sampler produces positives and near-miss negatives (look-alike characters, swaps, other on-screen strings).
  A one-edit variant of a 6+ character string counts as a match; 3+ edits stay negative.
- **Hard lines before shipping.** Corner error, strict-IoU drop, frame-to-frame jitter and "covered ≥ 90% with the
  masking margin" are checked on hand-labelled frames of the real recordings, next to an independent OCR baseline.
- **Tracking.** ByteTrack-style association, gap filling, smoothing and motion-aware margins (`qts.track`), then
  polygon masking or homography text replacement (`qts.apply`).

Design spec: [`docs/DESIGN.md`](docs/DESIGN.md) (Chinese). Full usage, training and evaluation docs:
[`README.zh-CN.md`](README.zh-CN.md).

## Quick start

```bash
uv sync                                          # Python 3.12, torch 2.15 (CUDA build)
hf download Steven10429/qts-query-text-spotting final.pt --local-dir runs/qts_s3
python -m qts.video --video in.mp4 --ckpt runs/qts_s3/final.pt --query "PlayerName" --out out/dets.jsonl --device cuda
python -m qts.apply mask --video in.mp4 --pred out/dets.jsonl --out out/masked.mp4 --style mosaic
python -m qts.apply replace --video in.mp4 --pred out/dets.jsonl --out out/replaced.mp4 --replace "Bill's Mun Rocket=比尔的登月火箭"
```

### On a Mac (Core ML, Neural Engine)

```bash
deploy/mac/install.sh --prefix ~/qts              # venv (torch 2.7 + coremltools 9), weights and fonts from HF, sha256-checked
~/qts/bin/qts-spot --video in.mp4 --queries-file words.json --window 120:150 --out spot.jsonl
```

`qts-spot` (`python -m qts.spot`) is the pipeline contract: time windows in, final per-frame polygons out
(versioned JSONL, schema `qts.spot/1`), Core ML with automatic fallback to PyTorch.

## Limits

- Screen UI text and subtitles only (see above). Vertical stacked text is not in the training distribution.
- Strings shorter than 6 inked characters are matched exactly; add their variants as separate queries.
- Case-sensitive; queries up to 64 characters.
- ~14 px text has ~1 px corner error per side; masking relies on the default margin. Large 90°-rotated text gets loose boxes.
- Per-query cost: each extra query adds ~4.3 ms per frame on the Neural Engine. int8 does not pay off: weight-only int8
  is not faster, W8A8 is 5% faster but moves corners by ~2 px (P95), too much for 14 px text; deployment stays fp16.

## Repository

```
src/qts/        model, synthetic data, training, inference, tracking, masking / replacement, Core ML runtime, eval
configs/        training configs (configs/qts_work.yaml = final run)
tools/          data fetching, labelling, evaluation, Mac benchmark, demo scripts
deploy/mac/     Mac runtime installer
docs/DESIGN.md  specification
```

Data, weights and run outputs are not in git; weights, training logs, evaluation reports and labels are archived on
[Hugging Face](https://huggingface.co/Steven10429/qts-query-text-spotting).

## Credits

- Model design, training and evaluation: built with Claude Fable 5.2 (Anthropic) and Gemini (Google) as coding agents.
- Promo films (script, graphics, narration, music): Claude Opus 5.5 (Anthropic).
- Footage: "Can you Beat KSP Science Mode in 10 Kerbal Days?" by Kerbas (YouTube); War Thunder gameplay (Gaijin
  Entertainment), evaluation only.

## License

Code and weights: [MIT](LICENSE). The query-glyph fonts archived on Hugging Face keep their own licenses
(SIL OFL 1.1 for Noto, the Bitstream Vera license for DejaVu; texts in `fonts/LICENSES/`).
