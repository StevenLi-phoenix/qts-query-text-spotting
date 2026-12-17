# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- Credits for the model work (Claude Fable 5.2 + Gemini) and the promo films (Claude Opus 5.5): READMEs, the films' end card, upload texts.

### Changed
- Repository renamed from `yolo-ocr` to `qts-query-text-spotting` (same name as the Hugging Face repo).
- READMEs, design spec, promo films and upload texts no longer name the training GPU or the training time; the final-run scene shows steps, parameters, pretrained weights (0) and synthetic share (100 %).
- READMEs and résumé lines document `qts.spot` as a generic entry point; `deploy/mac/install.sh` installs to `~/qts` by default.

### Fixed
- IDF1 counted duplicate detections sharing a track id more than once per frame (IDF1 could exceed 1) (#2).
- Synthetic queries: a one-edit variant of on-screen text became a hard negative when the multi-edit fallback failed (#3).
- Training ended short without the final checkpoint / eval after a skipped non-finite step (#4).
- EMA conv weights stopped updating after the first in-training eval when `train.channels_last` was false on CUDA (#5).

## [0.1.0] - 2026-12-09

### Added
- MIT license for code and weights (`LICENSE`, `pyproject.toml`).
- Core ML runtime for a fixed query list (`qts.coreml_runtime`): `MultiQueryGraph` runs the frame encoder once and every query head on the Neural Engine; graphs cached by checkpoint, query list and size.
- `python -m qts.spot`: windows of a video in, final per-frame polygons out (schema `qts.spot/1`), Core ML or PyTorch backend with automatic fallback.
- Mac runtime installer `deploy/mac/install.sh` (pinned torch 2.7.0 / coremltools 9.0 / numpy 2.2.6, weights and glyph fonts from Hugging Face, sha256-checked) and `QTS_FONT_ROOT` for hosts without the Debian font paths.
- Project skeleton (`qts` package, uv env), shared data contracts (`src/qts/types.py`) and design spec (`docs/DESIGN.md`).
- JSON io for the contracts and the eval-set format (`src/qts/io.py`).
- Fetch scripts for fonts, text corpora, open-source game UI strings and the background clip library (`tools/fetch/`).
- Synthetic clip generator: game-UI layouts, subtitle animation, perspective blocks, wrapped paragraphs, x264 degradation, query sampler with near-miss negatives (`src/qts/synth/`).
- QTS model: CSP backbone, glyph query encoder, per-pixel alignment + aggregator head, quad geometry, NMS-free decode, losses, `qts.train` and `qts.infer`.
- In-order chain check head (zero-init, loads earlier weights) and chain loss; function-preserving widening; distillation (off by default).
- Scorer (`python -m qts.eval`): P/R/F1 at IoU 0.5/0.7, AP, masking coverage/spill, corner error, jitter, IDF1, false-positive rate by negative kind; OCR pipeline baseline; legacy converters.
- Case-video labelling toolkit (`tools/label/`) and subtitle-tracking eval tooling (`tools/label_sub/`); converters for LSVT, ICDAR2015 and HierText.
- Streaming video inference (`qts.video`), tracking with gap filling and smoothing (`qts.track`), polygon masking and homography text replacement (`qts.apply`).
- Single-graph CoreML export (`qts.model.export`) and Mac benchmark kit (`tools/bench_mac/`).
- `qts.video --input-size auto|native|WxH`: sources larger than the network input (default 1280x720) are shrunk before inference, quads are written in source pixels, resize is timed separately; tracker margin scales with frame height.
- `qts.apply export` (final polygons without rendering), whole-pipeline evaluator `tools/e2e_eval.py`, demo script `tools/e2e_demo.sh`, cross-query arbitration in the tracker.
- Single-graph Core ML export, Mac numerics/latency check and box comparison (`tools/bench_mac/export_single.py`, `bench_single_mac.py`, `compare_single.py`).
- Scorer: coverage with detections grown by a margin (`--margin-px`, `--extra-margins`), per-query box quality (`qts.eval.by_query`), variant hit rate (`qts.eval.fuzzy`).
- `README.md` with usage, semantics, results of the final weights and known limits.
- Synth config overrides from the training config (`data.generator_cfg`), more rotated captions in the last training phase.
- Offline-only inference options: multi-scale (`--scales`) and chunk verification (`--verify chunks`).
- Mixed training views (`data.views`): 640x640 crops plus whole-frame 736x1280 views with their own batch size, probability and augmentation.
- Synthetic captions: very large, very long and rotated lines as video-author overlays (`src/qts/synth/captions.py`), frame-level distribution tool (`tools/synth/dist.py`).
- One-command final evaluation with OCR baseline comparison and hard-line verdicts (`tools/final_eval.py`).
- Diagnostics (`tools/diag/`): per-query box quality, decode calibration grid, chain separation by edit kind, one-off match-bias shift.
- `train.keep_eval_ckpts`: weights of every in-loop evaluation are kept for checkpoint selection.
- Decode option `score_mode: core`: component score from the best half of its cells.

### Changed
- Priorities set by the user: accurate boxes are the hard line, 16.6 ms per frame on a Mac mini M4 is the ideal, single-stage only, 1080p sources resized to the network input.
- Training config `configs/qts_work.yaml`: geometry loss weight 3, mixed-scale views weighted towards native scale, full KSP set in the in-loop eval.
- Fuzzy matching (user decision): a query one edit away from an on-screen string of 6+ inked characters is a positive with that string's box (`sample_queries(fuzzy_min_len=6)`); the scorer leaves such queries out of the false positives (`--fuzzy-min-len`).
- Multi-edit negatives (`neg_kind` `multi_edit`): strings at least max(3, 20 % of the length) edits away from an on-screen string stay negatives, so fuzzy matching does not grow into "roughly similar".
- Training schedule shortened to 180k steps (plateau from 50k to 100k at high learning rate).
- Match loss uses symmetric focal weights (`focal_alpha` 0.5, was 0.25): real matches no longer sit below the 0.5 threshold.
- Decode scores components by their core cells by default (was the mean over all cells above `bin_thr`).
- Chain threshold is bounded to [0.002, 0.5]; both scales are logged.
- Pipeline defaults retuned to the final weights: track start score 0.4 (replace 0.6), margin 1.5 px at 720p + 5 % of the text height.
- `tools/final_eval.py`: hard line judged on hand-labelled queries only, coverage with the deployment margin, fuzzy convention by default.

### Fixed
- Wrapped pieces of a query count as positive spans (cross-line match).
- KSP subtitle ground truth includes the outline (project-wide box convention).
- Decode corner voting limited to cells within 3 text heights.
- In-loop evaluation with `eval_limit` scored queries of unpredicted images as misses (wrong `synth_heldout` numbers, wrong `best.pt` choice); the scorer is now cut to the predicted items.
- CoreML export graph divides by a floored embedding norm (0/0 NaN in fp16 on an all-zero cell).
- `qts.video`: frames without a timestamp get an extrapolated one instead of NaN.
- A changed configuration on `--resume` is logged as a diff and the previous `config.yaml` is kept.
- `qts.apply` scales `margin_px` by the video height (a 1080p source got two thirds of the intended margin); `build_traces` no longer quadratic in the frame count.
- `data/eval/ksp_subs`: the spans of "Bill" inside "Bill's Mun Rocket" (cut out by an even split, apostrophe included) are ignore spans.
- `tools/final_eval.py`: cache keys cover amp/device/checkpoint content, baselines carry metadata, OCR never starts behind the skip switch, cuDNN benchmark off for timing.
