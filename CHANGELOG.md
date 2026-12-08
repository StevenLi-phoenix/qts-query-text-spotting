# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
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
- Offline-only inference options: multi-scale (`--scales`) and chunk verification (`--verify chunks`).

### Changed
- Priorities set by the user: accurate boxes are the hard line, 16.6 ms per frame on a Mac mini M4 is the ideal, single-stage only, 1080p sources resized to the network input.
- Training config `configs/qts_work.yaml`: geometry loss weight 3, mixed-scale views weighted towards native scale, full KSP set in the in-loop eval.

### Fixed
- Wrapped pieces of a query count as positive spans (cross-line match).
- KSP subtitle ground truth includes the outline (project-wide box convention).
- Decode corner voting limited to cells within 3 text heights.
