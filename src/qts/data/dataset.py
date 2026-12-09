"""Datasets and batching.

Sources of (frame, FrameLabel):

* ``synth``   - on-the-fly ``SynthGenerator(cfg, split).generate(rng, T)`` (default for training)
* ``evalset`` - a directory in the eval-set layout (``index.jsonl`` + ``frames/``) whose items carry a label
* ``fixed``   - an in-memory list of ready (frame, label, queries) triples (tests, over-fitting check)

For the first two, the view is augmented first and the queries are drawn afterwards from the augmented
label with ``sample_queries``, so visibility / truncation rules see exactly what is on screen.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from qts.data.augment import AugConfig, random_view
from qts.data.glyphs import GlyphRenderer, has_ink
from qts.data.targets import EncodeConfig, encode_sample
from qts.types import FrameLabel, QueryTarget

log = logging.getLogger(__name__)

Triple = tuple[np.ndarray, FrameLabel, list[QueryTarget]]


@dataclass
class ViewConfig:
    """One kind of training view of a mixed-view run (``DataConfig.views``).

    Every batch has exactly one view kind (so all its images share one size); the kind of step ``s`` is drawn
    from ``prob`` with a generator seeded by (``data.seed``, ``s``). ``aug`` holds overrides of the
    ``data.aug`` fields for this view (e.g. ``{p_warp: 0.1}``). ``mode: full`` takes the whole generated frame
    (see ``AugConfig.full``): there ``p_warp`` defaults to 0 and ``p_shrink`` is always 0, ``crop`` is unused.
    """

    name: str = ""
    mode: str = "crop"  # crop | full
    crop: tuple[int, int] | None = None  # (height, width) of a crop view; None = data.aug.crop
    batch_size: int = 16
    prob: float = 1.0  # relative weight (normalised over all views)
    aug: dict[str, Any] = field(default_factory=dict)

    def aug_config(self, base: AugConfig) -> AugConfig:
        """``data.aug`` with this view's mode, crop and overrides applied."""
        if self.mode not in ("crop", "full"):
            raise ValueError(f"view {self.name!r}: mode must be 'crop' or 'full', got {self.mode!r}")
        known = {f.name for f in fields(AugConfig)}
        bad = sorted(set(self.aug) - known)
        if bad:
            raise KeyError(f"view {self.name!r}: unknown aug keys {bad}")
        over = {k: tuple(v) if isinstance(v, list) else v for k, v in self.aug.items()}
        if self.mode == "full":
            over = {"p_warp": 0.0, **{k: v for k, v in over.items() if k not in ("full", "p_shrink", "crop")}}
            return replace(base, **{**over, "full": True, "p_shrink": 0.0})
        if self.crop is not None:
            over["crop"] = tuple(self.crop)
        return replace(base, **over)


@dataclass
class DataConfig:
    source: str = "synth"  # synth | evalset
    generator: str = "qts.synth:SynthGenerator"  # "module:attr" or "path/to/file.py:attr"
    query_sampler: str = "qts.synth:sample_queries"
    query_sampler_kwargs: dict[str, Any] = field(default_factory=dict)  # e.g. {"fuzzy_min_len": 6}
    generator_cfg: Any = None  # passed to the generator as ``cfg``
    split: str = "train"
    root: str = ""  # eval-set directory for source == "evalset"
    resample_queries: bool = True  # evalset: draw new queries from the label instead of the stored ones
    frames_per_clip: int = 1  # synth: frames generated per clip (each frame becomes one sample)
    seed: int = 0
    num_workers: int = 16
    prefetch_factor: int = 4
    max_glyphs: int = 1536  # unique glyphs encoded per batch (query characters always fit)
    extra_glyphs: int = 192  # random previously-seen characters added as contrastive negatives
    # The glyph count per batch is padded up to a multiple of this. cudnn.benchmark searches conv
    # algorithms once per input shape (forward and backward), so a different glyph count on every step
    # would cost a few hundred ms per step; with buckets only a handful of shapes ever occur.
    glyph_bucket: int = 256
    aug: AugConfig = field(default_factory=AugConfig)
    enc: EncodeConfig = field(default_factory=EncodeConfig)
    # Mixed view sizes: empty = every batch is ``train.batch_size`` views of ``aug`` (the classic stream).
    # Otherwise each step draws one ViewConfig, whose ``batch_size`` replaces ``train.batch_size``;
    # sample index = step * max(batch sizes) + position, so a resumed run replays the same stream.
    views: list[ViewConfig] = field(default_factory=list)


def resolve_views(cfg: DataConfig) -> list[ViewConfig]:
    """``cfg.views`` as ViewConfig objects (a config file / override gives plain dicts); names are filled in."""
    out: list[ViewConfig] = []
    for i, v in enumerate(cfg.views):
        if isinstance(v, dict):
            unknown = sorted(set(v) - {f.name for f in fields(ViewConfig)})
            if unknown:
                raise KeyError(f"unknown data.views keys {unknown}")
            v = dict(v)
            if v.get("crop") is not None:
                v["crop"] = tuple(v["crop"])
            v = ViewConfig(**v)
        if not v.name:
            v = replace(v, name=f"{v.mode}{i}")
        if v.batch_size < 1 or v.prob < 0:
            raise ValueError(f"view {v.name!r}: batch_size must be >= 1 and prob >= 0")
        v.aug_config(cfg.aug)  # validates
        out.append(v)
    if out and sum(v.prob for v in out) <= 0:
        raise ValueError("data.views: probabilities sum to 0")
    if len({v.name for v in out}) != len(out):
        raise ValueError(f"data.views: duplicate names {[v.name for v in out]}")
    return out


def view_schedule(cfg: DataConfig, step: int, views: Sequence[ViewConfig] | None = None) -> int:
    """Index of the view kind of training step ``step`` (a pure function of ``data.seed`` and the step)."""
    views = resolve_views(cfg) if views is None else views
    p = np.array([v.prob for v in views], np.float64)
    return int(np.random.default_rng([cfg.seed, 31337, step]).choice(len(views), p=p / p.sum()))


def load_object(spec: str) -> Any:
    """Resolve "package.module:attr" or "path/to/file.py:attr"."""
    mod_name, _, attr = spec.partition(":")
    if mod_name.endswith(".py"):
        path = Path(mod_name).resolve()
        module_spec = importlib.util.spec_from_file_location(f"_qts_dyn_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_name)
    return getattr(module, attr)


def pad_to_multiple(image: np.ndarray, multiple: int = 32) -> np.ndarray:
    """Zero-pad bottom / right so that both sides are multiples of ``multiple`` (coordinates unchanged)."""
    h, w = image.shape[:2]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return image
    return cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0))


class QTSDataset(Dataset):
    """Map-style dataset; item ``i`` is a pure function of (seed, i), so runs are resumable."""

    def __init__(self, cfg: DataConfig, length: int, fixed: Sequence[Triple] | None = None, augment: bool = True) -> None:
        self.cfg = cfg
        self.length = length
        self.fixed = fixed
        self.augment = augment and fixed is None
        self._gen: Any = None
        self._sample_queries: Callable[..., list[QueryTarget]] | None = None
        self._items: list[Any] | None = None
        self._clip_cache: tuple[int, Any] | None = None
        self._view_augs = [v.aug_config(cfg.aug) for v in resolve_views(cfg)]

    def __len__(self) -> int:
        return self.length

    # ------------------------------------------------------------------ lazy per-worker state
    def _sampler(self) -> Callable[..., list[QueryTarget]]:
        if self._sample_queries is None:
            self._sample_queries = load_object(self.cfg.query_sampler)
        return self._sample_queries

    def _frame(self, idx: int, rng: np.random.Generator) -> tuple[np.ndarray, FrameLabel, list[QueryTarget] | None]:
        cfg = self.cfg
        if cfg.source == "synth":
            if self._gen is None:
                t0 = time.perf_counter()
                self._gen = load_object(cfg.generator)(cfg.generator_cfg, split=cfg.split)
                log.info("generator %s ready in %.1f s", cfg.generator, time.perf_counter() - t0)
            t = max(cfg.frames_per_clip, 1)
            clip_id, frame = divmod(idx, t)
            if self._clip_cache is None or self._clip_cache[0] != clip_id:
                clip_rng = np.random.default_rng([cfg.seed, clip_id, 7])
                self._clip_cache = (clip_id, self._gen.generate(clip_rng, T=t))
            clip = self._clip_cache[1]
            return clip.frames[frame], clip.labels[frame], None
        if cfg.source == "evalset":
            from qts.io import read_index

            if self._items is None:
                self._items = [it for it in read_index(Path(cfg.root))]
                log.info("eval-set %s: %d items", cfg.root, len(self._items))
            item = self._items[idx % len(self._items)]
            bgr = cv2.imread(str(Path(cfg.root) / item.image), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(Path(cfg.root) / item.image)
            if item.label is None:
                raise ValueError(f"{item.image}: training from an eval-set needs items with a full label")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), item.label, None if cfg.resample_queries else item.queries
        raise ValueError(f"unknown data source {cfg.source!r}")

    def __getitem__(self, key: int | tuple[int, int]) -> dict[str, np.ndarray]:
        """``key`` is a sample index, or (sample index, view kind) under ``data.views``."""
        cfg = self.cfg
        t0 = time.perf_counter()
        idx, view = key if isinstance(key, tuple) else (key, -1)
        aug_cfg = cfg.aug if view < 0 else self._view_augs[view]
        if self.fixed is not None:
            image, label, queries = self.fixed[idx % len(self.fixed)]
            t1 = t2 = time.perf_counter()
        else:
            rng = np.random.default_rng([cfg.seed, idx])
            image, label, queries = self._frame(idx, rng)
            t1 = time.perf_counter()
            if self.augment and queries is None:
                image, label, _ = random_view(image, label, rng, aug_cfg)
            if queries is None:
                queries = self._sampler()(label, rng, cfg.enc.num_queries, max_len=cfg.enc.max_len, **cfg.query_sampler_kwargs)
            t2 = time.perf_counter()
        sample = encode_sample(pad_to_multiple(image), label, queries, cfg.enc)
        t3 = time.perf_counter()
        sample["timing"] = np.array([t1 - t0, t2 - t1, t3 - t2], np.float32)  # generate, augment+queries, encode
        if view >= 0:
            sample["view"] = np.array(view, np.int64)
        return sample


class _Collator:
    """Batches samples and renders the glyphs the batch needs (runs inside the loader workers)."""

    def __init__(self, cfg: DataConfig) -> None:
        self.cfg = cfg
        self.renderer: GlyphRenderer | None = None
        self.pool: list[int] = []  # code points seen so far (source of random contrastive classes)
        self.pool_set: set[int] = set()
        self.rng = np.random.default_rng(cfg.seed + 977)

    def __call__(self, samples: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
        if self.renderer is None:
            self.renderer = GlyphRenderer()
        cfg = self.cfg
        b = len(samples)
        qcp = np.stack([s["qcp"] for s in samples])  # (B, K, L)
        qmask = qcp >= 0
        l_used = max(int(qmask.sum(-1).max()), 1)
        qcp, qmask = qcp[:, :, :l_used], qmask[:, :, :l_used]
        # unique code points: every query character, then on-screen characters, then random extras
        q_codes = np.unique(qcp[qmask])
        s_codes = np.unique(np.concatenate([s["char_cp"] for s in samples])) if b else np.zeros(0, np.int32)
        s_only = np.setdiff1d(s_codes, q_codes)
        room = max(cfg.max_glyphs - len(q_codes), 0)
        if len(s_only) > room:
            s_only = self.rng.choice(s_only, room, replace=False)
        codes = np.concatenate([q_codes, s_only]).astype(np.int64)
        fresh = [int(c) for c in codes if int(c) not in self.pool_set]
        if cfg.extra_glyphs > 0 and self.pool:
            have = set(codes.tolist())
            n_extra = min(cfg.extra_glyphs, len(self.pool))
            extra = [c for c in self.rng.choice(len(self.pool), n_extra, replace=False)]
            extra_codes = [self.pool[i] for i in extra if self.pool[i] not in have]
            codes = np.concatenate([codes, np.asarray(extra_codes, np.int64)])
        for c in fresh:
            if len(self.pool) < 50000:
                self.pool.append(c)
                self.pool_set.add(c)
        if len(codes) == 0:
            codes = np.array([32], np.int64)
        lut = {int(c): i for i, c in enumerate(codes)}
        n_real = len(codes)
        need = (-n_real) % max(cfg.glyph_bucket, 1)
        if need and self.pool:  # fill the bucket with more contrastive negatives ...
            picks = self.rng.choice(len(self.pool), min(2 * need + 16, len(self.pool)), replace=False)
            more = [self.pool[i] for i in picks if self.pool[i] not in lut][:need]
            codes = np.concatenate([codes, np.asarray(more, np.int64)])
            for c in more:
                lut[int(c)] = len(lut)
            n_real = len(codes)
            need = (-n_real) % max(cfg.glyph_bucket, 1)
        if need:  # ... and, while the pool is still small, with repeats that are masked out as classes
            codes = np.concatenate([codes, self.rng.choice(codes, need)])
        glyphs = self.renderer.render_many(chr(int(c)) for c in codes)
        blank = np.array([not has_ink(chr(int(c))) for c in codes])
        blank[n_real:] = True
        qidx = np.zeros(qcp.shape, np.int64)
        qidx[qmask] = [lut[int(c)] for c in qcp[qmask]]
        nc = max(max(len(s["char_cp"]) for s in samples), 1)
        char_glyph = np.full((b, nc), -1, np.int64)
        for i, s in enumerate(samples):
            char_glyph[i, : len(s["char_cp"])] = [lut.get(int(c), -1) for c in s["char_cp"]]
        align = [np.concatenate([np.full((len(s["align"]), 1), i, np.int32), s["align"]], 1) for i, s in enumerate(samples)]
        batch = {
            "image": torch.from_numpy(np.stack([s["image"] for s in samples])),  # (B, H, W, 3) uint8
            "glyphs": torch.from_numpy(glyphs),  # (U, 32, 32) uint8
            "glyph_blank": torch.from_numpy(blank),
            "qidx": torch.from_numpy(qidx),
            "qmask": torch.from_numpy(qmask.copy()),
            "qvalid": torch.from_numpy(np.stack([s["qvalid"] for s in samples])),
            "qneg": torch.from_numpy(np.stack([s["qneg"] for s in samples])),
            "char_map": torch.from_numpy(np.stack([s["char_map"] for s in samples])),
            "char_glyph": torch.from_numpy(char_glyph),
            "align": torch.from_numpy(np.concatenate(align).astype(np.int64)),  # (M, 4): b, k, c, i
            "match": torch.from_numpy(np.stack([s["match"] for s in samples])),
            "span_map": torch.from_numpy(np.stack([s["span_map"] for s in samples])),
            "span_quad": torch.from_numpy(np.stack([s["span_quad"] for s in samples])),
            "span_full": torch.from_numpy(np.stack([s["span_full"] for s in samples])),
            "timing": torch.from_numpy(np.stack([s["timing"] for s in samples]).mean(0)),
        }
        if "view" in samples[0]:  # mixed views: one kind per batch
            batch["view"] = torch.from_numpy(np.asarray(samples[0]["view"]))
        return batch


class _RangeSampler(Sampler[int]):
    """Sequential indices from ``start``: sample index = global step * batch + position."""

    def __init__(self, start: int, stop: int) -> None:
        self.start, self.stop = start, stop

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.start, self.stop))

    def __len__(self) -> int:
        return max(self.stop - self.start, 0)


class _ViewBatchSampler:
    """Batches of (sample index, view kind) for ``data.views``: step ``s`` is one view kind drawn from the
    configured probabilities, ``batch_size`` of that kind, indices ``s * max_batch + 0..batch-1``."""

    def __init__(self, cfg: DataConfig, start_step: int, stop_step: int) -> None:
        self.cfg, self.start, self.stop = cfg, start_step, stop_step
        self.views = resolve_views(cfg)
        self.stride = max(v.batch_size for v in self.views)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        for step in range(self.start, self.stop):
            kind = view_schedule(self.cfg, step, self.views)
            base = step * self.stride
            yield [(base + i, kind) for i in range(self.views[kind].batch_size)]

    def __len__(self) -> int:
        return max(self.stop - self.start, 0)


def make_collate(cfg: DataConfig) -> Callable[[list[dict[str, np.ndarray]]], dict[str, torch.Tensor]]:
    return _Collator(cfg)


def _worker_init(worker_id: int) -> None:
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def make_loader(
    cfg: DataConfig,
    batch_size: int,
    total_samples: int,
    start_sample: int = 0,
    fixed: Sequence[Triple] | None = None,
    augment: bool = True,
) -> DataLoader:
    dataset = QTSDataset(cfg, total_samples, fixed=fixed, augment=augment)
    workers = cfg.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=_RangeSampler(start_sample, total_samples),
        num_workers=workers,
        collate_fn=make_collate(cfg),
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
        prefetch_factor=cfg.prefetch_factor if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
    )


def make_view_loader(
    cfg: DataConfig, total_steps: int, start_step: int = 0, fixed: Sequence[Triple] | None = None, augment: bool = True
) -> DataLoader:
    """Loader for ``data.views``: batches of one view kind each, ``batch["view"]`` is the kind's index in
    ``resolve_views(cfg)``. The stream is a function of (seed, step), so ``start_step`` resumes a run."""
    sampler = _ViewBatchSampler(cfg, start_step, total_steps)
    dataset = QTSDataset(cfg, total_steps * sampler.stride, fixed=fixed, augment=augment)
    workers = cfg.num_workers
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        collate_fn=make_collate(cfg),
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=cfg.prefetch_factor if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
    )


def to_device(batch: dict[str, torch.Tensor], device: torch.device | str) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
