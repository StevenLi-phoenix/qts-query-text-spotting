"""Training entry point.

    python -m qts.train --config configs/qts_base.yaml                 # fresh run
    python -m qts.train --config configs/qts_base.yaml --resume auto   # continue from <out_dir>/last.pt
    python -m qts.train --config configs/qts_base.yaml train.steps=2000 data.num_workers=8   # overrides

AMP + channels_last, EMA, linear warm-up + cosine decay, resumable checkpoints, TensorBoard + text log.
Every ``train.eval_every`` steps the EMA weights predict the configured eval-set directories; the built-in
quick metrics are always logged and ``qts.eval`` is called on the same prediction file when it is importable.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import itertools
import difflib
import json
import logging
import math
import os
import signal
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from qts.data.dataset import DataConfig, Triple, make_loader, make_view_loader, resolve_views, to_device
from qts.data.glyphs import GlyphRenderer
from qts.model.config import ModelConfig
from qts.model.decode import DecodeConfig
from qts.model.distill import TEACHER_KEYS, DistillConfig, distill_loss
from qts.model.loss import LossConfig, QTSLoss
from qts.model.qts import QTSModel, build_model, inherit_weights, load_weights

log = logging.getLogger("qts.train")

_STOP = {"requested": False}  # set by SIGTERM (see ``main``): checkpoint at the next step, then leave the loop cleanly


@dataclass
class TrainConfig:
    out_dir: str = "runs/qts_base"
    batch_size: int = 16
    steps: int = 300_000
    lr: float = 1.0e-3
    weight_decay: float = 0.05
    warmup_steps: int = 2000
    lr_final_frac: float = 0.02
    grad_clip: float = 5.0
    amp: bool = True
    channels_last: bool = True
    ema_decay: float = 0.9995
    ema_warmup: int = 2000  # effective decay ramps up as 1 - exp(-updates / ema_warmup)
    log_every: int = 50
    ckpt_every: int = 2000
    keep_ckpts: int = 3
    keep_eval_ckpts: bool = False  # also keep eval_<step>.pt of every in-loop evaluation (never pruned)
    eval_every: int = 5000
    eval_sets: list[str] = field(default_factory=list)  # eval-set directories
    eval_limit: int | None = 200  # images per eval set (None = all)
    eval_score_thr: float = 0.5
    eval_fuzzy_min_len: int = 0  # leave one-edit variants this long out of the in-loop scores (fuzzy matching)
    eval_scales: list[float] = field(default_factory=lambda: [1.0])  # input scales of the in-training evaluation (qts.infer --scales)
    seed: int = 0
    device: str = "cuda"
    max_bad_steps: int = 20  # consecutive non-finite losses before giving up
    # ---- distillation (qts.model.distill): a checkpoint of the teacher; "" = train from the labels only
    teacher: str = ""
    teacher_inherit: bool = True  # start the query side (and the aggregator where the widths agree) from the teacher
    inherit_lr_mult: float = 0.3  # learning-rate factor of the inherited tensors
    inherit_freeze_steps: int = 1000  # ... which stay fixed while the new backbone is still noise


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)


# ----------------------------------------------------------------------------- config plumbing
def _apply(obj: Any, values: dict[str, Any], path: str = "") -> None:
    """Recursively overwrite dataclass fields from a nested dict; unknown keys are errors."""
    known = {f.name: f for f in fields(obj)}
    for key, val in values.items():
        if key not in known:
            raise KeyError(f"unknown config key {path}{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur) and isinstance(val, dict):
            _apply(cur, val, f"{path}{key}.")
        else:
            if isinstance(cur, tuple) and isinstance(val, (list, tuple)):
                val = tuple(val)
            elif isinstance(cur, float) and isinstance(val, (int, str)) and not isinstance(val, bool):
                val = float(val)  # YAML reads "5e-4" (no dot) as a string
            setattr(obj, key, val)


def load_config(path: str | None = None, overrides: Sequence[str] = ()) -> Config:
    cfg = Config()
    if path:
        with open(path, encoding="utf-8") as f:
            _apply(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        node: dict[str, Any] = {}
        cur = node
        parts = key.split(".")
        for p in parts[:-1]:
            cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = yaml.safe_load(raw)
        _apply(cfg, node)
    return cfg


def config_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    target = str((out_dir / "train.log").resolve())
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == target for h in root.handlers):
        fh = logging.FileHandler(target, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


# ----------------------------------------------------------------------------- pieces
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float, warmup: int) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup, self.updates = decay, max(warmup, 1), 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.warmup))
        # the cached aliases go stale when a tensor gets new storage (e.g. Predictor converting the EMA model
        # to channels_last for an in-training eval): rebuild them whenever a parameter's storage moved
        ptrs = tuple(p.data_ptr() for p in itertools.chain(self.ema.parameters(), model.parameters()))
        if getattr(self, "_ptrs", None) != ptrs:
            self._ptrs = ptrs
            src = model.state_dict()
            dst = self.ema.state_dict()
            self._float = ([v for v in dst.values() if v.dtype.is_floating_point],
                           [src[n] for n, v in dst.items() if v.dtype.is_floating_point])
            self._other = [(v, src[n]) for n, v in dst.items() if not v.dtype.is_floating_point]
        torch._foreach_lerp_(self._float[0], self._float[1], 1.0 - d)  # one fused call for all tensors
        for v, s in self._other:
            v.copy_(s)


def make_optimizer(
    model: nn.Module, lr: float, weight_decay: float, slow: Sequence[str] = (), slow_mult: float = 1.0
) -> torch.optim.Optimizer:
    """AdamW; weight decay only on conv / linear weights (not on norms, biases, embeddings, scalars).

    Parameters named in ``slow`` (weights inherited from a teacher) form their own groups, marked with
    ``lr_mult`` = ``slow_mult``; the training loop multiplies the scheduled rate by it.
    """
    slow_set = set(slow)
    decay, no_decay, decay_s, no_decay_s = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        plain = p.ndim <= 1 or any(s in name for s in ("pos_f", "pos_b", "len_emb", ".bn.", "norm", "null"))
        if name in slow_set:
            (no_decay_s if plain else decay_s).append(p)
        else:
            (no_decay if plain else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay, "lr_mult": 1.0}, {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
    if decay_s or no_decay_s:
        groups += [{"params": decay_s, "weight_decay": weight_decay, "lr_mult": slow_mult, "inherited": True},
                   {"params": no_decay_s, "weight_decay": 0.0, "lr_mult": slow_mult, "inherited": True}]  # fmt: skip
        groups = [g for g in groups if g["params"]]
    log.info("optimizer: %d decayed tensors, %d without decay; %d inherited tensors at %.2f x lr", len(decay) + len(decay_s),
             len(no_decay) + len(no_decay_s), len(decay_s) + len(no_decay_s), slow_mult)  # fmt: skip
    fused = all(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=fused)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(cfg.steps - cfg.warmup_steps, 1)
    return cfg.lr * (cfg.lr_final_frac + (1 - cfg.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _numeric_leaves(d: Any, prefix: str = "", depth: int = 0) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(d, dict) and depth < 4:
        for k, v in d.items():
            out.update(_numeric_leaves(v, f"{prefix}{k}/", depth + 1))
    elif isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(float(d)):
        out[prefix.rstrip("/")] = float(d)
    return out


def external_eval(root: Path, pred: Path, out_json: Path, limit: int | None, fuzzy_min_len: int = 0) -> dict[str, float] | None:
    """Score with ``qts.eval`` when that module is available; any failure is logged and skipped.

    ``limit``: the predictions cover only the first ``limit`` items of the index (``run_evalset(..., limit)``);
    the scorer is cut to the same items, so that no item without predictions is counted as missed."""
    try:
        from qts.eval.metrics import ScoreConfig, score  # written by another module owner; may not exist yet
    except Exception as exc:  # noqa: BLE001
        log.info("qts.eval not available (%s): external scoring skipped", exc)
        return None
    try:
        rep = score(root, pred, ScoreConfig(limit=limit, fuzzy_min_len=fuzzy_min_len))
        out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
        try:
            from qts.eval.report import format_report

            log.info("qts.eval report for %s:\n%s", root, format_report(rep))
        except Exception as exc:  # noqa: BLE001
            log.info("qts.eval report formatting skipped: %s", exc)
        leaves = _numeric_leaves(rep)
        return {k: v for k, v in leaves.items() if len(k) < 80}
    except Exception:
        log.exception("qts.eval scoring failed on %s (training continues)", root)
        return None


def run_eval(model: QTSModel, cfg: Config, step: int, out_dir: Path, writer: Any) -> dict[str, float]:
    """Predict the configured eval sets with ``model`` (EMA weights) and log quick + external metrics."""
    from qts.infer import Predictor, run_evalset
    from qts.model.quickeval import quick_eval

    results: dict[str, float] = {}
    if not cfg.train.eval_sets:
        return results
    was_training = model.training
    predictor = Predictor(model, device=cfg.train.device, amp=cfg.train.amp, decode=cfg.decode, scales=tuple(cfg.train.eval_scales))
    for root_s in cfg.train.eval_sets:
        root = Path(root_s)
        if not (root / "index.jsonl").exists():
            log.warning("eval set %s has no index.jsonl yet: skipped", root)
            continue
        name = root.name
        pred_path = out_dir / "eval" / f"{name}_step{step:07d}.jsonl"
        try:
            t0 = time.perf_counter()
            speed = run_evalset(predictor, root, pred_path, cfg.train.eval_limit)
            quick = quick_eval(
                root, pred_path, score_thr=cfg.train.eval_score_thr, limit=cfg.train.eval_limit, fuzzy_min_len=cfg.train.eval_fuzzy_min_len
            )
            log.info(
                "eval %s @ step %d (%.1f s): F1 %.3f (P %.3f R %.3f, tp %d fp %d fn %d) corner err %.3f h "
                "near-miss fired %d/%d, negatives fired %d/%d, fuzzy variants fired %d/%d, %.1f ms/frame",
                name, step, time.perf_counter() - t0, quick["f1"], quick["precision"], quick["recall"], quick["tp"],
                quick["fp"], quick["fn"], quick["corner_err_mean"], quick["near_miss_fired"], quick["near_miss_queries"],
                quick["neg_fired"], quick["neg_queries"], quick["fuzzy_fired"], quick["fuzzy_queries"], speed["ms_frame_mean"],
            )  # fmt: skip
            for k, v in {**quick, **speed}.items():
                results[f"{name}/{k}"] = v
                if writer is not None and math.isfinite(v):
                    writer.add_scalar(f"eval_{name}/{k}", v, step)
            ext = external_eval(root, pred_path, pred_path.with_suffix(".report.json"), cfg.train.eval_limit, cfg.train.eval_fuzzy_min_len)
            for k, v in (ext or {}).items():
                if writer is not None:
                    writer.add_scalar(f"qtseval_{name}/{k}", v, step)
        except Exception:
            log.exception("evaluation on %s failed (training continues)", root)
    model.train(was_training)
    return results


# ----------------------------------------------------------------------------- main loop
VIEW_LOG_KEYS = ("loss", "geo", "geo_corner_err_h", "geo_edge_err_h", "match_focal", "match_dice", "align")  # per-view-kind log means

def train(
    cfg: Config, resume: str | None = None, fixed: Sequence[Triple] | None = None, init: str | None = None
) -> dict[str, Any]:
    """Run training. ``fixed`` replaces the data source by a list of ready samples (tests / over-fit check).

    ``resume`` continues a run (weights, EMA, optimizer, step). ``init`` only takes the weights (raw and
    EMA) of a checkpoint and starts a new schedule at step 0 with a fresh optimizer; parameters of modules
    the checkpoint does not have keep their identity initialisation (``qts.model.qts.load_weights``).
    """
    tc = cfg.train
    out_dir = Path(tc.out_dir)
    setup_logging(out_dir)
    torch.manual_seed(tc.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(tc.device)
    use_amp = tc.amp and device.type == "cuda"

    model = build_model(cfg.model).to(device)
    if tc.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    criterion = QTSLoss(cfg.loss)
    teacher: QTSModel | None = None
    inherited: list[str] = []
    if tc.teacher:
        tck = torch.load(tc.teacher, map_location="cpu", weights_only=False)
        tstate = tck.get("ema") or tck["model"]
        teacher = build_model(ModelConfig.from_dict(tck["model_cfg"]))
        load_weights(teacher, tstate, f"teacher {tc.teacher}")
        teacher = teacher.to(device).eval().requires_grad_(False)
        if tc.channels_last and device.type == "cuda":
            teacher = teacher.to(memory_format=torch.channels_last)
        if tc.teacher_inherit:
            inherited = inherit_weights(model, tstate, f"teacher {tc.teacher} (its step {tck.get('step')})")
        log.info("distilling from %s (step %s, %.2f M parameters)", tc.teacher, tck.get("step"), sum(p.numel() for p in teacher.parameters()) / 1e6)
        del tck
    opt = make_optimizer(model, tc.lr, tc.weight_decay, inherited, tc.inherit_lr_mult)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    ema = ModelEMA(model, tc.ema_decay, tc.ema_warmup)
    fingerprint = GlyphRenderer().fingerprint()
    step = 0
    best = -1.0

    if resume == "auto":
        resume = str(out_dir / "last.pt") if (out_dir / "last.pt").exists() else None
        if resume is None:
            log.info("--resume auto: no checkpoint in %s, starting fresh", out_dir)
    if init and not resume:
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        load_weights(model, ckpt["model"], f"init {init} (model)")
        load_weights(ema.ema, ckpt.get("ema") or ckpt["model"], f"init {init} (ema)")
        ema.updates = int(ckpt.get("ema_updates", ckpt.get("step", 0)))  # no EMA warm-up: the average is mature
        if ckpt.get("glyph_fingerprint") not in (None, fingerprint):
            log.warning("glyph font stack differs from the initial checkpoint (%s -> %s)", ckpt.get("glyph_fingerprint"), fingerprint)
        log.info("initialised weights from %s (its step %s); schedule starts at step 0", init, ckpt.get("step"))
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        fresh = load_weights(model, ckpt["model"], f"resume {resume} (model)")
        load_weights(ema.ema, ckpt["ema"], f"resume {resume} (ema)")
        ema.updates = ckpt.get("ema_updates", ckpt["step"])
        if fresh:
            log.warning("checkpoint lacks %d parameters of this configuration: optimizer state not restored", len(fresh))
        else:
            opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        best = float(ckpt.get("best", -1.0))
        if ckpt.get("glyph_fingerprint") not in (None, fingerprint):
            log.warning("glyph font stack changed since the checkpoint was written (%s -> %s)", ckpt.get("glyph_fingerprint"), fingerprint)
        log.info("resumed from %s at step %d", resume, step)

    cfg_text = yaml.safe_dump(config_dict(cfg), sort_keys=False, allow_unicode=True)
    cfg_path = out_dir / "config.yaml"
    if cfg_path.exists():
        old_text = cfg_path.read_text(encoding="utf-8")
        if old_text != cfg_text:  # a resumed run with a changed configuration: say what changed, keep the old file
            diff = [ln for ln in difflib.unified_diff(old_text.splitlines(), cfg_text.splitlines(), "previous", "now", lineterm="", n=0)]
            kept = out_dir / f"config.before_step{step:07d}.yaml"
            kept.write_text(old_text, encoding="utf-8")
            log.warning("configuration differs from the one in %s (previous kept as %s):\n%s", cfg_path, kept.name, "\n".join(diff))
    cfg_path.write_text(cfg_text, encoding="utf-8")
    log.info("config: %s", json.dumps(config_dict(cfg), ensure_ascii=False, default=str))
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer: Any = SummaryWriter(str(out_dir / "tb"), purge_step=step if resume else None)
    except Exception as exc:  # noqa: BLE001
        log.warning("TensorBoard unavailable (%s): text log only", exc)
        writer = None

    def checkpoint(name: str) -> None:
        save_checkpoint(
            out_dir / name,
            {
                "model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "best": best,
                "model_cfg": cfg.model.to_dict(), "config": config_dict(cfg), "glyph_fingerprint": fingerprint,
            },
        )  # fmt: skip

    views = resolve_views(cfg.data)
    cfg.data.views = views  # (a config file gives plain dicts)
    def make(start_step: int) -> Any:
        if views:
            return make_view_loader(cfg.data, tc.steps, start_step, fixed=fixed)
        return make_loader(cfg.data, tc.batch_size, tc.steps * tc.batch_size, start_step * tc.batch_size, fixed=fixed)

    if views:
        loader = make(step)
        log.info("training %d -> %d steps, %d queries per image, %d loader workers; mixed views (train.batch_size unused): %s", step,
                 tc.steps, cfg.data.enc.num_queries, loader.num_workers, "; ".join(
                     f"{v.name} {v.mode}{'' if v.mode == 'full' else tuple(v.aug_config(cfg.data.aug).crop)} batch {v.batch_size} p {v.prob / sum(w.prob for w in views):.2f}"
                     for v in views))  # fmt: skip
    else:
        loader = make(step)
        log.info("training %d -> %d steps, batch %d x %d queries, crop %s, %d loader workers", step, tc.steps, tc.batch_size,
                 cfg.data.enc.num_queries, "fixed" if fixed is not None else cfg.data.aug.crop, loader.num_workers)  # fmt: skip
    view_names = [v.name for v in views]
    view_sums: dict[str, dict[str, torch.Tensor]] = {}  # per view kind, over the current log window
    view_n: dict[str, int] = {}
    view_steps_total: dict[str, int] = {n: 0 for n in view_names}  # steps per kind since this process started
    n_images = 0
    model.train()
    sums: dict[str, torch.Tensor] = {}
    n_acc = 0
    bad = 0
    t_data = t_total = 0.0
    worker_t = torch.zeros(3)
    t_last = time.perf_counter()
    history: list[dict[str, float]] = []
    def stream() -> Any:
        # the loader holds exactly the batches of steps [step, tc.steps); a skipped non-finite step consumes a
        # batch without advancing ``step``, so continue from the current step (as --resume would) until done
        nonlocal loader
        while True:
            n = 0
            for b in loader:
                n += 1
                yield b
            if step >= tc.steps or n == 0 or _STOP["requested"]:
                return
            log.warning("data stream ended at step %d < %d (skipped steps): restarting the loader at step %d",
                        step, tc.steps, step)  # fmt: skip
            loader = make(step)

    for batch in stream():
        if step >= tc.steps:
            break
        if _STOP["requested"]:
            log.warning("termination requested: writing last.pt at step %d and stopping", step)
            checkpoint("last.pt")
            break
        t_fetch = time.perf_counter()
        t_data += t_fetch - t_last
        worker_t += batch.pop("timing")
        view_name = view_names[int(batch.pop("view"))] if views else ""
        n_batch = len(batch["image"])
        batch = to_device(batch, device)
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            frozen = g.get("inherited", False) and step < tc.inherit_freeze_steps
            g["lr"] = 0.0 if frozen else lr * g.get("lr_mult", 1.0)
        images = batch["image"].permute(0, 3, 1, 2)  # uint8 NHWC storage == channels_last NCHW
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            t_out = None
            if teacher is not None:
                # teacher first: its forward peak then does not sit on top of the student's graph
                with torch.no_grad():
                    t_full = teacher(images, batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
                t_out = {k: t_full[k] for k in TEACHER_KEYS}
                t_out["align"] = {k: v for k, v in t_out["align"].items() if k != "att8"}
                del t_full
            out = model(images, batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
            loss, logs = criterion(out, batch, model)
            if t_out is not None:
                d_loss, d_logs = distill_loss(out, t_out, batch, cfg.distill)
                loss = loss + d_loss
                logs.update(d_logs)
                logs["loss"] = loss.detach()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            log.error("non-finite loss at step %d (%d in a row), step skipped: %s", step, bad,
                      {k: float(v) for k, v in logs.items()})  # fmt: skip
            if bad >= tc.max_bad_steps:
                raise FloatingPointError(f"{bad} consecutive non-finite losses")
            t_last = time.perf_counter()
            continue
        bad = 0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        step += 1
        # a non-finite gradient norm means GradScaler skipped this update (normal in the first AMP steps)
        finite = torch.isfinite(gnorm)
        logs["grad_norm"] = torch.where(finite, gnorm.detach(), torch.zeros_like(gnorm))
        logs["grad_skipped"] = (~finite).float()
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.0) + v.float()
        if views:
            vs = view_sums.setdefault(view_name, {})
            for k in VIEW_LOG_KEYS:
                if k in logs:
                    vs[k] = vs.get(k, 0.0) + logs[k].float()
            view_n[view_name] = view_n.get(view_name, 0) + 1
            view_steps_total[view_name] += 1
        n_images += n_batch
        n_acc += 1
        now = time.perf_counter()
        t_total += now - t_last
        t_last = now

        if step % tc.log_every == 0 or step == tc.steps:
            avg = {k: float(v) / n_acc for k, v in sums.items()}
            its = n_acc / max(t_total, 1e-9)
            data_frac = t_data / max(t_total, 1e-9)
            wt = (worker_t / n_acc * 1e3).tolist()
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            log.info(
                "step %d/%d lr %.2e loss %.4f | align %.3f (pos %.3f tn %.3f bg %.3f acc %.2f) aux %.3f (acc %.2f) "
                "match %.4f dice %.3f geo %.3f (corner %.2fh edge %.2fh) | pos-prob %.2f neg-peak %.2f | gnorm %.2f "
                "(skipped %.0f%%) scale %.1f | hardneg %.3f (p %.2f) chain %.3f (pos-acc %.2f neg-fired %.2f theta %.3f/%.3f) "
                "on-match %.2f/%.2f near-miss-long %.0f%% peak %.2f%s | %.2f it/s %.0f img/s data-wait %.0f%% worker ms gen %.0f aug %.0f enc %.0f | mem %.1fG",
                step, tc.steps, lr, avg["loss"], avg["align"], avg["align_pos"], avg["align_textnull"], avg["align_bg"],
                avg["align_acc_pos"], avg["aux"], avg["aux_acc_char"], avg["match_focal"], avg["match_dice"], avg["geo"],
                avg.get("geo_corner_err_h", float("nan")), avg.get("geo_edge_err_h", float("nan")), avg["match_pos_prob"],
                avg["match_neg_peak"], avg["grad_norm"], avg["grad_skipped"] * 100, avg["align_scale"],
                avg.get("hardneg", 0.0), avg.get("hardneg_prob", 0.0), avg.get("chain", 0.0), avg.get("chain_acc_pos", 0.0),
                avg.get("chain_neg_fired", 0.0), avg.get("chain_theta", 0.0), avg.get("chain_theta_coarse", 0.0), avg.get("chain_acc_match", 0.0),
                avg.get("chain_tgt_match", 0.0), avg.get("frac_nearmiss_long", 0.0) * 100,
                avg.get("nearmiss_long_peak", 0.0),
                "" if "distill" not in avg else " | distill {:.3f} (P {:.3f} cos-text {:.2f} feat {:.3f} align-kl {:.3f} match {:.4f} geo {:.3f})".format(
                    avg["distill"], avg["d_p"], avg["d_p_cos_text"], avg.get("d_feat", float("nan")), avg.get("d_align", float("nan")),
                    avg["d_match"], avg.get("d_geo", float("nan"))),
                its, n_images / max(t_total, 1e-9), data_frac * 100, wt[0], wt[1], wt[2], mem,
            )  # fmt: skip
            if views:
                parts = []
                for name in view_names:
                    n = view_n.get(name, 0)
                    va = {k: float(v) / n for k, v in view_sums.get(name, {}).items()} if n else {}
                    parts.append(
                        f"{name}: {n} steps ({view_steps_total[name]} total) loss {va.get('loss', float('nan')):.4f} "
                        f"geo {va.get('geo', float('nan')):.3f} (corner {va.get('geo_corner_err_h', float('nan')):.2f}h "
                        f"edge {va.get('geo_edge_err_h', float('nan')):.2f}h) match {va.get('match_focal', float('nan')):.4f} "
                        f"align {va.get('align', float('nan')):.3f}")  # fmt: skip
                    if writer is not None:
                        for k, v in va.items():
                            writer.add_scalar(f"train_view/{name}/{k}", v, step)
                        writer.add_scalar(f"train_view/{name}/steps", n, step)
                log.info("views @ step %d | %s", step, " | ".join(parts))
            if writer is not None:
                for k, v in avg.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("perf/it_per_s", its, step)
                writer.add_scalar("perf/data_wait_frac", data_frac, step)
                writer.add_scalar("perf/gpu_mem_gb", mem, step)
                writer.add_scalar("train/lr", lr, step)
            history.append({"step": step, "it_per_s": its, "data_frac": data_frac, **avg})
            sums, n_acc, t_data, t_total, n_images = {}, 0, 0.0, 0.0, 0
            view_sums, view_n = {}, {}
            worker_t = torch.zeros(3)
        if step % tc.ckpt_every == 0 or step == tc.steps:
            checkpoint("last.pt")
            if tc.keep_ckpts > 0:
                checkpoint(f"step_{step:07d}.pt")
                old = sorted(out_dir.glob("step_*.pt"))[: -tc.keep_ckpts]
                for p in old:
                    p.unlink()
        if tc.eval_sets and (step % tc.eval_every == 0 or step == tc.steps):
            res = run_eval(ema.ema, cfg, step, out_dir, writer)
            if tc.keep_eval_ckpts:
                checkpoint(f"eval_{step:07d}.pt")
            f1s = [v for k, v in res.items() if k.endswith("/f1")]
            if f1s and sum(f1s) / len(f1s) > best:
                best = sum(f1s) / len(f1s)
                checkpoint("best.pt")
                log.info("new best mean F1 %.4f at step %d", best, step)
            t_last = time.perf_counter()
    if writer is not None:
        writer.close()
    log.info("training finished at step %d", step)
    return {"step": step, "model": model, "ema": ema.ema, "history": history, "out_dir": out_dir}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML file (see configs/qts_base.yaml)")
    ap.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for <out_dir>/last.pt")
    ap.add_argument("--init", default=None, help="take only the weights of this checkpoint and start a new schedule")
    ap.add_argument("overrides", nargs="*", help="section.key=value")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    # SIGTERM: finish the current step, write last.pt and shut the loader workers down (a plain kill of the
    # main process leaves workers blocked on their result queue, holding the GPU memory)
    signal.signal(signal.SIGTERM, lambda *_: _STOP.update(requested=True))
    train(cfg, a.resume, init=a.init)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
