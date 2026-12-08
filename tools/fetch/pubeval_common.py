"""Shared helpers for converting public real-scene OCR datasets into qts eval sets.

Each source converter (pubeval_lsvt.py, pubeval_ic15.py, pubeval_hiertext.py) produces a list of
per-image records ``SrcImage`` with readable / unreadable instances (text + 4+ point polygon in
source pixel coordinates). This module turns them into ``qts.io.EvalItem`` objects following the
pubeval conversion rules, resizes/encodes the frames and writes the index.
"""

from __future__ import annotations

import logging
import random
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from qts.io import EvalItem, write_index
from qts.types import QueryTarget, Span

ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = ROOT / "data" / "eval"
DL_ROOT = ROOT / "data" / "_dl" / "pubeval"
LOG_DIR = Path("/tmp/yolo-ocr-pubeval/logs")

MAX_SIDE = 1280
JPEG_QUALITY = 95
QMIN, QMAX = 2, 64
MAX_QUERIES_PER_IMAGE = 12
SEED = 20260708


def setup_log(name: str) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOG_DIR / f"{name}.log", mode="w"), logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


@dataclass
class SrcInstance:
    text: str
    poly: np.ndarray  # (N, 2) float, N >= 4, source pixel coords, annotation order
    readable: bool


@dataclass
class SrcImage:
    name: str  # file name inside the source archive, e.g. gt_4078.jpg
    data: bytes  # raw image bytes (decoded only when written)
    instances: list[SrcInstance] = field(default_factory=list)


def reading_order_quad(poly: np.ndarray, log: logging.Logger) -> np.ndarray:
    """Return a (4, 2) float32 quad in reading order TL, TR, BR, BL.

    4-point annotations keep their annotated order (the rule is to trust the annotation for
    vertical / rotated text). Polygons with more points become the minimum-area rotated rectangle,
    oriented so that its long axis follows the direction in which the polygon itself runs
    (first half of the vertices -> second half), and the rectangle is then emitted in reading order.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(p) == 4:
        return p.astype(np.float32)
    rect = cv2.minAreaRect(p.astype(np.float32))
    corners = cv2.boxPoints(rect).astype(np.float64)
    c = corners.mean(axis=0)
    e1 = corners[1] - corners[0]
    e2 = corners[2] - corners[1]
    n = len(p)
    run = p[n // 2 - 1] - p[0] if n >= 4 else p[-1] - p[0]
    run_n = np.linalg.norm(run)
    if run_n < 1e-6:
        run = p[-1] - p[0]
        run_n = np.linalg.norm(run)
    run = run / max(run_n, 1e-9)
    # Choose the rectangle edge most aligned with the polygon's run direction as the reading axis.
    u = e1 if abs(np.dot(e1, run)) >= abs(np.dot(e2, run)) else e2
    u = u / max(np.linalg.norm(u), 1e-9)
    if np.dot(u, run) < 0:
        u = -u
    up = np.array([u[1], -u[0]])  # rotate reading axis by -90 deg in image coords (y down): right -> up
    pu = (corners - c) @ u
    pv = (corners - c) @ up
    half_w = (pu.max() - pu.min()) / 2.0
    half_h = (pv.max() - pv.min()) / 2.0
    quad = np.stack(
        [
            c - u * half_w + up * half_h,  # TL
            c + u * half_w + up * half_h,  # TR
            c + u * half_w - up * half_h,  # BR
            c - u * half_w - up * half_h,  # BL
        ]
    )
    log.debug("polygon of %d points -> rotated rect quad", n)
    return quad.astype(np.float32)


def quad_short_side(q: np.ndarray) -> float:
    e1 = np.linalg.norm(q[1] - q[0])
    e2 = np.linalg.norm(q[2] - q[1])
    return float(min(e1, e2))


def is_degenerate(q: np.ndarray) -> bool:
    area = cv2.contourArea(q.astype(np.float32))
    return not np.isfinite(area) or area < 4.0


def normalise_text(t: str) -> str:
    return t.strip()


def build_item(
    img: SrcImage,
    dataset: str,
    scale: float,
    orig_wh: tuple[int, int],
    rel_image: str,
    log: logging.Logger,
    stats: dict[str, int],
) -> EvalItem | None:
    """Turn one source image into an EvalItem, or None when it has no usable query."""
    readable: list[tuple[str, np.ndarray]] = []
    ignore: list[np.ndarray] = []
    for inst in img.instances:
        if is_degenerate(inst.poly):
            stats["degenerate_instance"] += 1
            continue
        q = reading_order_quad(inst.poly, log) * np.float32(scale)
        text = normalise_text(inst.text)
        if inst.readable and text and text != "###":
            readable.append((text, q))
        else:
            ignore.append(q)
    stats["ignore_instances"] += len(ignore)
    stats["readable_instances"] += len(readable)
    if not readable:
        stats["skip_no_readable"] += 1
        return None

    # Candidate queries: distinct readable texts with the right length.
    by_text: dict[str, list[np.ndarray]] = {}
    for text, q in readable:
        by_text.setdefault(text, []).append(q)
    eligible = sorted(t for t in by_text if QMIN <= len(t) <= QMAX)
    if not eligible:
        stats["skip_no_query_in_length"] += 1
        return None
    rng = random.Random(f"{SEED}:{dataset}:{img.name}")
    chosen = eligible if len(eligible) <= MAX_QUERIES_PER_IMAGE else rng.sample(eligible, MAX_QUERIES_PER_IMAGE)
    chosen = sorted(chosen)

    queries: list[QueryTarget] = []
    for text in chosen:
        sub_quads = [q for other, qs in by_text.items() if other != text and text in other for q in qs]
        # Instances whose text contains the query as a contiguous substring cannot give an exact
        # sub-box, so the whole instance is ignored for this query.
        qt = QueryTarget(
            text=text,
            spans=[Span(quad=q, char_quads=[]) for q in by_text[text]],
            ignore_spans=[Span(quad=q, char_quads=[]) for q in sub_quads],
        )
        stats["spans"] += len(qt.spans)
        stats["ignore_spans"] += len(qt.ignore_spans)
        queries.append(qt)
    stats["queries_dropped_by_cap"] += len(eligible) - len(chosen)
    stats["queries"] += len(queries)
    stats["images_kept"] += 1
    return EvalItem(
        image=rel_image,
        queries=queries,
        ignore=ignore,
        meta={
            "dataset": dataset,
            "source_image": img.name,
            "orig_wh": list(orig_wh),
            "scale": round(float(scale), 5),
        },
    )


def decode_resize_encode(data: bytes, dst: Path, log: logging.Logger) -> tuple[tuple[int, int], float, int]:
    """Decode bytes, scale so the long side is <= MAX_SIDE, write JPEG q95.

    Returns (orig_wh, scale, exif_orientation). Pixels are not EXIF-transposed; orientation is only
    recorded so the overlays can be checked.
    """
    import io

    im = Image.open(io.BytesIO(data))
    exif_o = 1
    try:
        exif_o = int(im.getexif().get(0x0112, 1))
    except Exception:  # noqa: BLE001 - missing exif is fine
        pass
    im = im.convert("RGB")
    w, h = im.size
    scale = 1.0
    long_side = max(w, h)
    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
        im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=JPEG_QUALITY)
    return (w, h), scale, exif_o


def write_set(
    name: str,
    dataset: str,
    images: Iterable[SrcImage],
    out_dir: Path,
    log: logging.Logger,
    limit: int | None = None,
) -> list[EvalItem]:
    """Write frames + index.jsonl; stops reading ``images`` once ``limit`` items are kept."""
    stats: dict[str, int] = {}
    for k in (
        "degenerate_instance", "ignore_instances", "readable_instances", "skip_no_readable",
        "skip_no_query_in_length", "spans", "ignore_spans", "queries", "queries_dropped_by_cap",
        "images_kept", "exif_rotated_images",
    ):
        stats[k] = 0
    items: list[EvalItem] = []
    frames = out_dir / "frames"
    for img in images:
        if limit is not None and len(items) >= limit:
            break
        stem = Path(img.name).stem
        rel = f"frames/{stem}.jpg"
        dst = frames / f"{stem}.jpg"
        # Scale is needed before building the item, so decode once to learn the size.
        orig_wh, scale, exif_o = decode_resize_encode(img.data, dst, log)
        if exif_o != 1:
            stats["exif_rotated_images"] += 1
        item = build_item(img, dataset, scale, orig_wh, rel, log, stats)
        if item is None:
            dst.unlink(missing_ok=True)
            continue
        items.append(item)
    write_index(out_dir, items)
    log.info("set %s: %d items, stats=%s", name, len(items), stats)
    return items


def report(name: str, root: Path, log: logging.Logger) -> None:
    """Read the index back with qts.io and log the statistics requested by the task."""
    from qts.io import read_index

    items = list(read_index(root))
    n_q = [len(it.queries) for it in items]
    n_spans = [len(s.spans) for it in items for s in it.queries]
    heights = []
    for it in items:
        for q in it.queries:
            for s in q.spans:
                heights.append(quad_short_side(np.asarray(s.quad, dtype=np.float64)))
    h = np.asarray(heights) if heights else np.zeros(1)
    p10, p50, p90 = np.percentile(h, [10, 50, 90])
    n_ign = sum(len(q.ignore_spans) for it in items for q in it.queries)
    log.info(
        "%s readback: images=%d queries=%d spans=%d ignore_spans=%d ignore_regions=%d "
        "mean_queries_per_image=%.2f text_short_side_px P10=%.1f P50=%.1f P90=%.1f",
        name, len(items), sum(n_q), sum(n_spans), n_ign, sum(len(it.ignore) for it in items),
        float(np.mean(n_q)) if n_q else 0.0, p10, p50, p90,
    )
