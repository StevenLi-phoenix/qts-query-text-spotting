"""HierText validation (dense English scene text) -> data/eval/hiertext_500.

Images come from hiertext/validation.tgz (read in place), annotations from the official
gt/validation.jsonl.gz (the HF mirror ships no annotation file). Hierarchy used: paragraph ->
line; line-level `text` and `vertices` are the instances. A line is unreadable when the line is
marked `legible: false` or its text is empty. The paragraph-level flag is not used: many lines
inside a paragraph marked illegible are individually legible and transcribed.

Images are visited in a seeded random order and the walk stops once 500 items are kept.

  source .venv/bin/activate && python tools/fetch/pubeval_hiertext.py [--limit 500]
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import tarfile
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pubeval_common as C  # noqa: E402

LG = C.setup_log("pubeval_hiertext")
DATASET = "hiertext"
DL_DIR = C.DL_ROOT / "hiertext"
TGZ = DL_DIR / "validation.tgz"
GT_GZ = DL_DIR / "validation.jsonl.gz"


def load_gt(path: Path) -> dict[str, dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    LG.info("GT: %d annotated images (info=%s)", len(doc["annotations"]), doc.get("info"))
    return {a["image_id"]: a for a in doc["annotations"]}


def line_instances(ann: dict) -> list[C.SrcInstance]:
    out: list[C.SrcInstance] = []
    for para in ann.get("paragraphs", []):
        for line in para.get("lines", []):
            verts = line.get("vertices") or []
            if len(verts) < 4:
                continue
            ok = line.get("legible", True) is not False
            out.append(
                C.SrcInstance(
                    text=str(line.get("text", "")),
                    poly=C.np.asarray(verts, dtype=C.np.float64),
                    readable=ok,
                )
            )
    return out


POOL = 800  # candidates read per pass; more than the 500 kept so skipped images can be replaced


def iter_images(gt: dict[str, dict]) -> Iterator[C.SrcImage]:
    """Yield images in a seeded random order.

    A tar.gz has no index, so random access re-decompresses from the start for every member. The
    pool is therefore read in one sequential pass, then yielded in the shuffled order.
    """
    with tarfile.open(TGZ, "r:gz") as tar:
        members = {Path(m.name).stem: m for m in tar.getmembers() if m.isfile() and m.name.endswith(".jpg")}
        ids = sorted(set(members) & set(gt))
        LG.info("archive images=%d, with GT=%d", len(members), len(ids))
        random.Random(f"{C.SEED}:hiertext").shuffle(ids)
        pool_ids = set(ids[:POOL])
        raw: dict[str, bytes] = {}
        for m in tar:
            stem = Path(m.name).stem
            if stem in pool_ids and m.isfile():
                f = tar.extractfile(m)
                assert f is not None
                raw[stem] = f.read()
        LG.info("read pool of %d images in one pass", len(raw))
    for image_id in ids[:POOL]:
        if image_id not in raw:
            continue
        yield C.SrcImage(
            name=f"{image_id}.jpg",
            data=raw.pop(image_id),
            instances=line_instances(gt[image_id]),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default=str(C.EVAL_ROOT / "hiertext_500"))
    a = ap.parse_args()
    gt = load_gt(GT_GZ)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = C.write_set("hiertext_500", DATASET, iter_images(gt), out, LG, limit=a.limit)
    LG.info("kept %d images", len(items))
    C.report("hiertext_500", out, LG)


if __name__ == "__main__":
    main()
