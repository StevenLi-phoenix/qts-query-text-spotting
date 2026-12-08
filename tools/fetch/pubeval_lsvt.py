"""LSVT (Large-scale Street View Text, train_full) -> data/eval/lsvt_1k.

Streams train_full_images_0.tar.gz over HTTP and stops once the set is full, so only the head of
the 4.4 GB archive is downloaded.

  source .venv/bin/activate && python tools/fetch/pubeval_lsvt.py [--limit 1000] [--tar PATH_OR_URL]
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pubeval_common as C  # noqa: E402

LG = C.setup_log("pubeval_lsvt")
DATASET = "lsvt"
DEFAULT_URL = "https://huggingface.co/datasets/1398listener/LSVT-2019/resolve/main/train_full_images_0.tar.gz"
DL_DIR = C.DL_ROOT / "lsvt"


def load_labels(path: Path) -> dict[str, list[dict]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    LG.info("labels: %d images in %s", len(data), path)
    return data


def iter_tar_images(src: str, labels: dict[str, list[dict]]) -> Iterator[C.SrcImage]:
    """Yield images with labels in archive order; reads the archive as a stream."""
    if src.startswith(("http://", "https://")):
        LG.info("streaming %s (stops when the set is full)", src)
        fh = urllib.request.urlopen(src, timeout=120)  # noqa: S310 - fixed public URL
    else:
        fh = open(src, "rb")  # noqa: SIM115 - closed in finally
    n_members = n_labelled = 0
    try:
        with tarfile.open(fileobj=fh, mode="r|gz") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                n_members += 1
                name = Path(m.name).name
                stem = Path(name).stem
                if stem not in labels:
                    continue
                n_labelled += 1
                f = tar.extractfile(m)
                assert f is not None
                data = f.read()
                insts = []
                for a in labels[stem]:
                    pts = a.get("points") or []
                    if len(pts) < 4:
                        continue
                    text = str(a.get("transcription", ""))
                    illegible = bool(a.get("illegibility", False))
                    insts.append(
                        C.SrcInstance(
                            text=text,
                            poly=C.np.asarray(pts, dtype=C.np.float64),
                            readable=not illegible,
                        )
                    )
                yield C.SrcImage(name=name, data=data, instances=insts)
    finally:
        LG.info("archive members scanned=%d, labelled members read=%d", n_members, n_labelled)
        fh.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--tar", default=DEFAULT_URL, help="local path or URL of train_full_images_0.tar.gz")
    ap.add_argument("--labels", default=str(DL_DIR / "train_full_labels.json"))
    ap.add_argument("--out", default=str(C.EVAL_ROOT / "lsvt_1k"))
    a = ap.parse_args()
    labels = load_labels(Path(a.labels))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = C.write_set("lsvt_1k", DATASET, iter_tar_images(a.tar, labels), out, LG, limit=a.limit)
    LG.info("kept %d images", len(items))
    C.report("lsvt_1k", out, LG)


if __name__ == "__main__":
    main()
