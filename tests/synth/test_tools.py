"""The validation-set writer and preview tool produce readable outputs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from qts.io import read_index

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "synth" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_make_val_small(tmp_path: Path) -> None:
    mv = _load("make_val")
    out = tmp_path / "val"
    assert mv.main(["--out", str(out), "--n", "6", "--T", "3", "--k", "5", "--workers", "1", "--fmt", "jpg"]) == 0
    items = list(read_index(out))
    assert len(items) == 6
    clips = {it.clip for it in items}
    assert len(clips) == 2
    for it in items:
        assert (out / it.image).is_file()
        assert it.label is not None and len(it.queries) == 5
        assert all(q.text for q in it.queries)
    # the same query strings are asked on every frame of a clip
    by_clip: dict[str, list[list[str]]] = {}
    for it in items:
        by_clip.setdefault(it.clip, []).append([q.text for q in it.queries])
    for v in by_clip.values():
        assert all(x == v[0] for x in v)


@pytest.mark.unit
def test_preview_runs(tmp_path: Path) -> None:
    pv = _load("preview")
    assert pv.main(["--out", str(tmp_path), "--n", "1", "--T", "2", "--k", "4"]) == 0
    d = next(tmp_path.iterdir())
    assert (d / "f0_label.png").is_file() and (d / "f0_queries.png").is_file()
