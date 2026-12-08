"""Pytest entry for the wiring check. It trains for about two minutes on the GPU, so it only runs when
asked for: ``QTS_RUN_OVERFIT=1 pytest tests/model/test_overfit.py -m integration``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(os.environ.get("QTS_RUN_OVERFIT") != "1", reason="set QTS_RUN_OVERFIT=1 to run (about 2 minutes of GPU)")
def test_overfit_wiring(tmp_path: Path) -> None:
    import overfit_check

    summary = overfit_check.run(steps=600, out=str(tmp_path / "overfit"))
    m = summary["final"]["ema"]
    assert m["f1"] >= 0.95, m
    assert m["near_miss_fired"] == 0, m
    assert m["corner_err_mean"] <= 0.15, m
