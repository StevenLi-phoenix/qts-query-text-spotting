"""``tools/final_eval.py``: verdicts, prediction reuse, report/summary numbers equal a direct ``qts.eval`` scoring."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from qts_eval_helpers import item, neg, pos, rect

from qts.eval.metrics import ScoreConfig, score
from qts.eval.predictions import PredLine, write_predictions
from qts.io import read_index, write_index
from qts.types import Detection

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def fe():
    spec = importlib.util.spec_from_file_location("final_eval_tool", REPO / "tools" / "final_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["final_eval_tool"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_set(root: Path, n: int = 6) -> None:
    items = []
    for i in range(n):
        q = pos("alpha beta", [rect(20 + 3 * i, 40, 120, 20)], tracks=[7])
        items.append(item(f"frames/{i}.png", [q, neg("alpha bexa", "substitute")], clip="c", frame=i))
    write_index(root, items)


class FakeRunner:
    """Predicts the GT (shifted by a fixed jitter-free offset) without a model; counts its calls."""

    device = "cpu"

    def __init__(self, offset: float = 1.0) -> None:
        self.offset = offset
        self.calls = 0

    def config(self) -> dict:
        return {"decode": {"bin_thr": 0.3, "min_score": 0.15}, "scales": [1.0], "weights": "ema", "step": 1}

    def predict_set(self, root: Path, out: Path, limit: int | None) -> dict[str, float]:
        self.calls += 1
        lines = []
        for n, it in enumerate(read_index(root)):
            if limit is not None and n >= limit:
                break
            for k, q in enumerate(it.queries):
                dets = [Detection(quad=s.quad + self.offset, score=0.9, track_id=7) for s in q.spans]
                if q.neg_kind:  # a low-score false positive on the near-miss string
                    dets = [Detection(quad=rect(20, 40, 120, 20), score=0.2)]
                lines.append(PredLine(it.image, q.text, dets, ms=5.0 if k == 0 else 0.0))
        write_predictions(out, lines)
        return {"frames": float(n + 1), "ms_frame_mean": 5.0}


def _args(fe, tmp_path: Path, **kw):
    ns = fe.parse_args(["--ckpt", str(tmp_path / "ck.pt"), "--name", "fake", "--out", str(tmp_path / "out"), *kw.pop("argv", [])])
    ns.skip_baseline_gen = set()
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture()
def tiny(fe, tmp_path, monkeypatch):
    root = tmp_path / "evalset"
    _make_set(root)
    (tmp_path / "ck.pt").write_bytes(b"x")
    # baseline: an existing OCR-like prediction that finds the target 4 px off (corner error 0.2 of the text height)
    items = list(read_index(root))
    base = [
        PredLine(it.image, q.text, [Detection(quad=s.quad + 4.0, score=0.8) for s in q.spans], ms=100.0 if k == 0 else 0.0)
        for it in items
        for k, q in enumerate(it.queries)
    ]
    write_predictions(tmp_path / "base.jsonl", base)
    spec = fe.SetSpec("tiny", str(root), baselines=(fe.BaselineSpec("ocr_like", pred=str(tmp_path / "base.jsonl")),))
    monkeypatch.setattr(fe, "SET_BY_NAME", {"tiny": spec})
    monkeypatch.setattr(fe, "SETS", (spec,))
    return spec, root


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("corner_mean", 0.10, True),
        ("corner_mean", 0.101, False),
        ("corner_p90", 0.2, True),
        ("f1_gap", 0.0500001, False),
        ("jitter_mean", None, None),  # no clip sequence: not applicable
        ("jitter_mean", 0.03, False),
        ("corner_mean", None, False),  # required metric without data fails
        ("cov_frac", 0.99, True),
        ("cov_frac", 0.98, False),
    ],
)
def test_check_value(fe, key, value, expected):
    assert fe.check_value(key, value) is expected


def test_score_limit_matches_limited_prediction(tmp_path):
    root = tmp_path / "s"
    _make_set(root, 6)
    items = list(read_index(root))[:3]
    lines = [PredLine(it.image, q.text, [Detection(quad=s.quad, score=0.9) for s in q.spans]) for it in items for q in it.queries]
    write_predictions(tmp_path / "p.jsonl", lines)
    full = score(root, tmp_path / "p.jsonl", ScoreConfig())
    lim = score(root, tmp_path / "p.jsonl", ScoreConfig(limit=3))
    assert full["counts"]["n_missing_lines"] == 6 and lim["counts"]["n_missing_lines"] == 0
    assert lim["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(1.0)
    assert full["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(0.5)


def test_end_to_end_numbers_equal_direct_scoring(fe, tiny, tmp_path):
    spec, root = tiny
    runner = FakeRunner(offset=0.5)
    a = _args(fe, tmp_path)
    assert fe.run(a, runner) == 0
    out = tmp_path / "out"
    md = (out / "report.md").read_text()
    summ = json.loads((out / "summary.json").read_text())
    assert md.index("Hard line") < md.index("Secondary") < md.index("OCR-pipeline baselines")
    assert "ocr_like" in md and "tiny" in md
    direct = score(root, out / "preds" / "tiny.jsonl", ScoreConfig(name="fake", group_by=spec.group_by))
    s = summ["sets"]["tiny"]["metrics"]
    d = direct["ops"]["fixed"]
    assert s["corner_mean"] == pytest.approx(d["corner_err"]["strict"]["mean"])
    assert s["corner_p90"] == pytest.approx(d["corner_err"]["strict"]["p90"])
    assert s["f1_50"] == pytest.approx(d["instance"]["iou50"]["f1"])
    assert s["f1_70"] == pytest.approx(d["instance"]["iou70"]["f1"])
    assert s["cov_frac"] == pytest.approx(d["coverage"]["frac_ge"])
    assert s["jitter_mean"] == pytest.approx(d["tracking"]["jitter"]["mean"])
    assert s["neg_by_kind"]["substitute"]["fp"] == 0  # the 0.2-score false positive is below tau 0.5
    assert summ["sets"]["tiny"]["verdict"]["pass"] is True
    base = summ["sets"]["tiny"]["baselines"]["ocr_like"]["row"]
    assert base["corner_mean"] > 0.1 and not fe.verdict(base)["pass"]  # 4 px off a 20 px text: FAIL on the hard line
    assert (out / "scores" / "tiny" / "fake.json").exists() and (out / "scores" / "tiny" / "ocr_like.txt").exists()


def test_prediction_reuse_force_and_incomplete(fe, tiny, tmp_path):
    runner = FakeRunner()
    a = _args(fe, tmp_path, no_baselines=True)
    fe.run(a, runner)
    assert runner.calls == 1
    fe.run(a, runner)  # complete and same settings: reused
    assert runner.calls == 1
    a.force = True
    fe.run(a, runner)
    assert runner.calls == 2
    a.force = False
    pred = tmp_path / "out" / "preds" / "tiny.jsonl"
    pred.write_text("".join(pred.read_text().splitlines(True)[:-3]))  # truncated file is not complete
    fe.run(a, runner)
    assert runner.calls == 3
    a.limit = 2  # another limit: not reusable
    fe.run(a, runner)
    assert runner.calls == 4
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summ["sets"]["tiny"]["metrics"]["n_cases"] == 4  # 2 frames x 2 queries


def test_legacy_baseline_gets_restricted_model_row(fe, tiny, tmp_path, monkeypatch):
    spec, root = tiny
    only = [PredLine(it.image, "alpha beta", [Detection(quad=q.spans[0].quad, score=0.9)]) for it in read_index(root) for q in it.queries[:1]]
    write_predictions(tmp_path / "legacy.jsonl", only)
    spec2 = fe.SetSpec("tiny", str(root), baselines=(fe.BaselineSpec("legacy", pred=str(tmp_path / "legacy.jsonl"), only_predicted_queries=True),))
    monkeypatch.setattr(fe, "SET_BY_NAME", {"tiny": spec2})
    monkeypatch.setattr(fe, "SETS", (spec2,))
    assert fe.run(_args(fe, tmp_path), FakeRunner()) == 0
    b = json.loads((tmp_path / "out" / "summary.json").read_text())["sets"]["tiny"]["baselines"]["legacy"]
    assert b["n_queries"] == 1 and b["restricted_model_row"]["n_cases"] == 6
    assert "only 1 query string" in (tmp_path / "out" / "report.md").read_text()


def test_failed_set_is_reported_not_fatal(fe, tiny, tmp_path):
    class Boom(FakeRunner):
        def predict_set(self, root, out, limit):
            raise RuntimeError("cuda out of memory")

    assert fe.run(_args(fe, tmp_path), Boom()) == 1
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Failed sets" in md and "cuda out of memory" in md


def test_unknown_set_rejected(fe, tmp_path):
    with pytest.raises(SystemExit):
        fe.run(_args(fe, tmp_path, sets="nope"), FakeRunner())
