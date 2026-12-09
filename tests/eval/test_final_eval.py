"""``tools/final_eval.py``: verdicts, prediction reuse, report/summary numbers equal a direct ``qts.eval`` scoring."""

from __future__ import annotations

import importlib.util
import json
import os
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
        ("cov_frac_m1", 0.99, True),
        ("cov_frac_m1", 0.98, False),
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
    a = _args(fe, tmp_path, fuzzy_min_len=0)  # strict convention: the substitute variant is a negative query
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
    for m in (1.0, 2.0):  # the hard-line coverage columns equal a direct scoring with the grown boxes
        grown = score(root, out / "preds" / "tiny.jsonl", ScoreConfig(margin_px=m))["ops"]["fixed"]["coverage"]["frac_ge"]
        assert s[f"cov_frac_m{m:g}"] == pytest.approx(grown)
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
    assert summ["sets"]["tiny"]["metrics"]["n_cases"] == 2  # 2 frames x (target; the one-edit variant is left out by the default fuzzy convention)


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


# ------------------------------------------------------------------------------------------------ prediction-cache key
def _run_twice(fe, tmp_path, runner, mutate):
    a = _args(fe, tmp_path, no_baselines=True)
    fe.run(a, runner)
    n = runner.calls
    fe.run(a, runner)
    assert runner.calls == n  # same inputs: reused
    mutate()
    fe.run(a, runner)
    return runner.calls - n


def test_cache_key_covers_amp_and_device(fe, tiny, tmp_path):
    runner = FakeRunner()
    base_cfg = runner.config

    def with_amp():
        runner.config = lambda: {**base_cfg(), "amp": False}

    runner.config = lambda: {**base_cfg(), "amp": True}
    assert _run_twice(fe, tmp_path, runner, with_amp) == 1  # AMP on -> off must not reuse the AMP predictions
    runner.device = "cuda"
    a = _args(fe, tmp_path, no_baselines=True)
    n = runner.calls
    fe.run(a, runner)
    assert runner.calls == n + 1  # another device: numerics and timings differ


def test_cache_key_covers_checkpoint_content_not_just_size_and_mtime(fe, tiny, tmp_path):
    ck = tmp_path / "ck.pt"
    st = ck.stat()
    runner = FakeRunner()

    def overwrite_same_size_same_mtime():
        ck.write_bytes(b"y")  # training overwrote best.pt: same path, same size
        os.utime(ck, ns=(st.st_atime_ns, st.st_mtime_ns))

    assert _run_twice(fe, tmp_path, runner, overwrite_same_size_same_mtime) == 1


def test_cache_key_covers_eval_set_index(fe, tiny, tmp_path):
    _, root = tiny
    runner = FakeRunner()

    def touch_index():
        idx = root / "index.jsonl"
        idx.write_text(idx.read_text() + "\n")
        os.utime(idx, (1, 1))

    assert _run_twice(fe, tmp_path, runner, touch_index) == 1


def test_prediction_meta_is_dropped_before_a_rerun(fe, tiny, tmp_path):
    runner = FakeRunner()
    a = _args(fe, tmp_path, no_baselines=True)
    fe.run(a, runner)
    meta = tmp_path / "out" / "preds" / "tiny.meta.json"
    assert meta.exists()

    class Boom(FakeRunner):
        def predict_set(self, root, out, limit):
            raise RuntimeError("killed")

    a.force = True
    fe.run(a, Boom())
    assert not meta.exists()  # a failed rerun must not leave the previous run's metadata next to new files


# ------------------------------------------------------------------------------------------------ cudnn benchmark / warm-up
def test_model_runner_disables_cudnn_benchmark_and_warms_up_each_set(fe, tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import torch

    import qts.infer

    calls = []

    class StubPredictor:
        amp = True

        def predict(self, rgb, texts):
            calls.append(rgb.shape)
            return [[] for _ in texts], {}

    monkeypatch.setattr(qts.infer.Predictor, "from_checkpoint", classmethod(lambda cls, *a, **k: StubPredictor()))
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"config": {}, "step": 3})
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    r = fe.ModelRunner(tmp_path / "ck.pt", "cuda:0", 2, None, True, True)  # stub predictor: the GPU is never touched
    assert torch.backends.cudnn.benchmark is False
    assert r.config()["cudnn_benchmark"] is False and r.config()["amp"] is True and r.config()["threads"] is None
    for name, shape in (("a", (30, 40)), ("b", (50, 70))):  # variable-size sets: each gets its own warm-up
        root = tmp_path / name
        _make_set(root, 2)
        (root / "frames").mkdir()
        for i in range(2):
            cv2.imwrite(str(root / "frames" / f"{i}.png"), np.zeros((*shape, 3), np.uint8))
        r.warm_up(root)
        r.warm_up(root)
    assert calls == [(30, 40, 3)] * 2 + [(50, 70, 3)] * 2


def test_report_states_timing_basis(fe, tiny, tmp_path):
    fe.run(_args(fe, tmp_path), FakeRunner())
    md = (tmp_path / "out" / "report.md").read_text()
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "cudnn.benchmark` is OFF" in md and "warm-up" in md and summ["timing_basis"] == fe.TIMING_BASIS


# ------------------------------------------------------------------------------------------------ baselines
class OcrStub:
    """Stands in for ``qts.eval.cli.main``: records argv, writes a complete (empty-detection) baseline like ocr-baseline."""

    def __init__(self, fe) -> None:
        self.fe = fe
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        out = Path(argv[argv.index("--out") + 1])
        root = Path(argv[argv.index("--eval") + 1])
        lim = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
        out.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(out, [PredLine(i, q, [], ms=1.0) for i, q in sorted(self.fe.expected_pairs(root, lim))])
        out.with_suffix(".timing.json").write_text("{}")
        if "--raw" not in argv:
            out.with_suffix(".ocr_raw_orig.jsonl").write_text("")
        return 0


def _raw(path: Path, root: Path, skip: int = 0) -> None:
    images = [it.image for it in read_index(root)][skip:]
    path.write_text("".join(json.dumps({"image": i, "config": "orig", "ms": 1.0, "lines": []}) + "\n" for i in images))


@pytest.fixture()
def gen(fe, tmp_path, monkeypatch):
    root = tmp_path / "evalset"
    _make_set(root)
    stub = OcrStub(fe)
    import qts.eval.cli

    monkeypatch.setattr(qts.eval.cli, "main", stub)
    return root, stub


def _ensure(fe, root, b, tmp_path, allow=True, force=False, limit=None, gpu=False, threads=3):
    spec = fe.SetSpec("g", str(root), baselines=(b,))
    return fe.ensure_baseline(b, spec, tmp_path / "bl", limit, threads, allow, force, gpu)


def test_missing_raw_cache_never_starts_ocr(fe, gen, tmp_path):
    root, stub = gen
    b = fe.BaselineSpec("ocr", from_raw=str(tmp_path / "no_such_raw.jsonl"), generate=True)
    p, note = _ensure(fe, root, b, tmp_path, allow=True)  # even with OCR allowed: a cache-based baseline never runs OCR
    assert p is None and "not found" in note and "no_such_raw" in note
    assert stub.calls == []


def test_raw_cache_missing_frames_is_not_a_silent_empty_baseline(fe, gen, tmp_path):
    root, stub = gen
    _raw(tmp_path / "raw.jsonl", root, skip=2)
    b = fe.BaselineSpec("ocr", from_raw=str(tmp_path / "raw.jsonl"), generate=True)
    p, note = _ensure(fe, root, b, tmp_path)
    assert p is None and "lacks 2 of the set's frames" in note and stub.calls == []


def test_cache_based_baseline_runs_matching_only_with_script_device_options(fe, gen, tmp_path):
    root, stub = gen
    _raw(tmp_path / "raw.jsonl", root)
    b = fe.BaselineSpec("ocr", from_raw=str(tmp_path / "raw.jsonl"), generate=True)
    p, _ = _ensure(fe, root, b, tmp_path, allow=False, threads=3)  # the skip switch does not block matching on an existing cache
    assert p is not None and len(stub.calls) == 1
    argv = stub.calls[0]
    assert argv[argv.index("--raw") + 1] == str(tmp_path / "raw.jsonl")
    assert "--cpu" in argv and argv[argv.index("--threads") + 1] == "3"  # device / threads are passed on every call
    assert fe.baseline_meta_path(p).exists()
    p2, _ = _ensure(fe, root, b, tmp_path)  # metadata matches: reused
    assert p2 == p and len(stub.calls) == 1


def test_ocr_switch_blocks_real_ocr_and_options_are_always_passed(fe, gen, tmp_path):
    root, stub = gen
    b = fe.BaselineSpec("ocr", generate=True)
    p, note = _ensure(fe, root, b, tmp_path, allow=False)
    assert p is None and "OCR is switched off" in note and stub.calls == []
    p, _ = _ensure(fe, root, b, tmp_path, allow=True, threads=2)
    argv = stub.calls[0]
    assert p is not None and "--cpu" in argv and argv[argv.index("--threads") + 1] == "2"
    assert "--raw" not in argv and argv[argv.index("--match") + 1] == "fuzzy" and "--det-thresh" in argv
    # GPU only when asked for explicitly
    p, _ = _ensure(fe, root, fe.BaselineSpec("ocr2", generate=True), tmp_path, allow=True, gpu=True)
    assert "--cpu" not in stub.calls[1] and "--threads" in stub.calls[1]


def test_baseline_without_metadata_is_stale(fe, gen, tmp_path):
    root, stub = gen
    b = fe.BaselineSpec("ocr", generate=True)
    p, _ = _ensure(fe, root, b, tmp_path)
    fe.baseline_meta_path(p).unlink()
    q, note = _ensure(fe, root, b, tmp_path, allow=False)  # stale and OCR off: reported, neither used nor rerun
    assert q is None and "stale" in note and "no metadata" in note and len(stub.calls) == 1
    assert p.exists()  # nothing moved or deleted while OCR is off
    q, _ = _ensure(fe, root, b, tmp_path, allow=True)  # OCR allowed: rebuilt, the old files are kept aside
    assert q == p and len(stub.calls) == 2
    assert list(p.parent.glob("*.stale-*")) and fe.check_baseline_meta(p, fe.baseline_want(b))[0]


def test_baseline_match_mode_change_rebuilds_from_existing_ocr_cache(fe, gen, tmp_path):
    root, stub = gen
    p, _ = _ensure(fe, root, fe.BaselineSpec("ocr", generate=True, match="fuzzy"), tmp_path)
    exact = fe.BaselineSpec("ocr", generate=True, match="exact")
    q, note = _ensure(fe, root, exact, tmp_path, allow=False)  # only the matching differs: the OCR cache is valid, no OCR needed
    assert q == p and note == "" and stub.calls[-1][stub.calls[-1].index("--match") + 1] == "exact"
    assert not (p.parent / "ocr.ocr_raw_orig.jsonl.stale-x").exists()
    assert (p.parent / "ocr.ocr_raw_orig.jsonl").exists()  # the raw cache was not touched
    assert json.loads(fe.baseline_meta_path(p).read_text())["match"] == "exact"


def test_baseline_ocr_setting_change_needs_ocr_and_is_reported_stale(fe, gen, tmp_path, monkeypatch):
    root, stub = gen
    b = fe.BaselineSpec("ocr", generate=True)
    p, _ = _ensure(fe, root, b, tmp_path)
    monkeypatch.setattr(fe, "OCR_MODEL", "server")
    q, note = _ensure(fe, root, b, tmp_path, allow=False)
    assert q is None and "stale" in note and "ocr_model" in note and len(stub.calls) == 1
    assert p.exists() and (p.parent / "ocr.ocr_raw_orig.jsonl").exists()  # expensive files untouched
    q, _ = _ensure(fe, root, b, tmp_path, allow=True)
    assert q == p and len(stub.calls) == 2
    assert any(x.name.startswith("ocr.ocr_raw_orig.jsonl.stale-") for x in p.parent.iterdir())  # moved aside, not deleted


def test_baseline_from_raw_changed_raw_is_rebuilt(fe, gen, tmp_path):
    root, stub = gen
    raw = tmp_path / "raw.jsonl"
    _raw(raw, root)
    b = fe.BaselineSpec("ocr", from_raw=str(raw), generate=True)
    _ensure(fe, root, b, tmp_path)
    raw.write_text(raw.read_text() + "\n")  # the cache file changed under the same path
    p, _ = _ensure(fe, root, b, tmp_path)
    assert len(stub.calls) == 2 and fe.check_baseline_meta(p, fe.baseline_want(b))[0]


def test_baseline_limit_uses_limited_dir_and_checks_meta(fe, gen, tmp_path):
    root, stub = gen
    b = fe.BaselineSpec("ocr", generate=True)
    p, _ = _ensure(fe, root, b, tmp_path, limit=2)
    assert "baselines_limit2" in str(p) and "--limit" in stub.calls[0]
    fe.baseline_meta_path(p).unlink()
    q, note = _ensure(fe, root, b, tmp_path, limit=2, allow=False)  # also a limited baseline is not trusted without metadata
    assert q is None and "stale" in note


def test_end_to_end_missing_raw_reports_note_and_runs_no_ocr(fe, gen, tmp_path, monkeypatch):
    root, stub = gen
    spec = fe.SetSpec("tiny", str(root), baselines=(fe.BaselineSpec("ocr", from_raw=str(tmp_path / "gone.jsonl"), generate=True),))
    monkeypatch.setattr(fe, "SET_BY_NAME", {"tiny": spec})
    monkeypatch.setattr(fe, "SETS", (spec,))
    (tmp_path / "ck.pt").write_bytes(b"x")
    a = _args(fe, tmp_path, baseline_dir=str(tmp_path / "bl"))
    assert fe.run(a, FakeRunner()) == 0
    assert stub.calls == []
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "not found" in summ["sets"]["tiny"]["baseline_notes"]["ocr"]
    assert "Baseline not run" in (tmp_path / "out" / "report.md").read_text()


def test_end_to_end_skip_switch_blocks_ocr_of_a_set_outside_baseline_sets(fe, gen, tmp_path, monkeypatch):
    root, stub = gen
    spec = fe.SetSpec("tiny", str(root), baselines=(fe.BaselineSpec("ocr", generate=True),))
    monkeypatch.setattr(fe, "SET_BY_NAME", {"tiny": spec})
    monkeypatch.setattr(fe, "SETS", (spec,))
    (tmp_path / "ck.pt").write_bytes(b"x")
    a = _args(fe, tmp_path, baseline_dir=str(tmp_path / "bl"))
    fe.run(a, FakeRunner())
    assert stub.calls == []  # "tiny" is neither in DEFAULT_OCR_SETS nor in --baseline-sets
    a2 = _args(fe, tmp_path, baseline_dir=str(tmp_path / "bl"), baseline_sets="tiny", no_baseline_gen=True)
    fe.run(a2, FakeRunner())
    assert stub.calls == []  # --no-baseline-gen wins over --baseline-sets
    a3 = _args(fe, tmp_path, baseline_dir=str(tmp_path / "bl"), baseline_sets="tiny")
    fe.run(a3, FakeRunner())
    assert len(stub.calls) == 1 and "--cpu" in stub.calls[0]


def test_unknown_baseline_set_rejected(fe, tmp_path):
    with pytest.raises(SystemExit):
        fe.run(_args(fe, tmp_path, baseline_sets="nope"), FakeRunner())


def test_every_report_number_is_the_scorers(fe, tiny, tmp_path):
    fe.run(_args(fe, tmp_path), FakeRunner(offset=0.5))
    out = tmp_path / "out"
    summ = json.loads((out / "summary.json").read_text())
    m = summ["sets"]["tiny"]["metrics"]
    rep = json.loads((out / "scores" / "tiny" / "fake.json").read_text())  # the scorer's own report of the same run
    o = rep["ops"]["fixed"]
    assert m["f1_gap"] == pytest.approx(o["instance"]["iou50"]["f1"] - o["instance"]["iou70"]["f1"])
    assert m["ap50"] == pytest.approx(rep["ap"]["iou50"]["ap"]) and m["idf1"] == pytest.approx(o["tracking"]["idf1"])
    assert m["spill"] == pytest.approx(o["spill"]["ratio"]) and m["query_fpr"] == pytest.approx(o["query"]["fpr"])
    assert m["ms_frame"] == pytest.approx(rep["speed"]["ms_per_frame_mean"]) and m["n_cases"] == rep["n_cases"]
    assert summ["sets"]["tiny"]["operating_points"]["best_f1_tau"] == pytest.approx(rep["ops"]["best_f1"]["tau"])


# ------------------------------------------------------------------------------------------------ conventions of the report
TARGET = "alpha beta"


def _make_case_set(root: Path, n: int = 6) -> None:
    """A case-video-like set: the hand-labelled target plus an OCR-generated positive whose box is wrong, and a variant."""
    items = []
    for i in range(n):
        qs = [
            pos(TARGET, [rect(20 + 3 * i, 40, 120, 20)], tracks=[7]),
            pos("auto text", [rect(20, 100, 80, 20)], tracks=[8]),
            neg("alpha bexa", "substitute"),
            neg("beta alpha", "shuffle"),
        ]
        items.append(item(f"frames/{i}.png", qs, clip="c", frame=i))
    write_index(root, items)


class CaseRunner(FakeRunner):
    """Target 1 px inside the GT box on every side (bare coverage 88%); the auto text 3 px off; the variant fires at 0.8."""

    def predict_set(self, root, out, limit):
        self.calls += 1
        lines = []
        for it in read_index(root):
            for q in it.queries:
                if q.text == TARGET:
                    dets = [Detection(quad=rect(s.quad[0, 0] + 1, s.quad[0, 1] + 1, 118, 18), score=0.9, track_id=7) for s in q.spans]
                elif q.spans:
                    dets = [Detection(quad=s.quad + 3.0, score=0.9, track_id=8) for s in q.spans]
                else:
                    dets = [Detection(quad=rect(20, 40, 120, 20), score=0.8 if q.neg_kind == "substitute" else 0.1)]
                lines.append(PredLine(it.image, q.text, dets, ms=1.0))
        write_predictions(out, lines)
        return {"frames": 6.0}


@pytest.fixture()
def case_set(fe, tmp_path, monkeypatch):
    root = tmp_path / "caseset"
    _make_case_set(root)
    (tmp_path / "ck.pt").write_bytes(b"x")
    base = [PredLine(it.image, q.text, [Detection(quad=s.quad, score=0.9) for s in q.spans]) for it in read_index(root) for q in it.queries]
    write_predictions(tmp_path / "base.jsonl", base)
    b = fe.BaselineSpec("ocr_like", pred=str(tmp_path / "base.jsonl"))
    case = fe.SetSpec("tcase", str(root), baselines=(b,), hard_queries=(TARGET,), auto_gt=True, thr_sweep=True, by_query=True)
    other = fe.SetSpec("tother", str(root), hard_queries=(TARGET,), in_hard_table=False, auto_gt=True)
    monkeypatch.setattr(fe, "SET_BY_NAME", {"tcase": case, "tother": other})
    monkeypatch.setattr(fe, "SETS", (case, other))
    return root


def test_hard_line_scores_only_the_hard_queries_and_judges_the_deployed_margin(fe, case_set, tmp_path):
    assert fe.run(_args(fe, tmp_path), CaseRunner()) == 0
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())["sets"]["tcase"]
    hard, full = summ["metrics"], summ["metrics_full_set"]
    assert hard["n_gt"] == 6 and full["n_gt"] == 12 and summ["hard_queries"] == [TARGET]
    assert hard["corner_mean"] < 0.1 < full["corner_mean"]  # the 3 px off auto text would fail the line, it is not scored
    assert hard["cov_frac"] == 0.0 and hard["cov_frac_m1"] == 1.0 and hard["cov_frac_m2"] == 1.0
    assert summ["verdict"]["pass"] is True and summ["verdict"]["checks"]["cov_frac_m1"] is True


def test_bare_coverage_does_not_decide_the_verdict(fe, case_set, tmp_path):
    class Tight(CaseRunner):  # 3 px inside: even +1 px does not cover 90%
        def predict_set(self, root, out, limit):
            self.calls += 1
            lines = [
                PredLine(it.image, q.text, [Detection(quad=rect(s.quad[0, 0] + 3, s.quad[0, 1] + 3, 114, 14), score=0.9, track_id=7) for s in q.spans])
                for it in read_index(root)
                for q in it.queries
            ]
            write_predictions(out, lines)
            return {}

    fe.run(_args(fe, tmp_path), Tight())
    v = json.loads((tmp_path / "out" / "summary.json").read_text())["sets"]["tcase"]["verdict"]
    assert v["checks"]["cov_frac_m1"] is False and not v["pass"]


def test_report_layout_of_the_new_conventions(fe, case_set, tmp_path):
    fe.run(_args(fe, tmp_path), CaseRunner())
    md = (tmp_path / "out" / "report.md").read_text()
    sec1 = md[md.index("## 1. Hard line") : md.index("## 2. ")]
    assert "tcase (hand-labelled target name)" in sec1 and "tother" not in sec1  # one row for the case video, no duplicate sets
    assert "--fuzzy-min-len 6" in md and "OCR-generated" in md and f"`{TARGET}`" in md  # convention + hard queries listed
    assert "+1 px = deployed margin" in sec1 and "bare (shown only)" in sec1 and "+2 px (shown only)" in sec1
    sec3 = md[md.index("## 3. Secondary") : md.index("## 4. ")]
    assert "Variant hit rate" in sec3 and "not a false-positive rate" in sec3
    neg = sec3[sec3.index("by `neg_kind`") : sec3.index("### IDF1")]
    assert "shuffle" in neg and "substitute" not in neg.split("\n", 6)[-1]  # only true negatives get a row
    full = sec3[sec3.index("Full-set rows") :]
    assert "unreliable" in full and "PASS" not in full and "FAIL" not in full and "tother" in full
    assert "hard queries at other thresholds" in md and "0.30" in md and "0.40" in md and "0.50" in md
    assert "Per-query box quality: tcase" in md and "+1 px" in md


def test_variant_hit_rate_in_summary_for_model_and_baseline(fe, case_set, tmp_path):
    fe.run(_args(fe, tmp_path), CaseRunner())
    v = json.loads((tmp_path / "out" / "summary.json").read_text())["sets"]["tcase"]["variant_hits"]
    assert v["fake"]["n"] == 6 and v["fake"]["hit"] == 6 and v["fake"]["rate"] == 1.0
    assert v["ocr_like"]["n"] == 6 and v["ocr_like"]["hit"] == 0  # the baseline predicts nothing for the variant
    md = (tmp_path / "out" / "report.md").read_text()
    assert "100.0% (6/6)" in md and "0.0% (0/6)" in md


def test_fuzzy_min_len_zero_is_the_strict_convention(fe, case_set, tmp_path):
    fe.run(_args(fe, tmp_path, fuzzy_min_len=0), CaseRunner())
    md = (tmp_path / "out" / "report.md").read_text()
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "strict convention" in md and summ["fuzzy_min_len"] == 0
    assert summ["sets"]["tcase"]["variant_hits"]["fake"]["n"] == 0
    assert summ["sets"]["tcase"]["metrics_full_set"]["neg_by_kind"]["substitute"]["fp"] == 6  # variants count as false positives again


def test_threshold_table_and_by_query_rows(fe, case_set, tmp_path):
    fe.run(_args(fe, tmp_path), CaseRunner())
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())["sets"]["tcase"]
    assert [r["tau"] for r in summ["threshold_table"]] == [0.3, 0.4, 0.5]
    assert all(r["cov_frac_m1"] == 1.0 and r["n_gt"] == 6 for r in summ["threshold_table"])
    bq = summ["by_query"]
    assert [r["query"] for r in bq["rows"]] == [TARGET] and bq["rows"][0]["n"] == 6  # hard queries only
    assert bq["cov_deploy"][TARGET] == 1.0 and bq["rows"][0]["cov_ge"] == 0.0 and bq["rows"][0]["left"] == pytest.approx(0.05)


def test_hard_table_without_verdicts(fe):
    row = {"n_cases": 3, "n_gt": 3, "corner_mean": 0.5, "cov_frac_m1": 0.1, "cov_frac": 0.1, "cov_frac_m2": 0.2}
    assert "FAIL" in fe.hard_table([("x", row)]) and "FAIL" not in fe.hard_table([("x", row)], verdicts=False)
    t = fe.hard_table([("x", row)], verdicts=False).splitlines()
    assert len({ln.count("|") for ln in t}) == 1  # separator and rows have the same number of columns
