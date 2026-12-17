from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
import stub_synth
import torch

from qts.data.dataset import DataConfig, make_loader
from qts.infer import Predictor, run_evalset
from qts.io import detection_from_dict, read_index
from qts.model.config import ModelConfig
from qts.train import Config, load_config, lr_at, train


@pytest.mark.unit
def test_loader_batches_stub_stream() -> None:
    here = Path(__file__).resolve().parent
    cfg = DataConfig(generator=f"{here / 'stub_synth.py'}:StubGenerator", query_sampler=f"{here / 'stub_synth.py'}:sample_queries",
                     num_workers=0, glyph_bucket=64)
    cfg.aug.crop = (320, 320)
    cfg.aug.p_warp = 0.5
    batches = list(make_loader(cfg, 2, 6))
    assert len(batches) == 3
    b = batches[0]
    assert b["image"].shape == (2, 320, 320, 3) and b["image"].dtype == torch.uint8
    assert b["match"].shape == (2, 6, 80, 80) and b["span_map"].shape == (2, 6, 80, 80)
    assert b["glyphs"].shape[0] % 64 == 0 and b["glyphs"].shape[1:] == (32, 32)
    assert b["qidx"].shape == b["qmask"].shape and b["qidx"].max() < b["glyphs"].shape[0]
    assert b["qmask"].any(-1)[b["qvalid"]].all() and b["qmask"].shape[2] <= 64
    assert b["char_glyph"].max() < b["glyphs"].shape[0]
    assert not b["glyph_blank"][b["qidx"][b["qmask"]]].all()  # query characters are real classes
    again = next(iter(make_loader(cfg, 2, 6)))  # item i is a pure function of (seed, i)
    assert torch.equal(again["image"], b["image"]) and torch.equal(again["match"], b["match"])
    resumed = next(iter(make_loader(cfg, 2, 6, start_sample=2)))
    assert torch.equal(resumed["image"], batches[1]["image"])


@pytest.mark.unit
def test_ema_keeps_tracking_after_memory_format_change() -> None:
    """Predictor converts the EMA model to channels_last (on CUDA) for in-training evals; the EMA must keep updating."""
    from qts.train import ModelEMA

    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    ema = ModelEMA(model, decay=0.5, warmup=1)
    ema.update(model)
    ema.ema.to(memory_format=torch.channels_last)  # new storage for the 4-D conv weight
    before = ema.ema[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
    ema.update(model)
    assert not torch.equal(ema.ema[0].weight, before)


@pytest.mark.unit
def test_config_overrides_and_schedule() -> None:
    cfg = load_config(None, ["train.steps=100", "train.warmup_steps=10", "data.aug.crop=[320, 320]", "model.c4=48"])
    assert cfg.train.steps == 100 and cfg.data.aug.crop == (320, 320) and cfg.model.c4 == 48
    with pytest.raises(KeyError):
        load_config(None, ["train.no_such_key=1"])
    lrs = [lr_at(s, cfg.train) for s in range(100)]
    assert lrs[0] < lrs[9] == pytest.approx(cfg.train.lr) and lrs[-1] < 0.05 * cfg.train.lr
    assert all(a >= b for a, b in itertools.pairwise(lrs[10:]))


@pytest.mark.integration
def test_train_eval_resume_and_predict(tmp_path: Path, tiny_cfg: ModelConfig) -> None:
    """Three steps with a tiny network: logging, checkpoint, eval hook, resume, prediction file."""
    triples = stub_synth.make_overfit_set(2, seed=5)
    root = stub_synth.write_evalset(tmp_path / "val", triples)
    cfg = Config()
    cfg.model = tiny_cfg
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.train.device = device
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.steps, cfg.train.batch_size, cfg.train.warmup_steps = 2, 2, 1
    cfg.train.log_every = cfg.train.ckpt_every = cfg.train.eval_every = 1
    cfg.train.eval_sets = [str(root), str(tmp_path / "missing_set")]  # a missing set is skipped, not fatal
    cfg.train.eval_limit = None
    cfg.data.num_workers = 0
    cfg.data.enc.num_queries = 15
    res = train(cfg, fixed=triples)
    run = tmp_path / "run"
    assert res["step"] == 2 and (run / "last.pt").exists() and (run / "config.yaml").exists()
    text = (run / "train.log").read_text()
    assert "step 2/2" in text and "it/s" in text and "data-wait" in text and "eval val @ step 2" in text
    assert list((run / "tb").glob("events.*"))
    cfg.train.steps = 3
    res2 = train(cfg, resume="auto", fixed=triples)
    assert res2["step"] == 3 and "resumed from" in (run / "train.log").read_text()
    pred = Predictor.from_checkpoint(run / "last.pt", device=device, amp=False)
    summary = run_evalset(pred, root, tmp_path / "pred.jsonl")
    lines = [json.loads(x) for x in (tmp_path / "pred.jsonl").read_text().splitlines()]
    items = list(read_index(root))
    assert len(lines) == sum(len({q.text for q in it.queries}) for it in items) == summary["lines"]
    assert {"image", "query", "dets", "ms"} <= set(lines[0]) and lines[0]["ms"] > 0
    for ln in lines:
        for d in ln["dets"]:
            assert detection_from_dict(d).quad.shape == (4, 2)
    # the shared per-frame time sits on the first line of each image
    first = {}
    for ln in lines:
        first.setdefault(ln["image"], ln["ms"])
    assert all(first[ln["image"]] >= ln["ms"] for ln in lines)


@pytest.mark.integration
def test_skipped_nonfinite_step_still_reaches_final_step(tmp_path: Path, tiny_cfg: ModelConfig, monkeypatch) -> None:
    """A skipped non-finite step uses up a batch; training must still reach train.steps and write last.pt."""
    from qts.model import loss as L

    orig = L.QTSLoss.forward
    calls = {"n": 0}

    def fwd(self, *a, **k):
        loss, logs = orig(self, *a, **k)
        calls["n"] += 1
        return (loss * float("nan") if calls["n"] == 1 else loss), logs

    monkeypatch.setattr(L.QTSLoss, "forward", fwd)
    cfg = Config()
    cfg.model = tiny_cfg
    cfg.train.device = "cpu"
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.steps, cfg.train.batch_size, cfg.train.warmup_steps = 3, 2, 1
    cfg.train.log_every, cfg.train.ckpt_every = 1, 100
    cfg.data.num_workers = 0
    cfg.data.enc.num_queries = 15
    res = train(cfg, fixed=stub_synth.make_overfit_set(2, seed=5))
    assert calls["n"] == 4  # one skipped + three real steps
    assert res["step"] == 3 and (tmp_path / "run" / "last.pt").exists()


@pytest.mark.unit
def test_evalset_directory_as_training_source(tmp_path: Path) -> None:
    here = Path(__file__).resolve().parent
    root = stub_synth.write_evalset(tmp_path / "set", stub_synth.make_overfit_set(2, seed=9))
    cfg = DataConfig(source="evalset", root=str(root), query_sampler=f"{here / 'stub_synth.py'}:sample_queries", num_workers=0)
    cfg.aug.crop = (320, 320)
    b = next(iter(make_loader(cfg, 2, 4)))
    assert b["image"].shape == (2, 320, 320, 3) and b["qvalid"].any()
    cfg.resample_queries = False  # stored queries: the frame is used as is, without augmentation
    cfg.enc.num_queries = 15
    b = next(iter(make_loader(cfg, 2, 4)))
    assert b["image"].shape == (2, 640, 640, 3) and b["qvalid"].sum() == 30 and (b["match"] == 1).any()
