from __future__ import annotations

import logging

import pytest
import torch
from conftest import make_batch

from qts.model.chain import CHAIN_CHANNELS, ChainVerifier, chain_maps, chain_maps_bucketed, chain_stack
from qts.model.config import ModelConfig
from qts.model.loss import LossConfig, QTSLoss
from qts.model.qts import build_model, load_weights


def _line(values: list[float], step: int = 3, h: int = 6, row: int = 3) -> torch.Tensor:
    """One query whose characters sit left to right, ``step`` cells apart, with the given attention."""
    att = torch.zeros(1, len(values), h, 4 + step * len(values))
    for i, v in enumerate(values):
        att[0, i, row, 2 + step * i] = v
    return att


def _m(att: torch.Tensor, ink: torch.Tensor | None = None, qlen: int | None = None, r: int = 3) -> float:
    n, length = att.shape[:2]
    ink = torch.ones(n, length, dtype=torch.bool) if ink is None else ink
    return float(chain_maps(att, ink, torch.tensor([qlen or length]), r)[0].max())


@pytest.mark.unit
def test_chain_value_is_the_weakest_character() -> None:
    att = _line([0.9, 0.8, 0.3, 0.7, 0.6])
    m, pfx, sfx = chain_maps(att, torch.ones(1, 5, dtype=torch.bool), torch.tensor([5]), 3)
    assert float(m.max()) == pytest.approx(0.3)
    assert int((m > 0).sum()) == 5 and torch.all(m[m > 0] == m.max())  # every glyph of the line carries the same value
    # progress = bottleneck of the partial chain x share of the query it covers
    assert float(pfx.max()) == pytest.approx(max(0.9 / 5, 0.8 * 2 / 5, 0.3)) and float(sfx.max()) == pytest.approx(0.3)


@pytest.mark.unit
@pytest.mark.parametrize("length", [3, 12, 33, 64])
def test_one_wrong_character_vetoes_a_line_of_any_length(length: int) -> None:
    good = _line([0.7] * length)
    assert _m(good) == pytest.approx(0.7)  # no decay with length
    for j in {0, length // 2, length - 1}:
        bad = good.clone()
        bad[0, j] = 0
        bad[0, j, 3, 2 + 3 * j] = 0.01  # residual attention at the wrong glyph
        m = chain_maps(bad, torch.ones(1, length, dtype=torch.bool), torch.tensor([length]), 3)[0]
        assert float(m.max()) == pytest.approx(0.01)  # the whole line drops, not only the neighbourhood
        gone = good.clone()
        gone[0, j] = 0
        assert _m(gone) == 0.0


@pytest.mark.unit
def test_chain_needs_order_and_reach() -> None:
    att = _line([0.9, 0.8, 0.7, 0.6])
    swapped = att.clone()
    swapped[0, [1, 2]] = swapped[0, [2, 1]]
    assert _m(swapped) == 0.0  # same glyphs, wrong order
    assert _m(_line([0.9, 0.8, 0.7], step=4)) == 0.0  # next glyph 4 cells away, reach is 3
    assert _m(_line([0.9, 0.8, 0.7], step=4), r=4) == pytest.approx(0.7)
    other_row = _line([0.9, 0.8, 0.7], h=12)
    other_row[0, 1] = other_row[0, 1].roll(5, 0)  # middle character five rows below: not the same line
    assert _m(other_row) == 0.0


@pytest.mark.unit
def test_spaces_pass_and_padding_is_ignored() -> None:
    att = _line([0.9, 0.0, 0.7, 0.6])  # character 1 is a space: no attention anywhere
    ink = torch.tensor([[True, False, True, True]])
    assert _m(att, ink) == pytest.approx(0.6)
    assert _m(att) == 0.0  # the same string with an inked character there has no chain
    wide = _line([0.9, 0.0, 0.0, 0.7], step=3)  # two spaces: 9 cells between the glyphs, each space adds reach
    assert _m(wide, torch.tensor([[True, False, False, True]])) == pytest.approx(0.7)
    padded = torch.cat([_line([0.9, 0.8, 0.7]), torch.rand(1, 5, 6, 13)], 1)
    assert _m(padded, qlen=3) == pytest.approx(0.7)


@pytest.mark.unit
def test_progress_maps() -> None:
    att = _line([0.9, 0.8, 0.0, 0.7, 0.6])  # third character missing
    _, pfx, sfx = chain_maps(att, torch.ones(1, 5, dtype=torch.bool), torch.tensor([5]), 3)
    assert float(pfx.max()) == pytest.approx(0.8 * 2 / 5)  # the prefix chain got two of five characters far
    assert float(sfx.max()) == pytest.approx(0.6 * 2 / 5)


@pytest.mark.unit
def test_bucketed_recursion_is_exact() -> None:
    torch.manual_seed(0)
    n, length = 13, 40
    att = torch.rand(n, length, 10, 24) ** 3
    qlen = torch.tensor([40, 1, 3, 8, 9, 16, 17, 31, 32, 33, 5, 2, 12])
    ink = torch.rand(n, length) > 0.15
    for a, b in zip(chain_maps(att, ink, qlen, 2), chain_maps_bucketed(att, ink, qlen, 2)):
        assert torch.equal(a, b)


@pytest.mark.unit
def test_second_scale_bridges_wide_gaps() -> None:
    att = _line([0.9, 0.8, 0.7], step=5, h=8, row=4)  # glyphs 5 cells apart
    stack = chain_stack(att, torch.ones(1, 3, dtype=torch.bool), torch.tensor([3]), 3)
    assert stack.shape == (1, 2, 3, 8, att.shape[3])
    assert float(stack[0, 0, 0].max()) == 0.0  # fine scale: out of reach
    assert float(stack[0, 1, 0].max()) == pytest.approx(0.7)  # coarse scale: chained
    feats, u, m = ChainVerifier(3, 0.02)(att, torch.ones(1, 3, dtype=torch.bool), torch.tensor([3]))
    assert feats.shape[1] == CHAIN_CHANNELS and u.shape == m.shape == (1, 2, 8, att.shape[3])
    assert float(u[0, 1].max().detach()) > 0 > float(u[0, 0].max().detach())


@pytest.mark.unit
def test_old_checkpoint_loads_and_gives_identical_output(tiny_cfg: ModelConfig, scenes: list, caplog: pytest.LogCaptureFixture) -> None:
    torch.manual_seed(0)
    old = build_model(ModelConfig.from_dict({**tiny_cfg.to_dict(), "chain": False})).eval()
    new = build_model(tiny_cfg).eval()
    state = old.state_dict()
    assert not any(k.startswith(("chain.", "aggregator.chain_")) for k in state)
    with pytest.raises(RuntimeError):
        new.load_state_dict(state)  # strict loading would refuse
    fresh = load_weights(new, state)
    assert fresh and all(k.startswith(("chain.", "aggregator.chain_")) for k in fresh)
    batch = make_batch(scenes[:1])
    args = (batch["image"].permute(0, 3, 1, 2), batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    with torch.no_grad():
        a, b = old(*args), new(*args)
    assert torch.equal(a["match"], b["match"]) and torch.equal(a["geo"], b["geo"])
    assert "chain_u" in b and "chain_u" not in a
    broken = {k: v for k, v in state.items() if not k.startswith("aligner.key")}
    with pytest.raises(RuntimeError, match="missing keys"):
        load_weights(build_model(tiny_cfg), broken)
    # weights with the chain head load into a configuration without it (the head is dropped, with a note)
    with caplog.at_level(logging.INFO, logger="qts.model.qts"):
        load_weights(old, new.state_dict())
    assert any("dropped" in r.message for r in caplog.records)


@pytest.mark.unit
def test_match_without_ink_flags_warns_once(tiny_cfg: ModelConfig, caplog: pytest.LogCaptureFixture) -> None:
    model = build_model(tiny_cfg).eval()
    feats = model.encode_image(torch.rand(1, 3, 64, 96))
    enc = model.encode_queries(model.embed_glyphs(torch.rand(4, 1, 32, 32)), torch.arange(4)[None, None], torch.ones(1, 1, 4, dtype=torch.bool))
    assert "qink" not in enc
    with caplog.at_level(logging.WARNING, logger="qts.model.qts"), torch.no_grad():
        model.match(feats, enc)
        model.match(feats, enc)
    assert sum("qink" in r.message for r in caplog.records) == 1
    blank = torch.tensor([False, True, False, False])
    enc2 = model.encode_queries(model.embed_glyphs(torch.rand(4, 1, 32, 32)), torch.arange(4)[None, None], torch.ones(1, 1, 4, dtype=torch.bool), blank)
    assert enc2["qink"].tolist() == [[[True, False, True, True]]]


@pytest.mark.unit
def test_chain_and_hard_negative_losses(tiny_cfg: ModelConfig, scenes: list) -> None:
    """Targets come from the labels: the whole-line query has a chain on its line and none on the
    off-by-one twin; the twin's cells are hard negatives of that query."""
    torch.manual_seed(0)
    model = build_model(tiny_cfg)
    batch = make_batch(scenes[:1])
    out = model(batch["image"].permute(0, 3, 1, 2), batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    out["align"]["logits"].retain_grad()
    out["match"].retain_grad()
    crit = QTSLoss(LossConfig())
    loss, logs = crit(out, batch, model)
    assert torch.isfinite(loss) and float(logs["chain"]) > 0 and float(logs["hardneg"]) > 0
    assert float(logs["hardneg_cells"]) > 0 and 0 < float(logs["chain_tgt_match"]) <= 1
    # chain loss alone reaches the alignment logits and nothing else of the match map
    model.zero_grad()
    out = model(batch["image"].permute(0, 3, 1, 2), batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    out["align"]["logits"].retain_grad()
    crit._align_aux(out, batch, model)
    _, _, _, l_hard, l_chain, _ = crit._match_geo(out, batch)
    l_chain.backward(retain_graph=True)
    assert out["align"]["logits"].grad.abs().sum() > 0
    # hard-negative cells: only negatives, only on / next to characters that align to the query
    _, label, queries = scenes[0]
    whole = queries[0]  # the first query of the stub scene is the whole line; its twin is the next instance
    assert len(whole.spans) == 1 and label.instances[1].text != whole.text
    twin_quad = label.instances[1].quad
    cy, cx = int(twin_quad[:, 1].mean() // 4), int(twin_quad[:, 0].mean() // 4)
    match_tgt = batch["match"][0, 0]
    assert match_tgt[cy, cx] == 0  # the twin line is a negative for the whole-line query ...
    g = torch.autograd.grad(l_hard, out["match"], retain_graph=True)[0][0, 0]
    assert g[cy - 1 : cy + 2, cx - 2 : cx + 3].abs().sum() > 0  # ... and carries the hard-negative gradient
    assert g[match_tgt == 1].abs().sum() == 0 and g[match_tgt == 255].abs().sum() == 0
    far = torch.zeros_like(match_tgt, dtype=torch.bool)
    far[-6:, :6] = True  # an empty corner of the frame
    assert g[far].abs().sum() == 0


@pytest.mark.unit
def test_chain_target_follows_the_labelled_alignment(tiny_cfg: ModelConfig, scenes: list) -> None:
    import torch.nn.functional as F

    from qts.model.head import pack_tokens

    batch = make_batch(scenes[:1])
    b, k, length = batch["qmask"].shape
    h4, w4 = batch["char_map"].shape[1:]
    pack = pack_tokens(batch["qmask"])
    t = pack["order"].shape[1]
    inv = torch.full((b, k * length), -1, dtype=torch.long)
    inv.scatter_(1, pack["order"], torch.arange(t).expand(b, t))
    table = torch.zeros(b, t, batch["char_glyph"].shape[1] + 1, dtype=torch.bool)
    rows = batch["align"]
    table[rows[:, 0], inv[rows[:, 0], rows[:, 1] * length + rows[:, 3]], rows[:, 2] + 1] = True
    cm1 = (batch["char_map"].long().clamp(min=-1) + 1).flatten(1)
    gt8 = table.gather(2, cm1[:, None, :].expand(b, t, -1)).view(b, t, h4 // 2, 2, w4 // 2, 2).amax((3, 5)).flatten(2)
    dense = torch.zeros(b, k * length, gt8.shape[2], dtype=torch.bool)
    dense.scatter_(1, pack["order"][..., None].expand(-1, -1, gt8.shape[2]), gt8)
    qink = (batch["qmask"] & ~batch["glyph_blank"][batch["qidx"]]).reshape(b * k, length)
    stack = chain_stack(dense.view(b * k, length, h4 // 2, w4 // 2).float(), qink, batch["qmask"].sum(-1).reshape(-1), 3)
    has_chain = (stack[:, :, 0] > 0).any(1)  # (K, h8, w8), either scale
    kernels = F.max_pool2d((batch["match"][0] == 1).float()[None], 2, 2)[0] > 0
    _, _, queries = scenes[0]
    for qi, qt in enumerate(queries):
        chained = bool((has_chain[qi] & kernels[qi]).any())
        wrapped = any(any(c is None for c, ch in zip(sp.char_quads, qt.text) if not ch.isspace()) for sp in qt.spans)
        if qt.spans and not wrapped:
            assert chained, f"positive query {qt.text!r} has no ground-truth chain"
        if not qt.spans and qt.neg_kind == "substitute":
            # a query with a character that is nowhere on the line can never chain (a query that merely
            # lacks one of the line's characters still does: rejecting that is left to the learned head)
            assert not has_chain[qi].any(), f"negative query {qt.text!r} has a ground-truth chain"
