"""Distillation of a slimmed single-stage student from a trained teacher (same queries, same frames).

The teacher's dense outputs carry far more signal per frame than the labels: its per-cell glyph embedding
P is a 128-d regression target at every stride-4 cell (text or not), its alignment says how sure each cell
is about each query character, and its match / geometry maps are the decision the student has to
reproduce. The student keeps the teacher's query side (``qts.model.qts.inherit_weights``), so both
networks compare P against the same keys and the targets below are directly meaningful from step 0.

Terms (each averaged so that its weight means the same whatever the crop size or the number of queries):

* ``p``      1 - cos(P_student, P_teacher): mean over the background cells + ``p_text_weight`` x mean over
             the cells that carry a character (normalised separately: text is a few per cent of a frame
             and is where the embedding matters);
* ``feat``   relative squared error of the two query-independent stride-8 inputs of the aggregator
             (``slim8``, ``ctx8``); only when the widths agree (inherited aggregator);
* ``align``  KL(teacher || student) of the per-cell distribution over (query characters + null), on a
             sample of cells that favours text, averaged per (cell, query) the teacher attends to;
* ``match``  KL between the match probabilities (Bernoulli, per cell and query);
* ``geo``    smooth-L1 between the geometry maps where the teacher reports the string.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from qts.model.head import fold_index


@dataclass
class DistillConfig:
    w_p: float = 10.0
    p_text_weight: float = 2.0  # weight of the text-cell mean relative to the background mean
    w_feat: float = 1.0
    w_align: float = 1.0
    align_cells: int = 4096  # sampled cells per image
    w_match: float = 5.0
    w_geo: float = 1.0
    geo_thr: float = 0.3  # the teacher's geometry is a target where its match probability is above this
    geo_beta: float = 0.1


def _rel_mse(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    s, t = s.float(), t.float()
    return (s - t).pow(2).mean() / t.pow(2).mean().clamp(min=1e-4)


TEACHER_KEYS = ("p", "slim8", "ctx8", "match", "geo", "align")  # what ``distill_loss`` reads of the teacher's output


def distill_loss(
    out: dict, teacher: dict, batch: dict[str, torch.Tensor], cfg: DistillConfig
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``out`` / ``teacher``: outputs of ``QTSModel.forward`` for the same batch (teacher without gradient).

    Evaluated in float32 whatever the caller's autocast state (exp of logits up to 32 overflows half precision).
    """
    with torch.autocast(out["p"].device.type, enabled=False):
        return _distill_loss(out, teacher, batch, cfg)


def _distill_loss(
    out: dict, teacher: dict, batch: dict[str, torch.Tensor], cfg: DistillConfig
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logs: dict[str, torch.Tensor] = {}
    ps, pt = out["p"].float(), teacher["p"].float()
    h, w = ps.shape[-2:]
    text = batch["char_map"].long() >= 0  # (B, h, w)
    total = ps.sum() * 0.0

    # ---- per-cell glyph embedding
    cos = (ps * pt).sum(1)
    tf = text.float()
    l_bg = ((1.0 - cos) * (1.0 - tf)).sum() / (1.0 - tf).sum().clamp(min=1.0)
    l_text = ((1.0 - cos) * tf).sum() / tf.sum().clamp(min=1.0)
    l_p = l_bg + cfg.p_text_weight * l_text
    total = total + cfg.w_p * l_p
    logs["d_p"] = l_p
    logs["d_p_cos_text"] = 1.0 - l_text

    # ---- query-independent inputs of the aggregator
    if cfg.w_feat > 0 and out["slim8"].shape == teacher["slim8"].shape and out["ctx8"].shape == teacher["ctx8"].shape:
        l_f = 0.5 * (_rel_mse(out["slim8"], teacher["slim8"]) + _rel_mse(out["ctx8"], teacher["ctx8"]))
        total = total + cfg.w_feat * l_f
        logs["d_feat"] = l_f

    # ---- alignment distributions on sampled cells (folded pixel axis, packed token axis: same packing)
    a_s, a_t = out["align"], teacher["align"]
    if cfg.w_align > 0 and a_s["logits"].shape == a_t["logits"].shape:
        n = h * w
        s_cells = min(cfg.align_cells, n)
        fold = fold_index(h, w, ps.device)
        prob = (1.0 + 7.0 * text.flatten(1).float()) * batch["qvalid"].any(1, keepdim=True).float().clamp(min=1e-6)
        idx = fold[torch.multinomial(prob, s_cells, replacement=False)]  # (B, S) positions on the folded axis
        member = a_s["member"]  # (B, K, T)

        def dist(a: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            lg = torch.gather(a["logits"], 2, idx[:, None, :].expand(-1, a["logits"].shape[1], -1)).float()  # (B, T, S)
            nl = torch.gather(a["null"].float(), 1, idx)  # (B, S)
            z = torch.log(torch.bmm(member, torch.exp(lg)) + torch.exp(nl)[:, None, :])  # (B, K, S) log partition
            return lg, nl, z

        lg_s, nl_s, z_s = dist(a_s)
        with torch.no_grad():
            lg_t, nl_t, z_t = dist(a_t)
            z_tok = torch.bmm(member.transpose(1, 2), z_t)  # (B, T, S): log partition of the token's query
            p_tok = torch.exp(lg_t - z_tok) * a_t["tmask"][..., None]  # teacher probability of every character
            p_null = torch.exp(nl_t[:, None, :] - z_t)  # (B, K, S)
        # KL = sum_i p_i (lt_i - ls_i) + p_null (nt - ns) - (Zt - Zs)
        kl = torch.bmm(member, p_tok * (lg_t - lg_s)) + p_null * (nl_t - nl_s)[:, None, :] - (z_t - z_s)
        qv = batch["qvalid"].float()[:, :, None]
        # most (cell, query) pairs are "null" for both networks: average over the pairs the teacher attends to
        attended = ((1.0 - p_null) * qv).sum()
        l_a = (kl * qv).sum() / torch.maximum(attended, qv.sum() * s_cells * 0.01).clamp(min=1.0)
        total = total + cfg.w_align * l_a
        logs["d_align"] = l_a

    # ---- match and geometry maps
    ms, mt = out["match"].float(), teacher["match"].float()
    qv4 = batch["qvalid"].float()[:, :, None, None]
    with torch.no_grad():
        pt_m = torch.sigmoid(mt)
        ent = F.binary_cross_entropy_with_logits(mt, pt_m, reduction="none")
    bce = F.binary_cross_entropy_with_logits(ms, pt_m, reduction="none") - ent  # per-cell KL, 0 when equal
    mass = torch.maximum(pt_m, torch.sigmoid(ms.detach()))
    norm = torch.maximum((mass * qv4).sum(), batch["qvalid"].sum().float() * 4.0).clamp(min=1.0)
    l_m = (bce * qv4).sum() / norm
    total = total + cfg.w_match * l_m
    logs["d_match"] = l_m
    sel = ((pt_m > cfg.geo_thr) & (qv4 > 0))[:, :, None].expand_as(out["geo"])
    if cfg.w_geo > 0 and bool(sel.any()):
        l_g = F.smooth_l1_loss(out["geo"].float()[sel], teacher["geo"].float()[sel], beta=cfg.geo_beta)
        total = total + cfg.w_geo * l_g
        logs["d_geo"] = l_g
    logs["distill"] = total
    return total, {k: v.detach() for k, v in logs.items()}
