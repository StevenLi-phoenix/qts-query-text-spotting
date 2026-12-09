"""Training losses. Everything is evaluated in float32 from the (possibly half-precision) network outputs.

Terms (each is normalised so that it is O(1) at initialisation and stays comparable afterwards):

* ``align``  per-pixel multi-positive cross-entropy over (query characters + null) on sampled pixels:
             all character cells first, then random background. Positives, "text but not in the query"
             and background are averaged separately, the two null groups over their hard pixels only.
* ``aux``    contrastive glyph classification of P against uncontextualised glyph embeddings.
* ``match``  focal BCE normalised by the number of positive cells (+ dice per query). Ignore cells and
             padding queries are masked before any reduction, so they receive exactly zero gradient.
* ``geo``    signed-log regression of the 12 geometry channels on cells inside matched spans, weighted so
             that the loss is (to first order) the error in units of the local text height.
* ``hardneg`` plain BCE on negative cells that sit on characters of the query (lines that share characters
             with it without matching). The focal term multiplies a false positive at p = 0.3 by p^2 and
             barely moves it; these are exactly the near-miss lines that must go to zero.
* ``chain``  BCE on the chain logit (``qts.model.chain``) against the same chain recursion run on the
             ground-truth alignment: the logit must be positive exactly where the labelled characters form
             a complete in-order chain. It trains the tails of the alignment (weakest character of a true
             line up, residual attention at a wrong glyph down) and never contradicts the alignment loss
             (a line that contains every query character in order, with an extra glyph in between, has a
             chain; rejecting it stays the job of the learned head).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from qts.model.chain import chain_stack
from qts.model.config import N_GEO, STRIDE
from qts.model.head import fold_index

GEO_UNIT = 4.0  # pixels; geometry channels are sign(v) * log1p(|v| / GEO_UNIT)


def slog(v: torch.Tensor) -> torch.Tensor:
    return torch.sign(v) * torch.log1p(v.abs() / GEO_UNIT)


def slog_inv(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * GEO_UNIT * torch.expm1(x.abs().clamp(max=7.5))


@dataclass
class LossConfig:
    w_align: float = 1.0
    w_aux: float = 0.5
    w_match: float = 5.0
    w_dice: float = 1.0
    w_geo: float = 1.0
    # 0 by default: at 3.0 a 5k-step fine-tune cut near-miss firing on long strings further (25-64 chars:
    # 45 % -> 39 %) but lowered the scores of real blurry positives below the default 0.3 threshold
    w_hardneg: float = 0.0
    # small on purpose: the gradient of a whole line lands on its one bottleneck cell; at 1.0 the alignment
    # accuracy fell within a few hundred steps
    w_chain: float = 0.1
    align_pixels: int = 4096  # sampled cells per image for the alignment loss
    aux_char_pixels: int = 640  # per image, taken from the sampled cells
    aux_bg_pixels: int = 128
    align_w_pos: float = 1.0
    align_w_textnull: float = 0.5
    align_w_bg: float = 0.5
    hard_thr: float = 0.2  # a null pixel is "hard" while its loss is above this
    hard_min_frac: float = 0.05  # the hard-pixel normaliser never drops below this share of the group
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    geo_beta: float = 0.1
    geo_band_weight: float = 0.5  # cells inside the span but outside its kernel
    geo_near: float = 3.0  # corners farther than this many text heights are down-weighted ~ 1 / distance


def _hard_mean(loss: torch.Tensor, mask: torch.Tensor, thr: float, min_frac: float) -> torch.Tensor:
    """Sum over the group divided by the number of hard members (at least ``min_frac`` of the group)."""
    n = mask.sum()
    if n == 0:
        return loss.sum() * 0.0
    hard = ((loss.detach() > thr) & mask).sum()
    return (loss * mask).sum() / torch.maximum(hard, n * min_frac).clamp(min=1.0)


def geometry_targets(span_quad: torch.Tensor, centres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """span_quad (M, 4, 2) and cell centres (M, 2) in pixels -> offsets (M, 6, 2) and local height (M,).

    Offsets: to the corners tl, tr, br, bl, then to the foot of the perpendicular on the top edge line
    (tl-tr) and on the bottom edge line (bl-br).
    """
    corners = span_quad - centres[:, None, :]

    def foot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = b - a
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        return a + ((centres - a) * d).sum(-1, keepdim=True) * d - centres

    top = foot(span_quad[:, 0], span_quad[:, 1])
    bot = foot(span_quad[:, 3], span_quad[:, 2])
    height = (top - bot).norm(dim=-1).clamp(min=GEO_UNIT)
    return torch.cat([corners, top[:, None], bot[:, None]], 1), height


class QTSLoss(nn.Module):
    def __init__(self, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()

    # ------------------------------------------------------------------ alignment + aux
    def _align_aux(
        self, out: dict, batch: dict[str, torch.Tensor], model: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        al = out["align"]
        logits, null, member, order = al["logits"], al["null"], al["member"], al["order"]
        b, t, n = logits.shape
        k, length = batch["qmask"].shape[1:]
        char_map = batch["char_map"].long().flatten(1)  # (B, N) on the plain (y * w + x) axis
        h, w = batch["char_map"].shape[1:]
        qvalid = batch["qvalid"]
        ns = min(cfg.align_pixels, n)
        # sample cells: character cells first (random order), then background, ignore last
        prio = torch.rand(char_map.shape, device=char_map.device)
        prio = prio + (char_map >= 0).float() * 2.0 - (char_map == -2).float() * 10.0
        idx = prio.topk(ns, dim=1).indices  # (B, ns)
        cm = char_map.gather(1, idx)
        fidx = fold_index(h, w, logits.device)[idx]
        lg = logits.gather(2, fidx[:, None, :].expand(b, t, ns)).float()
        nl = null.gather(1, fidx).float()
        # dense multi-hot target on the packed token axis
        inv_order = torch.full((b, k * length), -1, dtype=torch.long, device=logits.device)
        inv_order.scatter_(1, order, torch.arange(t, device=logits.device).expand(b, t))
        nc = batch["char_glyph"].shape[1]
        table = torch.zeros(b, t, nc + 1, dtype=torch.bool, device=logits.device)
        rows = batch["align"]
        if rows.numel():
            tt = inv_order[rows[:, 0], rows[:, 1] * length + rows[:, 3]]
            ok = tt >= 0
            table[rows[ok, 0], tt[ok], rows[ok, 2] + 1] = True
        tgt = table.gather(2, (cm.clamp(min=-1) + 1)[:, None, :].expand(b, t, ns)).float()
        out["_align_table"] = table  # (B, T, Nc + 1) multi-hot targets on the packed token axis
        with torch.autocast(logits.device.type, enabled=False):
            e = torch.exp(lg)
            log_den = torch.log(torch.bmm(member, e) + torch.exp(nl)[:, None, :])  # (B, K, ns)
            pos = torch.bmm(member, e * tgt)
            has_pos = torch.bmm(member, tgt) > 0.5
            loss_px = torch.where(has_pos, log_den - torch.log(pos.clamp(min=1e-30)), log_den - nl[:, None, :])
            valid = qvalid[:, :, None] & (cm >= -1)[:, None, :]
            is_char = (cm >= 0)[:, None, :]
            g_pos = has_pos & valid
            g_tn = is_char & ~has_pos & valid
            g_bg = (cm == -1)[:, None, :] & valid
            l_pos = (loss_px * g_pos).sum() / g_pos.sum().clamp(min=1)
            l_tn = _hard_mean(loss_px, g_tn, cfg.hard_thr, cfg.hard_min_frac)
            l_bg = _hard_mean(loss_px, g_bg, cfg.hard_thr, cfg.hard_min_frac)
            l_align = cfg.align_w_pos * l_pos + cfg.align_w_textnull * l_tn + cfg.align_w_bg * l_bg
            with torch.no_grad():
                p_ok = torch.exp(-loss_px) > 0.5
                logs = {
                    "align_pos": l_pos,
                    "align_textnull": l_tn,
                    "align_bg": l_bg,
                    "align_acc_pos": (p_ok & g_pos).sum() / g_pos.sum().clamp(min=1),
                    "align_acc_textnull": (p_ok & g_tn).sum() / g_tn.sum().clamp(min=1),
                    "align_acc_bg": (p_ok & g_bg).sum() / g_bg.sum().clamp(min=1),
                    "align_n_pos": g_pos.sum().float(),
                }

            # ---- aux: P against uncontextualised glyph embeddings (+ null class) ------------------
            na, nb = min(cfg.aux_char_pixels, ns), min(cfg.aux_bg_pixels, ns)
            sel = torch.cat([idx[:, :na], idx[:, ns - nb :]], 1)  # (B, na + nb)
            cm_a = torch.cat([cm[:, :na], cm[:, ns - nb :]], 1)
            p = out["p"].flatten(2).gather(2, sel[:, None, :].expand(b, out["p"].shape[1], sel.shape[1]))
            p = p.transpose(1, 2).reshape(-1, out["p"].shape[1]).float()
            glyph_of = batch["char_glyph"].gather(1, cm_a.clamp(min=0))
            u = out["glyph_emb"].shape[0]
            label = torch.where(cm_a >= 0, glyph_of, torch.full_like(glyph_of, u)).reshape(-1)
            ok = ((cm_a == -1) | ((cm_a >= 0) & (glyph_of >= 0))).reshape(-1)
            s = model.aligner.scale().float()
            keys = F.normalize(model.aux_key(out["glyph_emb"].float()), dim=-1, eps=1e-6)
            nullk = F.normalize(model.aux_null.float(), dim=0, eps=1e-6)
            la = torch.cat([p @ keys.t(), (p @ nullk)[:, None]], 1) * s
            la = la + torch.cat([la.new_zeros(u), model.aux_null_bias.float()[None]])[None, :]
            la = la.masked_fill(torch.cat([batch["glyph_blank"], batch["glyph_blank"].new_zeros(1)])[None, :], -1e4)
            ce = F.cross_entropy(la, label.clamp(min=0), reduction="none")
            l_aux = (ce * ok).sum() / ok.sum().clamp(min=1)
            with torch.no_grad():
                hit = (la.argmax(1) == label) & ok
                is_c = ok & (label < u)
                logs["aux_acc_char"] = (hit & is_c).sum() / is_c.sum().clamp(min=1)
                logs["aux_acc_bg"] = (hit & ~is_c).sum() / (ok & ~is_c).sum().clamp(min=1)
                logs["align_scale"] = s
        return l_align, l_aux, logs

    # ------------------------------------------------------------------ match + geometry
    def _match_geo(
        self, out: dict, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        logit = out["match"].float()  # (B, K, h, w)
        b, k = logit.shape[:2]
        tgt = batch["match"]
        span_map = batch["span_map"].long()
        qvalid = batch["qvalid"][:, :, None, None]
        valid = (tgt != 255) & qvalid
        pos = (tgt == 1) & qvalid
        neg = valid & ~pos
        s_max = batch["span_quad"].shape[2]
        # per-instance balancing: a cell of an n-cell kernel weighs sqrt(32 / n), clipped to [0.5, 3]
        in_span = (span_map >= 0) & qvalid
        base = (torch.arange(b * k, device=logit.device).view(b, k, 1, 1)) * s_max
        sid = (base + span_map.clamp(min=0))[in_span]  # (M,) flat span id of every in-span cell
        kern = pos[in_span]
        n_kern = torch.bincount(sid[kern], minlength=b * k * s_max).float()
        n_body = torch.bincount(sid, minlength=b * k * s_max).float()
        w_pos = torch.ones_like(logit)
        w_pos[in_span] = (32.0 / n_kern[sid].clamp(min=1)).sqrt().clamp(0.5, 3.0)

        ce = F.binary_cross_entropy_with_logits(logit, pos.float(), reduction="none")
        prob = torch.sigmoid(logit)
        focal_pos = cfg.focal_alpha * (1 - prob).pow(cfg.focal_gamma) * ce * w_pos * pos
        focal_neg = (1 - cfg.focal_alpha) * prob.pow(cfg.focal_gamma) * ce * neg
        norm = torch.maximum((w_pos * pos).sum(), batch["qvalid"].sum().float() * 4.0).clamp(min=1.0)
        l_focal = (focal_pos.sum() + focal_neg.sum()) / norm
        pv = prob * valid
        inter = (pv * pos).sum((2, 3))
        dice = 1.0 - (2.0 * inter + 1.0) / (pv.sum((2, 3)) + pos.sum((2, 3)) + 1.0)
        l_dice = (dice * batch["qvalid"]).sum() / batch["qvalid"].sum().clamp(min=1)

        # ---- hard negatives: negative cells on (or next to) characters that align to the query ---------
        rows = batch["align"]
        nc = batch["char_glyph"].shape[1]
        on_query = torch.zeros(b, k, nc + 1, dtype=torch.bool, device=logit.device)
        if rows.numel():
            on_query[rows[:, 0], rows[:, 1], rows[:, 2] + 1] = True
        cm1 = (batch["char_map"].long().clamp(min=-1) + 1).flatten(1)  # 0 = background / ignore
        qchar = on_query.gather(2, cm1[:, None, :].expand(b, k, cm1.shape[1])).view(b, k, *logit.shape[2:])
        qchar = F.max_pool2d(qchar.float(), 3, 1, 1) > 0
        hardneg = qchar & neg
        l_hard = (ce * hardneg).sum() / norm

        # ---- chain logit (stride 8) ---------------------------------------------------------------
        l_chain = logit.sum() * 0.0
        chain_logs: dict[str, torch.Tensor] = {}
        if "chain_u" in out:
            u = out["chain_u"].float()
            h4, w4 = logit.shape[2:]
            h8, w8 = h4 // 2, w4 // 2
            with torch.no_grad():
                # the chain recursion on the labelled alignment gives the target of the chain logit
                al = out["align"]
                table = out["_align_table"]
                t = table.shape[1]
                gt4 = table.gather(2, cm1[:, None, :].expand(b, t, cm1.shape[1]))  # (B, T, N) plain cell axis
                gt8 = gt4.view(b, t, h8, 2, w8, 2).amax((3, 5)).flatten(2)
                length = batch["qmask"].shape[2]
                dense = torch.zeros(b, k * length, h8 * w8, dtype=torch.bool, device=logit.device)
                dense.scatter_(1, al["order"][..., None].expand(-1, -1, h8 * w8), gt8 & al["tmask"][..., None])
                qink = (batch["qmask"] & ~batch["glyph_blank"][batch["qidx"]]).reshape(b * k, length)
                m_gt = chain_stack(
                    dense.view(b * k, length, h8, w8).to(u.dtype), qink, batch["qmask"].sum(-1).reshape(b * k), out["chain_radius"]
                )[:, :, 0]  # (BK, scales, h8, w8)
                qv4 = batch["qvalid"][:, :, None, None, None]
                pos8 = (m_gt > 0).view(b, k, -1, h8, w8) & qv4
                unknown = (tgt == 255) & (span_map < 0)  # unlabelled regions and ambiguous occurrences
                ign8 = (F.max_pool2d(unknown.float(), 2, 2) > 0)[:, :, None] & ~pos8
                neg8 = qv4 & ~pos8 & ~ign8
            bce = F.binary_cross_entropy_with_logits(u, pos8.float(), reduction="none")
            n_pos8 = pos8.sum()
            c_pos = (bce * pos8).sum() / n_pos8.clamp(min=1)
            hard8 = ((bce.detach() > cfg.hard_thr) & neg8).sum()
            c_neg = (bce * neg8).sum() / torch.maximum(hard8, n_pos8 // 2).clamp(min=64).float()
            l_chain = c_pos + c_neg  # both scales pooled: each has its own target
            with torch.no_grad():
                qv = batch["qvalid"]
                has8 = pos8[:, :, 0].flatten(2).any(-1)
                fired = ((u > 0) & neg8)[:, :, 0].flatten(2).any(-1)
                on_match = F.max_pool2d(pos.float(), 2, 2) > 0  # kernels of the matched spans at stride 8
                either = (u > 0).any(2)
                th = out["chain_theta"].reshape(-1) if "chain_theta" in out else u.new_zeros(1)
                chain_logs = {
                    "chain_acc_match": (either & on_match).sum() / on_match.sum().clamp(min=1),
                    "chain_tgt_match": (pos8.any(2) & on_match).sum() / on_match.sum().clamp(min=1),
                    "chain_pos": c_pos,
                    "chain_neg": c_neg,
                    "chain_acc_pos": ((u > 0) & pos8).sum() / n_pos8.clamp(min=1),
                    "chain_neg_fired": (fired & qv & ~has8).sum() / (qv & ~has8).sum().clamp(min=1),
                    "chain_theta": th[0],
                    "chain_theta_coarse": th[-1],
                }

        # ---- geometry on every cell inside a matched span -----------------------------------------
        logs: dict[str, torch.Tensor] = {}
        if sid.numel() > 0:
            bi, ki, yi, xi = in_span.nonzero(as_tuple=True)
            pred = out["geo"].float()[bi, ki, :, yi, xi]  # (M, 12)
            quad = batch["span_quad"].view(b * k * s_max, 4, 2)[sid]
            centres = torch.stack([xi.float() + 0.5, yi.float() + 0.5], -1) * STRIDE
            off, height = geometry_targets(quad, centres)  # (M, 6, 2), (M,)
            target = slog(off)
            dist = off.norm(dim=-1)  # (M, 6)
            w_far = (cfg.geo_near * height[:, None] / dist.clamp(min=1e-3)).clamp(max=1.0)
            w_far = torch.cat([w_far[:, :4], torch.ones_like(w_far[:, 4:])], 1)  # edge feet: always near
            # d(pixels) / d(signed log) = GEO_UNIT + |v|: converts a log-space error to text heights
            gain = ((GEO_UNIT + off.abs()) / height[:, None, None]).clamp(0.25, 8.0)
            w_cell = torch.where(kern, 1.0, cfg.geo_band_weight) * (32.0 / n_body[sid].clamp(min=1)).sqrt().clamp(0.5, 3.0)
            err = F.smooth_l1_loss(pred.view(-1, 6, 2), target, beta=cfg.geo_beta, reduction="none")
            l_geo = (err * gain * w_far[:, :, None] * w_cell[:, None, None]).sum() / (w_cell.sum() * 6.0)
            with torch.no_grad():
                d = (slog_inv(pred.view(-1, 6, 2)) - off).norm(dim=-1) / height[:, None]  # (M, 6) in text heights
                near = (dist[:, :4] < cfg.geo_near * height[:, None]) & kern[:, None]
                logs["geo_corner_err_h"] = (d[:, :4] * near).sum() / near.sum().clamp(min=1)
                logs["geo_edge_err_h"] = (d[:, 4:] * kern[:, None]).sum() / (kern.sum() * 2).clamp(min=1)
        else:
            l_geo = out["geo"].sum() * 0.0
        with torch.no_grad():
            qv = batch["qvalid"]
            has = pos.flatten(2).any(-1)
            peak = (prob * valid).flatten(2).amax(-1)
            logs.update(chain_logs)
            near = (batch["qneg"] >= 1) & (batch["qneg"] <= 5) & qv
            qlen = batch["qmask"].sum(-1)
            logs.update(
                hardneg_prob=(prob * hardneg).sum() / hardneg.sum().clamp(min=1),
                hardneg_cells=hardneg.sum().float(),
                frac_nearmiss=near.sum() / qv.sum().clamp(min=1),
                frac_nearmiss_long=(near & (qlen >= 12)).sum() / qv.sum().clamp(min=1),
                nearmiss_long_peak=(peak * (near & (qlen >= 12))).sum() / (near & (qlen >= 12)).sum().clamp(min=1),
                match_pos_prob=(prob * pos).sum() / pos.sum().clamp(min=1),
                match_neg_peak=(peak * (qv & ~has)).sum() / (qv & ~has).sum().clamp(min=1),
                match_pos_peak=(peak * (qv & has)).sum() / (qv & has).sum().clamp(min=1),
                match_n_pos=pos.sum().float(),
                frac_pos_queries=(qv & has).sum() / qv.sum().clamp(min=1),
            )
        return l_focal, l_dice, l_geo, l_hard, l_chain, logs

    def forward(self, out: dict, batch: dict[str, torch.Tensor], model: nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        l_align, l_aux, logs = self._align_aux(out, batch, model)
        l_focal, l_dice, l_geo, l_hard, l_chain, logs2 = self._match_geo(out, batch)
        total = (
            cfg.w_align * l_align + cfg.w_aux * l_aux + cfg.w_match * l_focal + cfg.w_dice * l_dice + cfg.w_geo * l_geo
            + cfg.w_hardneg * l_hard + cfg.w_chain * l_chain
        )  # fmt: skip
        logs.update(logs2)
        logs.update(loss=total, align=l_align, aux=l_aux, match_focal=l_focal, match_dice=l_dice, geo=l_geo,
                    hardneg=l_hard, chain=l_chain)  # fmt: skip
        return total, {name: v.detach() for name, v in logs.items()}


assert N_GEO == 12
