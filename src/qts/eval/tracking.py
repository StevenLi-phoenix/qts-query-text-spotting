"""Sequence metrics: IDF1 / ID switches and frame-to-frame corner jitter.

Sequences are the frames of one ``clip`` (ordered by ``EvalItem.frame``). Everything is computed per
``(clip, query)`` so that two queries never share identities. Only GT spans with ``track_id >= 0``
take part. Predictions count when ``score >= tau`` and they are not ignored.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from qts.eval.cases import IGN, TP, Case

log = logging.getLogger(__name__)
EPS = 1e-9


def _sequences(cases: Sequence[Case]) -> dict[tuple[str, str], list[Case]]:
    """Cases of clips that contain at least one tracked GT span, grouped by (clip, query), frame-ordered."""
    tracked: set[tuple[str, str]] = set()
    for c in cases:
        if c.clip and (c.gt_track >= 0).any():
            tracked.add((c.clip, c.query))
    groups: dict[tuple[str, str], list[Case]] = defaultdict(list)
    for c in cases:
        if (c.clip, c.query) in tracked:
            groups[(c.clip, c.query)].append(c)
    for v in groups.values():
        v.sort(key=lambda c: (c.frame, c.item_idx))
    return groups


def idf1(cases: Sequence[Case], tau: float, iou_thr: float) -> dict[str, float | int | None]:
    """IDF1 / IDP / IDR / ID switches pooled over all tracked (clip, query) sequences."""
    idtp = idfp = idfn = idsw = 0
    n_gt_tracks = n_pred_tracks = 0
    groups = _sequences(cases)
    if not groups:
        return {
            "idf1": None,
            "idp": None,
            "idr": None,
            "idtp": 0,
            "idfp": 0,
            "idfn": 0,
            "idsw": 0,
            "n_sequences": 0,
            "n_gt_tracks": 0,
            "n_pred_tracks": 0,
        }
    for _key, seq in groups.items():
        pair: dict[tuple[int, tuple], int] = defaultdict(int)
        n_gt_dets = n_pred_dets = 0
        gt_ids: set[int] = set()
        pred_ids: set[tuple] = set()
        last_pid: dict[int, tuple] = {}
        for ci, c in enumerate(seq):
            st = c.status[iou_thr]
            mg = c.match_gt[iou_thr]
            kept = []
            for p in range(c.n_pred):
                if c.scores[p] < tau or st[p] == IGN:
                    continue
                if st[p] == TP and c.gt_track[mg[p]] < 0:  # matched an untracked GT: out of scope here
                    continue
                kept.append(p)
            gts = [g for g in range(len(c.gt_polys)) if c.gt_track[g] >= 0]
            n_gt_dets += len(gts)
            n_pred_dets += len(kept)
            pid = {p: (("t", int(c.pred_track[p])) if c.pred_track[p] >= 0 else ("s", ci, p)) for p in kept}
            pred_ids.update(pid.values())
            # a (gt track, pred id) pair co-occurs at most once per frame: duplicate detections
            # sharing a track id must not count twice, or IDTP exceeds the GT count (IDF1 > 1)
            frame_pairs: set[tuple[int, tuple]] = set()
            for g in gts:
                gt_ids.add(int(c.gt_track[g]))
                best_p, best_iou = -1, iou_thr - EPS
                for p in kept:
                    v = c.iou_g[p, g]
                    if v >= iou_thr - EPS:
                        frame_pairs.add((int(c.gt_track[g]), pid[p]))
                        if v > best_iou:
                            best_p, best_iou = p, v
                if best_p >= 0 and pid[best_p][0] == "t":
                    prev = last_pid.get(int(c.gt_track[g]))
                    if prev is not None and prev != pid[best_p]:
                        idsw += 1
                    last_pid[int(c.gt_track[g])] = pid[best_p]
            for key in frame_pairs:
                pair[key] += 1
        n_gt_tracks += len(gt_ids)
        n_pred_tracks += len({p for p in pred_ids})
        if pair:
            gi = sorted({g for g, _ in pair})
            pi = sorted({p for _, p in pair}, key=repr)
            gidx = {g: i for i, g in enumerate(gi)}
            pidx = {p: i for i, p in enumerate(pi)}
            mat = np.zeros((len(gi), len(pi)))
            for (g, p), n in pair.items():
                mat[gidx[g], pidx[p]] = n
            r, cidx = linear_sum_assignment(-mat)
            tp = int(mat[r, cidx].sum())
        else:
            tp = 0
        idtp += tp
        idfp += n_pred_dets - tp
        idfn += n_gt_dets - tp
    den = 2 * idtp + idfp + idfn
    return {
        "idf1": (2 * idtp / den) if den else None,
        "idp": (idtp / (idtp + idfp)) if (idtp + idfp) else None,
        "idr": (idtp / (idtp + idfn)) if (idtp + idfn) else None,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "idsw": idsw,
        "n_sequences": len(groups),
        "n_gt_tracks": n_gt_tracks,
        "n_pred_tracks": n_pred_tracks,
    }


def jitter(
    cases: Sequence[Case], tau: float, iou_thr: float, max_gap: int = 1
) -> dict[str, float | int | None]:
    """Frame-to-frame jitter of matched predictions on tracked GT spans.

    For every GT track and every pair of *consecutive* frames (``frame`` differs by at most ``max_gap``, default 1) in
    which the GT span is matched by a prediction with ``score >= tau``: residual of the corner
    displacement ``(pred[t+1] - pred[t]) - (gt[t+1] - gt[t])`` (mean of the four corner norms) divided by the
    mean GT text height of the two frames. Corners are compared in reading order.
    """
    by_track: dict[tuple[str, str, int], list[tuple[int, int, np.ndarray, np.ndarray, float]]] = defaultdict(
        list
    )
    for c in cases:
        if not c.clip or c.frame < 0 or not (c.gt_track >= 0).any():
            continue
        st = c.status[iou_thr]
        mg = c.match_gt[iou_thr]
        matched = {int(mg[p]): p for p in range(c.n_pred) if st[p] == TP and c.scores[p] >= tau}
        seen: set[int] = set()
        for g in range(len(c.gt_polys)):
            tid = int(c.gt_track[g])
            if tid < 0 or tid in seen or g not in matched:
                continue
            seen.add(tid)
            by_track[(c.clip, c.query, tid)].append(
                (c.frame, c.item_idx, c.pred_quads[matched[g]], c.gt_quads[g], float(c.gt_h[g]))
            )
    vals: list[float] = []
    for _k, seq in by_track.items():
        seq.sort(key=lambda x: (x[0], x[1]))
        for (f0, _i0, p0, g0, h0), (f1, _i1, p1, g1, h1) in zip(seq[:-1], seq[1:]):
            if f1 - f0 < 1 or f1 - f0 > max_gap:
                continue
            h = 0.5 * (h0 + h1)
            if not np.isfinite(h) or h < 1e-6:
                continue
            resid = (p1 - p0) - (g1 - g0)
            vals.append(float(np.linalg.norm(resid, axis=1).mean() / h))
    return summarize(vals, "jitter")


def summarize(vals: Sequence[float], name: str) -> dict[str, float | int | None]:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "p90": None, "n": 0}
    return {"mean": float(a.mean()), "p90": float(np.percentile(a, 90)), "n": int(a.size)}
