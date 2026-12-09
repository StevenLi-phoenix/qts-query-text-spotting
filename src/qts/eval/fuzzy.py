"""Hit rate of the fuzzy variants the scorer leaves out (``ScoreConfig.fuzzy_min_len``).

A query that is a one-edit variant of an on-screen string (``qts.types.is_fuzzy_variant``) is the wanted-to-be-reported
case: it is neither a positive nor a false positive in the scorer. Here the same queries are counted on their own:
"hit" = the detector outputs any detection with ``score >= tau`` for the variant. Higher means closer to the user's
intent (docs/DESIGN.md section 1, "fuzzy matching"); it is not a false-positive rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qts.eval.predictions import read_predictions
from qts.io import read_index
from qts.types import is_fuzzy_variant


def variant_hit_stats(
    eval_root: Path, pred_path: Path, tau: float, fuzzy_min_len: int, limit: int | None = None
) -> dict[str, Any]:
    """``{n, hit, rate, n_missing_lines, by_kind: {kind: {n, hit, rate}}}`` over the variants of the set (first ``limit`` items)."""
    by: dict[str, list[int]] = {}
    n = hit = missing = 0
    if fuzzy_min_len > 0:
        preds = read_predictions(pred_path)
        items: Sequence[Any] = list(read_index(eval_root))
        for it in items[:limit] if limit else items:
            for q in it.queries:
                if q.spans or not is_fuzzy_variant(q.text, q.neg_kind, fuzzy_min_len):
                    continue
                line = preds.get((it.image, q.text))
                h = 0
                if line is None:
                    missing += 1
                else:
                    h = int(any(float(d.score) >= tau for d in line.dets))
                n += 1
                hit += h
                k = by.setdefault(str(q.neg_kind), [0, 0])
                k[0] += 1
                k[1] += h
    return {
        "n": n,
        "hit": hit,
        "rate": hit / n if n else None,
        "n_missing_lines": missing,
        "tau": tau,
        "fuzzy_min_len": fuzzy_min_len,
        "by_kind": {k: {"n": v[0], "hit": v[1], "rate": v[1] / v[0]} for k, v in sorted(by.items())},
    }
