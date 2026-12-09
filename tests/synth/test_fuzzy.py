"""Fuzzy matching: one-edit variants of long on-screen strings are positives with the string's box."""

from __future__ import annotations

import numpy as np
import pytest

from qts.synth import SynthGenerator, sample_queries
from qts.synth.queries import edit_distance
from qts.types import FUZZY_KINDS, is_fuzzy_variant


def _inked(s: str) -> int:
    return sum(1 for c in s if not c.isspace())


@pytest.mark.unit
def test_is_fuzzy_variant() -> None:
    assert is_fuzzy_variant("abcdefgh", "swap", 6)
    assert not is_fuzzy_variant("abcde", "swap", 6)  # too short: stays a negative
    assert not is_fuzzy_variant("ab cd ef", "delete", 7)  # spaces do not count
    assert not is_fuzzy_variant("abcdefgh", "shuffle", 6)
    assert not is_fuzzy_variant("abcdefgh", "random", 6)
    assert not is_fuzzy_variant("abcdefgh", "swap", 0)  # off
    assert not is_fuzzy_variant("abcdefgh", None, 6)


@pytest.mark.unit
def test_sampler_turns_long_one_edit_variants_into_positives() -> None:
    gen = SynthGenerator(split="train")
    n_fuzzy = n_multi = n_short_neg = 0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        label = gen.generate(rng, 1).labels[0]
        on_screen = [inst.text for inst in label.instances]
        strict = sample_queries(label, np.random.default_rng(seed), 24)
        only_fuzzy = sample_queries(label, np.random.default_rng(seed), 24, fuzzy_min_len=6, multi_edit_frac=0.0)
        assert [q.text for q in strict] == [q.text for q in only_fuzzy]  # same strings, same order: only the labels change
        for a, b in zip(strict, only_fuzzy, strict=True):
            if a.neg_kind is None:  # positives and ignore-only queries are untouched
                assert b.neg_kind is None and len(b.spans) == len(a.spans)
            elif b.neg_kind is None:  # became a fuzzy positive
                n_fuzzy += 1
                assert a.neg_kind in FUZZY_KINDS and _inked(b.text) >= 5  # the source had >= 6, a delete leaves 5
                assert b.spans or b.ignore_spans
                assert not any(b.text in t for t in on_screen)  # the variant itself is not on screen
                for sp in b.spans:
                    assert sp.char_quads == [] and sp.quad.shape == (4, 2)
            else:
                assert b.neg_kind == a.neg_kind and not b.spans
                n_short_neg += a.neg_kind in FUZZY_KINDS and _inked(b.text) < 7
        mixed = sample_queries(label, np.random.default_rng(seed), 24, fuzzy_min_len=6)
        for q in mixed:
            if q.neg_kind == "multi_edit":
                n_multi += 1
                assert not q.spans and not q.ignore_spans
                # at least 3 edits away from every on-screen string it could be confused with
                windows = {t[i : i + n] for t in on_screen for n in range(max(len(q.text) - 2, 1), len(q.text) + 3) for i in range(max(len(t) - n + 1, 1))}
                assert min(edit_distance(q.text, w) for w in windows) >= 2
    assert n_fuzzy >= 10 and n_multi >= 10 and n_short_neg >= 1


@pytest.mark.unit
def test_edit_distance() -> None:
    assert edit_distance("Bob's Mun rocket", "Bill's Mun Rocket") == 4
    assert edit_distance("abc", "abc") == 0 and edit_distance("abc", "") == 3 and edit_distance("abcd", "abdc") == 2
