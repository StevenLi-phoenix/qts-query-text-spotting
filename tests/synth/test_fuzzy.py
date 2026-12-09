"""Fuzzy matching: one-edit variants of long on-screen strings are positives with the string's box."""

from __future__ import annotations

import numpy as np
import pytest

from qts.synth import SynthGenerator, sample_queries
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
    n_fuzzy = n_short_neg = n_long_neg = 0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        label = gen.generate(rng, 1).labels[0]
        on_screen = {inst.text for inst in label.instances}
        strict = sample_queries(label, np.random.default_rng(seed), 24)
        fuzzy = sample_queries(label, np.random.default_rng(seed), 24, fuzzy_min_len=6)
        assert [q.text for q in strict] == [q.text for q in fuzzy]  # same strings, same order: only the labels change
        for a, b in zip(strict, fuzzy, strict=True):
            if a.neg_kind is None:  # positives and ignore-only queries are untouched
                assert b.neg_kind is None and len(b.spans) == len(a.spans)
                continue
            if b.neg_kind is None:  # became a fuzzy positive
                n_fuzzy += 1
                assert a.neg_kind in FUZZY_KINDS and _inked(b.text) >= 5  # the source had >= 6, a delete leaves 5
                assert b.spans or b.ignore_spans
                assert not any(b.text in t for t in on_screen)  # the variant itself is not on screen
                for sp in b.spans:
                    assert sp.char_quads == [] and sp.quad.shape == (4, 2)
            else:
                assert b.neg_kind == a.neg_kind and not b.spans
                if a.neg_kind in FUZZY_KINDS:
                    n_short_neg += _inked(b.text) < 7
                    n_long_neg += _inked(b.text) >= 8  # long ones stay negative only when their source is not on screen
    assert n_fuzzy >= 10
    assert n_short_neg >= 1
