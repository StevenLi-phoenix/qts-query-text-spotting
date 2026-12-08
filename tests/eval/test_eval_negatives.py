from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qts_eval_helpers import item, neg, pos, rect

from qts.eval.cli import main
from qts.eval.negatives import ALL_KINDS, NEAR_KINDS, builtin_backend, expand_items, resolve_backend
from qts.io import read_index, write_index

pytestmark = pytest.mark.unit
Q = "大汉奸陈睿开拍 现招募大汉三名"


def _one(kind: str, text: str = Q, seed: int = 0, forbid=(), pool=()) -> str | None:
    r = builtin_backend(text, np.random.default_rng(seed), 1, [kind], forbid, pool)
    return r[0][0] if r else None


@pytest.mark.parametrize("seed", range(5))
def test_builtin_kinds_have_their_defining_property(seed: int) -> None:
    s = _one("substitute", seed=seed)
    assert s is not None and len(s) == len(Q) and sum(a != b for a, b in zip(s, Q)) == 1
    c = _one("confusable", seed=seed)
    assert c is not None and len(c) == len(Q) and sum(a != b for a, b in zip(c, Q)) == 1
    w = _one("swap", seed=seed)
    assert w is not None and sorted(w) == sorted(Q) and sum(a != b for a, b in zip(w, Q)) == 2
    i = _one("insert", seed=seed)
    assert i is not None and len(i) == len(Q) + 1 and any(i[:k] + i[k + 1 :] == Q for k in range(len(i)))
    d = _one("delete", seed=seed)
    assert (
        d is not None and len(d) == len(Q) - 1 and d not in Q
    )  # a plain prefix/suffix would still be present
    h = _one("shuffle", seed=seed)
    assert h is not None and sorted(h) == sorted(Q) and h != Q
    assert _one("random", seed=seed) not in (None, Q)
    assert _one("other_image", seed=seed, pool=["完全不同的另一句话"]) == "完全不同的另一句话"


def test_forbid_rejects_candidates_that_are_on_screen() -> None:
    # every one-character deletion of this string is on screen -> no 'delete' negative may be returned
    text = "abcd"
    on_screen = ["bcd", "acd", "abd", "abc", "abcd"]
    assert builtin_backend(text, np.random.default_rng(0), 1, ["delete"], on_screen) == []


def test_expand_items_adds_labelled_negatives_deterministically() -> None:
    its = [
        item("a.png", [pos(Q, [rect(10, 10, 100, 20)]), pos("陈睿", [rect(300, 10, 40, 20)])]),
        item("b.png", [neg(Q, "other_image")]),  # no positive -> nothing added
        item("c.png", [pos("Zed", [rect(1, 1, 30, 10)])]),
    ]
    new1 = expand_items(its, backend="builtin", seed=3)
    new2 = expand_items(its, backend="builtin", seed=3)
    assert [[q.text for q in i.queries] for i in new1] == [[q.text for q in i.queries] for i in new2]
    a = new1[0]
    added = a.queries[2:]
    assert a.queries[0].text == Q and a.queries[0].spans  # untouched
    assert {q.neg_kind for q in added} <= set(ALL_KINDS) and all(not q.spans for q in added)
    assert {"substitute", "swap", "insert", "random"} <= {q.neg_kind for q in added}
    screen = [Q, "陈睿"]
    assert all(not any(q.text in s for s in screen) for q in added)  # nothing that is on screen
    assert len({q.text for q in a.queries}) == len(a.queries)  # no duplicates
    assert new1[1].meta["neg_added"] == 0 and len(new1[1].queries) == 1
    assert a.meta["neg_backend"] == "builtin" and new1[2].meta["neg_added"] >= 4
    # other_image draws from the strings that are positives somewhere else in the set
    other = [q.text for q in new1[2].queries if q.neg_kind == "other_image"]
    assert other and all(o in (Q, "陈睿") or o in Q or o in "陈睿" for o in other)


def test_backend_switch_synth_or_builtin() -> None:
    name, fn = resolve_backend("auto")
    assert name in ("synth", "builtin")
    its = [item("a.png", [pos(Q, [rect(10, 10, 100, 20)])])]
    for backend in ("builtin", name):
        out = expand_items(its, backend=backend, kinds=NEAR_KINDS, seed=1)
        added = out[0].queries[1:]
        assert len(added) >= 4, backend
        assert all(q.text != Q and not q.spans for q in added)
    with pytest.raises(ValueError):
        resolve_backend("nope")


def test_cli_add_negatives_writes_new_index_and_links_frames(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "frames").mkdir(parents=True)
    (src / "frames" / "a.png").write_bytes(b"x")
    write_index(src, [item("frames/a.png", [pos(Q, [rect(10, 10, 100, 20)])], meta={"window": "w"})])
    assert (
        main(["add-negatives", "--eval", str(src), "--out", str(tmp_path / "dst"), "--backend", "builtin"])
        == 0
    )
    new = list(read_index(tmp_path / "dst"))
    assert len(new) == 1 and len(new[0].queries) > 1 and new[0].meta["window"] == "w"
    assert (tmp_path / "dst" / "frames" / "a.png").read_bytes() == b"x"
    assert len(list(read_index(src))[0].queries) == 1  # source untouched
