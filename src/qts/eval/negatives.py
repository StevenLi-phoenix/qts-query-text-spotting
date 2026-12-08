"""Negative-query expansion for eval sets that only carry positive annotations.

For every positive query of an item we add near-misses (``substitute`` / ``confusable`` / ``swap`` / ``insert`` /
``delete`` / ``shuffle``, one of each by default) plus "other string" negatives (``other_image``: a string that
belongs to another frame of the set or to a pool file; ``random``). The result is a new eval-set root whose
``index.jsonl`` has the extra ``QueryTarget(spans=[], neg_kind=...)`` entries and whose other entries (``frames/``)
are symlinks to the source root.

Backends (``--backend``): ``synth`` uses ``qts.synth.negatives.make_near_negatives`` (render-aware confusables,
shared with the training data), ``builtin`` is a self-contained implementation with the same signature, ``auto``
(default) prefers ``synth`` and falls back to ``builtin``. Both are ``f(text, rng, k, kinds, forbid) -> [(string,
kind)]``; add another by registering it in ``BACKENDS``.

A candidate is rejected when it is a substring of any string known to be on screen: every positive / ignored
query of the item and (``--screen-text``) every line the OCR baseline read on that image.
"""

from __future__ import annotations

import argparse
import json
import logging
import zlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from qts.io import EvalItem, read_index, write_index
from qts.types import QueryTarget

log = logging.getLogger(__name__)

NEAR_KINDS = ("substitute", "confusable", "swap", "insert", "delete", "shuffle")
ALL_KINDS = (*NEAR_KINDS, "other_image", "random")
NegFn = Callable[[str, np.random.Generator, int, Sequence[str], Iterable[str]], list[tuple[str, str]]]

_BUILTIN_GROUPS = [
    "0 O o D Q",
    "1 l I i ! |",
    "5 S s",
    "8 B 3",
    "2 Z z",
    "6 b G",
    "9 g q",
    "u v",
    "n h",
    "m n",
    "c e o",
    "E F",
    "P R",
    "C G",
    "U V",
    "M N",
    "w v",
    "x y",
    "己 已 巳",
    "未 末",
    "土 士",
    "人 入 八",
    "大 太 犬 天",
    "王 玉 主",
    "日 曰 目",
    "千 干 于",
    "刀 力 九",
    "戊 戌 戍",
    "贝 见",
    "鸟 乌",
    "折 拆",
    "候 侯",
    "历 厉",
    "免 兔",
    "设 没",
    "清 请 情 晴",
    "汉 汊 议",
    "奸 好 妍",
    "睿 睿",
    "招 昭 沼",
    "募 幕 慕 暮",
    "名 各 召",
    "三 二 王",
    "开 井 升",
    "拍 抬 柏 怕",
    "现 观 规",
    "陈 阵 阳 际",
]
_HAN_FALLBACK = "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头面公同三已老从动两长知民样现分将外但身些与高意进把法此实回二理美点月明其种声全工已话儿者向情部正名定女问力机给等几很业最间新什打便位因重被走电四第门相次东政海口使教西再平真听世气信北少关并内加化由却代军产入先山无"


def _han(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def _pool_for(ch: str) -> str:
    if _han(ch):
        return _HAN_FALLBACK
    if ch.isdigit():
        return "0123456789"
    if ch.isascii() and ch.isalpha():
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch.isupper() else "abcdefghijklmnopqrstuvwxyz"
    return "-_.:#()[]+/!?@&*"


def _ink(text: str) -> list[int]:
    return [i for i, c in enumerate(text) if not c.isspace()]


class _Confusable:
    def __init__(self) -> None:
        self.map: dict[str, set[str]] = {}
        for g in _BUILTIN_GROUPS:
            toks = g.split()
            for a in toks:
                self.map.setdefault(a, set()).update(b for b in toks if b != a)
        for p in sorted((Path(__file__).resolve().parents[3] / "data" / "corpus").glob("confusables_*.txt")):
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    toks = line.split()
                    if 2 <= len(toks) <= 12:
                        for a in toks:
                            self.map.setdefault(a, set()).update(b for b in toks if b != a)
            except OSError:  # corpus is optional
                continue

    def neighbors(self, ch: str) -> list[str]:
        return sorted(self.map.get(ch, ()))


_CONF: _Confusable | None = None


def _builtin_one(text: str, kind: str, rng: np.random.Generator, pool: Sequence[str]) -> str | None:
    global _CONF
    ink = _ink(text)
    if not ink:
        return None
    if kind == "substitute":
        i = ink[int(rng.integers(len(ink)))]
        cands = [c for c in _pool_for(text[i]) if c != text[i]]
        return text[:i] + cands[int(rng.integers(len(cands)))] + text[i + 1 :]
    if kind == "confusable":
        _CONF = _CONF or _Confusable()
        for j in rng.permutation(len(ink)):
            i = ink[int(j)]
            nb = _CONF.neighbors(text[i])
            if nb:
                return text[:i] + nb[int(rng.integers(len(nb)))] + text[i + 1 :]
        return None
    if kind == "swap":
        pairs = [(a, b) for a, b in zip(ink, ink[1:]) if text[a] != text[b]]
        if not pairs:
            return None
        a, b = pairs[int(rng.integers(len(pairs)))]
        lst = list(text)
        lst[a], lst[b] = lst[b], lst[a]
        return "".join(lst)
    if kind == "insert":
        i = int(rng.integers(0, len(text) + 1))
        ref = text[min(i, len(text) - 1)]
        pool = _pool_for(ref)
        return text[:i] + pool[int(rng.integers(len(pool)))] + text[i:]
    if kind == "delete":
        if len(ink) < 2:
            return None
        i = ink[int(rng.integers(len(ink)))]
        return text[:i] + text[i + 1 :]
    if kind == "shuffle":
        if len(set(text[i] for i in ink)) < 2:
            return None
        chars = [text[i] for i in ink]
        for _ in range(10):
            perm = [chars[int(j)] for j in rng.permutation(len(chars))]
            if perm != chars:
                out = list(text)
                for i, c in zip(ink, perm):
                    out[i] = c
                return "".join(out)
        return None
    if kind == "other_image":
        cands = [p for p in pool if p and p != text]
        if cands:
            s = cands[int(rng.integers(len(cands)))]
            if len(s) > len(text) + 4:
                st = int(rng.integers(0, len(s) - len(text) + 1))
                s = s[st : st + len(text)]
            return s.strip()
        return _builtin_one(text, "random", rng, pool)
    if kind == "random":
        n = max(1, len(ink) + int(rng.integers(-1, 2)))
        src = [text[i] for i in ink]
        out = []
        for _ in range(n):
            ch = src[int(rng.integers(len(src)))]
            pool_s = _pool_for(ch)
            out.append(pool_s[int(rng.integers(len(pool_s)))])
        return "".join(out)
    raise ValueError(f"unknown negative kind {kind}")


def builtin_backend(
    text: str,
    rng: np.random.Generator,
    k: int,
    kinds: Sequence[str],
    forbid: Iterable[str],
    pool: Sequence[str] = (),
) -> list[tuple[str, str]]:
    screen = [s for s in forbid if s]
    out: list[tuple[str, str]] = []
    seen = {text}
    for _ in range(8 * k + 8):
        if len(out) >= k:
            break
        kind = kinds[int(rng.integers(len(kinds)))]
        cand = _builtin_one(text, kind, rng, pool)
        if cand is None:
            continue
        cand = cand.strip()
        if not cand or cand in seen or len(cand) > 64 or not _ink(cand):
            continue
        if kind not in ("other_image", "random") and cand in text:
            continue
        if any(cand in s for s in screen):
            continue
        seen.add(cand)
        out.append((cand, kind))
    return out


def synth_backend(
    text: str,
    rng: np.random.Generator,
    k: int,
    kinds: Sequence[str],
    forbid: Iterable[str],
    pool: Sequence[str] = (),
) -> list[tuple[str, str]]:
    from qts.synth.negatives import make_near_negatives

    return make_near_negatives(text, rng, k=k, kinds=list(kinds), forbid=list(forbid))


BACKENDS: dict[str, Callable[..., list[tuple[str, str]]]] = {
    "builtin": builtin_backend,
    "synth": synth_backend,
}


def resolve_backend(name: str) -> tuple[str, Callable[..., list[tuple[str, str]]]]:
    if name == "auto":
        try:
            import qts.synth.negatives  # noqa: F401

            return "synth", synth_backend
        except Exception as e:  # noqa: BLE001 - any import problem of the sibling module means fall back
            log.warning("qts.synth.negatives unavailable (%s): using the builtin negative generator", e)
            return "builtin", builtin_backend
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)} or auto")
    return name, BACKENDS[name]


def _rng(seed: int, image: str, text: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(image.encode()), zlib.crc32(text.encode())])


def expand_items(
    items: Sequence[EvalItem],
    backend: str = "auto",
    kinds: Sequence[str] = ALL_KINDS,
    per_kind: int = 1,
    seed: int = 0,
    pool_file: Path | None = None,
    screen_text: dict[str, list[str]] | None = None,
) -> list[EvalItem]:
    """Copy of ``items`` with extra negative queries (existing queries are kept untouched)."""
    bname, fn = resolve_backend(backend)
    for k in kinds:
        if k not in ALL_KINDS:
            raise ValueError(f"unknown negative kind {k!r}; choose from {ALL_KINDS}")
    pool: list[str] = []
    if pool_file is not None:
        pool = [ln.strip() for ln in pool_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    positives = sorted({q.text for it in items for q in it.queries if q.spans})
    out: list[EvalItem] = []
    n_added = 0
    for it in items:
        existing = {q.text for q in it.queries}
        on_screen = [q.text for q in it.queries if q.spans or q.ignore_spans] + list(
            (screen_text or {}).get(it.image, [])
        )
        new: list[QueryTarget] = []
        for q in [q for q in it.queries if q.spans]:
            rng = _rng(seed, it.image, q.text)
            pool_q = [p for p in positives + pool if p != q.text]
            for kind in kinds:
                for cand, got in fn(q.text, rng, per_kind, [kind], on_screen, pool_q):
                    if cand in existing or cand in {n.text for n in new}:
                        continue
                    new.append(QueryTarget(text=cand, spans=[], neg_kind=got))
        n_added += len(new)
        meta = dict(it.meta)
        meta["neg_backend"] = bname
        meta["neg_added"] = len(new)
        out.append(
            EvalItem(
                image=it.image,
                queries=[*it.queries, *new],
                clip=it.clip,
                frame=it.frame,
                t=it.t,
                ignore=it.ignore,
                label=it.label,
                meta=meta,
            )
        )
    log.info("added %d negative queries to %d items (backend=%s)", n_added, len(items), bname)
    return out


def _link_siblings(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name == "index.jsonl":
            continue
        link = dst / p.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(p.resolve())


def _load_screen_text(path: Path) -> dict[str, list[str]]:
    """OCR raw cache (``{"image":..., "lines":[{"text":...}]}``) or ``{"image":..., "texts":[...]}``."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        texts = d.get("texts") or [x["text"] for x in d.get("lines", [])]
        out.setdefault(d["image"], []).extend(texts)
    return out


def run(a: argparse.Namespace) -> int:
    src, dst = Path(a.eval), Path(a.out)
    items = list(read_index(src))
    screen = _load_screen_text(Path(a.screen_text)) if a.screen_text else None
    new = expand_items(
        items,
        a.backend,
        tuple(a.kinds.split(",")),
        a.per_kind,
        a.seed,
        Path(a.pool_file) if a.pool_file else None,
        screen,
    )
    _link_siblings(src, dst)
    write_index(dst, new)
    print(
        f"wrote {dst / 'index.jsonl'}: {sum(len(i.queries) for i in new)} queries over {len(new)} items "
        f"(+{sum(i.meta['neg_added'] for i in new)} negatives)"
    )
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("add-negatives", help="add near-miss / other-string negative queries to an eval set")
    p.add_argument("--eval", required=True, help="source eval-set root")
    p.add_argument(
        "--out", required=True, help="new eval-set root (index.jsonl written, other entries symlinked)"
    )
    p.add_argument("--backend", default="auto", choices=["auto", *sorted(BACKENDS)])
    p.add_argument("--kinds", default=",".join(ALL_KINDS), help=f"comma list of {ALL_KINDS}")
    p.add_argument("--per-kind", type=int, default=1, help="negatives per kind per positive query and item")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pool-file", help="one 'other string' per line (for other_image)")
    p.add_argument(
        "--screen-text",
        help="JSONL with the text read on each image (OCR raw cache); candidates inside it are rejected",
    )
    p.set_defaults(fn=run)
