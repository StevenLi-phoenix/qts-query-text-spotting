"""Minimal stand-in for ``qts.synth`` that follows the same contract (development / tests only).

PIL text on noise + gradient backgrounds, per-character quads, optional rotation (any angle), perspective
(unequal end heights, wide tracking), wrapped two-line blocks, and a query sampler that implements the
semantics of docs/DESIGN.md section 1 closely enough to exercise every target-generation path.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qts.io import EvalItem, write_index
from qts.types import CharBox, ClipSample, FrameLabel, QueryTarget, Span, TextInstance

log = logging.getLogger(__name__)

FONTS = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
]
ZH = (
    "大汉奸陈睿开拍现招募三名击杀玩家坦克飞机战斗胜利失败复活占领据点弹药燃料引擎火炮装填穿甲高爆烟雾"
    "队友敌人发现目标摧毁重伤起火修理灭火返回基地任务完成时间剩余分数排名第一二四五六七八九十百千万"
    "太犬天夫未末己已巳日目白自千干于土士人入八戊戌戍今令鸟乌住往哈哈哈笑的了是不在有我他这中来上个"
)
EN_WORDS = ["Bill", "Mun", "Rocket", "ultimate", "weapon", "DEATH", "STAR", "armored", "space", "station", "Rebel", "spies", "secret", "plans", "Empire", "player", "killed", "by", "tank", "fire", "repair", "ammo", "left", "time", "score", "rank", "Princess", "Leia", "custodian", "stolen", "galaxy", "aabbaab", "ooo", "llIl1", "O0o", "rn", "m", "nn"]
CONFUSABLE = {
    "大": "太犬天夫", "太": "大犬", "未": "末", "末": "未", "己": "已巳", "已": "己巳", "日": "目白", "目": "日自",
    "千": "干于", "干": "千于", "土": "士", "士": "土", "人": "入八", "入": "人八", "戊": "戌戍", "今": "令",
    "鸟": "乌", "住": "往", "O": "0o", "0": "Oo", "l": "I1", "I": "l1", "1": "lI", "m": "n", "n": "m",
}
_font_cache: dict[tuple[int, int], ImageFont.FreeTypeFont] = {}


def _font(fi: int, size: int) -> ImageFont.FreeTypeFont:
    key = (fi, size)
    if key not in _font_cache:
        path, index = FONTS[fi % len(FONTS)]
        _font_cache[key] = ImageFont.truetype(path, size, index=index, layout_engine=ImageFont.Layout.BASIC)
    return _font_cache[key]


def random_text(rng: np.random.Generator, n_lo: int = 4, n_hi: int = 14, kind: str | None = None) -> str:
    kind = kind or str(rng.choice(["zh", "en", "mix"], p=[0.5, 0.25, 0.25]))
    n = int(rng.integers(n_lo, n_hi + 1))
    if kind == "zh":
        return "".join(rng.choice(list(ZH), n))
    if kind == "en":
        out = ""
        while len(out) < n:
            out += ("" if not out else " ") + str(rng.choice(EN_WORDS))
        return out[: max(n, 3)].strip()
    out = ""
    while len(out) < n:
        piece = "".join(rng.choice(list(ZH), int(rng.integers(1, 4)))) if rng.random() < 0.6 else str(rng.choice(EN_WORDS))
        out += (" " if out and rng.random() < 0.5 else "") + piece
    return out[:n].strip()


def _homography(patch_wh: tuple[float, float], centre: tuple[float, float], angle: float, persp: float, rng: np.random.Generator) -> np.ndarray:
    """Patch -> frame: rotate by ``angle`` degrees about the patch centre, optional trapezoid perspective."""
    pw, ph = patch_wh
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    dst = src - np.array([pw / 2, ph / 2], np.float32)
    if persp > 0:
        mode = int(rng.integers(3))
        if mode == 0:  # far end smaller (right side shrinks vertically)
            dst[1, 1] *= 1 - persp
            dst[2, 1] *= 1 - persp
        elif mode == 1:  # left side shrinks
            dst[0, 1] *= 1 - persp
            dst[3, 1] *= 1 - persp
        else:  # top edge narrower (crawl-like)
            dst[0, 0] *= 1 - persp
            dst[1, 0] *= 1 - persp
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = dst @ rot.T + np.array(centre, np.float32)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)).astype(np.float64)


def _warp_pts(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = p @ m[:2, :2].T + m[:2, 2]
    d = p @ m[2, :2] + m[2, 2]
    return (q / d[:, None]).reshape(np.asarray(pts).shape).astype(np.float32)


def draw_line(
    frame: np.ndarray,
    text: str,
    centre: tuple[float, float],
    size: int,
    rng: np.random.Generator,
    *,
    angle: float = 0.0,
    persp: float = 0.0,
    tracking: float = 0.0,
    font_index: int = 0,
    color: tuple[int, int, int] | None = None,
    track_id: int = 0,
    kind: str = "generic",
    block_id: int = -1,
    line_index: int = 0,
) -> TextInstance:
    """Composite one text line into ``frame`` (in place) and return its label."""
    font = _font(font_index, size)
    pad = 4
    xs = [float(pad)]
    for ch in text:
        xs.append(xs[-1] + float(font.getlength(ch)) + tracking * size)
    base = pad + round(0.88 * size)
    pw, ph = int(np.ceil(xs[-1])) + pad, base + round(0.12 * size) + pad + 2
    patch = Image.new("L", (pw, ph), 0)
    draw = ImageDraw.Draw(patch)
    quads: list[np.ndarray | None] = []
    top, bot = base - 0.88 * size, base + 0.12 * size
    for i, ch in enumerate(text):
        if ch.isspace():
            quads.append(None)
            continue
        draw.text((xs[i], base), ch, fill=255, font=font, anchor="ls")
        x1 = xs[i] + float(font.getlength(ch))
        quads.append(np.array([[xs[i], top], [x1, top], [x1, bot], [xs[i], bot]], np.float32))
    m = _homography((pw, ph), centre, angle, persp, rng)
    h, w = frame.shape[:2]
    color = color or tuple(int(v) for v in rng.integers(150, 256, 3))
    # composite only inside the bounding box of the warped patch
    box = _warp_pts(np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32), m)
    x0, y0 = max(int(np.floor(box[:, 0].min())) - 4, 0), max(int(np.floor(box[:, 1].min())) - 4, 0)
    x1, y1 = min(int(np.ceil(box[:, 0].max())) + 4, w), min(int(np.ceil(box[:, 1].max())) + 4, h)
    if x1 > x0 and y1 > y0:
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        alpha = cv2.warpPerspective(np.asarray(patch), shift @ m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        shadow = cv2.GaussianBlur(alpha, (0, 0), 1.2)
        roi = frame[y0:y1, x0:x1].astype(np.float32) * (1 - 0.6 * shadow[..., None])
        frame[y0:y1, x0:x1] = (roi * (1 - alpha[..., None]) + np.array(color, np.float32) * alpha[..., None]).astype(np.uint8)
    chars: list[CharBox | None] = []
    for ch, q in zip(text, quads):
        chars.append(None if q is None else CharBox(char=ch, quad=_warp_pts(q, m), vis=1.0))
    drawn = [q for q in quads if q is not None]
    line = np.array([[drawn[0][0, 0], top], [drawn[-1][1, 0], top], [drawn[-1][1, 0], bot], [drawn[0][0, 0], bot]], np.float32)
    return TextInstance(
        text=text, chars=chars, quad=_warp_pts(line, m), track_id=track_id, kind=kind, block_id=block_id,
        line_index=line_index, style={"px": size, "angle": angle, "persp": persp, "tracking": tracking},
    )


def background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    c0, c1 = rng.integers(10, 110, 3), rng.integers(10, 110, 3)
    t = (gx / w * rng.uniform(0.2, 1) + gy / h * rng.uniform(0.2, 1))[..., None]
    img = c0 * (1 - t / 2) + c1 * (t / 2)
    noise = cv2.resize(rng.normal(0, 18, (h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = img + noise + rng.normal(0, 4, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- ground truth of a query
def _line_quad(chars: list[np.ndarray | None]) -> np.ndarray | None:
    drawn = [q for q in chars if q is not None]
    if not drawn:
        return None
    return np.stack([drawn[0][0], drawn[-1][1], drawn[-1][2], drawn[0][3]]).astype(np.float32)


def _find_all(hay: str, needle: str) -> list[int]:
    out, start = [], 0
    while True:
        i = hay.find(needle, start)
        if i < 0:
            return out
        out.append(i)
        start = i + len(needle)


def query_target(label: FrameLabel, text: str, neg_kind: str | None = None, vis_min: float = 0.3) -> QueryTarget:
    """All occurrences of ``text`` (single line or across one line break of a block)."""
    spans: list[Span] = []
    ignore: list[Span] = []

    def add(parts: list[tuple[int, int, int]]) -> None:
        """parts: (instance index, start in instance text, start in query) for each line piece."""
        inked = [c for c in text if not c.isspace()]
        per_line: list[tuple[int, list[np.ndarray | None]]] = []
        n_vis = 0
        bounds = parts + [(-1, 0, len(text))]
        for (ii, s_inst, s_q), nxt in zip(parts, bounds[1:]):
            inst = label.instances[ii]
            cq: list[np.ndarray | None] = [None] * len(text)
            for j in range(s_q, nxt[2]):
                p = s_inst + (j - s_q)
                if p >= len(inst.text) or inst.text[p] != text[j]:
                    continue  # the separator position of a wrapped match
                cb = inst.chars[p]
                if cb is not None and cb.vis >= vis_min:
                    cq[j] = cb.quad
                    n_vis += 1
            per_line.append((ii, cq))
        cov = n_vis / max(len(inked), 1)
        if cov < 0.3:
            return
        for ii, cq in per_line:
            quad = _line_quad(cq)
            if quad is None:
                continue
            sp = Span(quad=quad, char_quads=cq, track_id=label.instances[ii].track_id, instance_index=ii, coverage=cov)
            (spans if cov >= 0.6 else ignore).append(sp)

    for ii, inst in enumerate(label.instances):
        for s in _find_all(inst.text, text):
            add([(ii, s, 0)])
    blocks: dict[int, dict[int, int]] = {}
    for ii, inst in enumerate(label.instances):
        if inst.block_id >= 0:
            blocks.setdefault(inst.block_id, {})[inst.line_index] = ii
    for lines in blocks.values():
        for li, ia in lines.items():
            ib = lines.get(li + 1)
            if ib is None:
                continue
            ta, tb = label.instances[ia].text, label.instances[ib].text
            for sep in ("", " "):
                joined = ta + sep + tb
                for s in _find_all(joined, text):
                    e = s + len(text)
                    if s < len(ta) and e > len(ta) + len(sep):  # really straddles the break
                        add([(ia, s, 0), (ib, 0, len(ta) + len(sep) - s)])
    return QueryTarget(text=text, spans=spans, ignore_spans=ignore, neg_kind=neg_kind if not spans else None)


def make_negative(text: str, kind: str, rng: np.random.Generator) -> str:
    chars = list(text)
    i = int(rng.integers(len(chars)))
    pool = list(ZH) if any(ord(c) > 0x2E80 for c in chars) else list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    if kind == "confusable":
        cands = [j for j, c in enumerate(chars) if c in CONFUSABLE]
        if cands:
            j = int(rng.choice(cands))
            chars[j] = str(rng.choice(list(CONFUSABLE[chars[j]])))
            return "".join(chars)
        kind = "substitute"
    if kind == "substitute":
        while chars[i].isspace():
            i = int(rng.integers(len(chars)))
        chars[i] = str(rng.choice([c for c in pool if c != chars[i]]))
    elif kind == "swap" and len(chars) >= 2:
        i = min(i, len(chars) - 2)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif kind == "insert":
        chars.insert(i, str(rng.choice(pool)))
    elif kind == "delete" and len(chars) >= 3:
        del chars[i]
    elif kind == "shuffle":
        rng.shuffle(chars)
    else:
        chars = list(random_text(rng, 3, 10))
    return "".join(chars).strip() or "x"


def sample_queries(label: FrameLabel, rng: np.random.Generator, k: int, *, max_len: int = 64) -> list[QueryTarget]:
    """About half positives (whole lines and substrings), half negatives of every kind."""
    out: list[QueryTarget] = []
    seen: set[str] = set()
    visible = [i for i in label.instances if any(c is not None and c.vis >= 0.3 for c in i.chars)]
    tries = 0
    while len(out) < k and tries < 20 * k:
        tries += 1
        if visible and rng.random() < 0.55:
            inst = visible[int(rng.integers(len(visible)))]
            t = inst.text
            nxt = [j for j in label.instances if inst.block_id >= 0 and j.block_id == inst.block_id and j.line_index == inst.line_index + 1]
            if nxt and rng.random() < 0.5:  # a query that runs across the line break of a wrapped block
                a, b = int(rng.integers(1, min(len(t), 6) + 1)), int(rng.integers(1, min(len(nxt[0].text), 6) + 1))
                t = t[-a:] + nxt[0].text[:b]
                qt = query_target(label, t[:max_len])
                if t not in seen and qt.spans:
                    seen.add(t)
                    out.append(qt)
                continue
            if rng.random() < 0.6 and len(t) > 2:
                n = int(rng.integers(1, min(len(t), max_len) + 1))
                s = int(rng.integers(0, len(t) - n + 1))
                t = t[s : s + n]
            t = t.strip()[:max_len]
            if not t or t in seen:
                continue
            qt = query_target(label, t)
            if not qt.spans and not qt.ignore_spans:
                continue
        else:
            kind = str(rng.choice(["random", "substitute", "confusable", "swap", "insert", "delete", "shuffle"]))
            src = visible[int(rng.integers(len(visible)))].text if visible else random_text(rng)
            if rng.random() < 0.5 and len(src) > 4:
                n = int(rng.integers(3, len(src) + 1))
                s = int(rng.integers(0, len(src) - n + 1))
                src = src[s : s + n].strip() or src
            t = make_negative(src, kind, rng)[:max_len]
            if not t or t in seen:
                continue
            qt = query_target(label, t, neg_kind=kind)
            if qt.spans or qt.ignore_spans:
                continue
        seen.add(t)
        out.append(qt)
    return out


# ----------------------------------------------------------------------------- generator
class StubGenerator:
    """Same call signature as ``qts.synth.SynthGenerator`` (frames are 1280x720 unless cfg overrides)."""

    def __init__(self, cfg: dict[str, Any] | None = None, split: str = "train") -> None:
        self.cfg = dict(cfg or {})
        self.split = split

    def generate(self, rng: np.random.Generator, T: int = 1) -> ClipSample:
        h, w = self.cfg.get("size", (720, 1280))
        frame = background(rng, h, w)
        instances: list[TextInstance] = []
        n_lines = int(rng.integers(6, 14))
        tid = 0
        for _ in range(n_lines):
            size = int(rng.integers(11, 30))
            text = random_text(rng)
            r = rng.random()
            angle = 0.0 if r < 0.6 else (float(rng.uniform(-10, 10)) if r < 0.85 else float(rng.uniform(-180, 180)))
            persp = float(rng.uniform(0.2, 0.5)) if rng.random() < 0.15 else 0.0
            tracking = float(rng.uniform(0.3, 1.0)) if rng.random() < 0.1 else 0.0
            centre = (float(rng.uniform(0.2, 0.8) * w), float(rng.uniform(0.08, 0.92) * h))
            inst = draw_line(frame, text, centre, size, rng, angle=angle, persp=persp, tracking=tracking,
                             font_index=int(rng.integers(len(FONTS))), track_id=tid)
            instances.append(inst)
            tid += 1
            if rng.random() < 0.35:  # an off-by-one twin right below
                twin = make_negative(text, "substitute", rng)
                off = np.array([-np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))]) * size * 1.5
                instances.append(draw_line(frame, twin, (centre[0] + off[0], centre[1] + off[1]), size, rng, angle=angle,
                                           persp=0.0, tracking=tracking, font_index=int(rng.integers(len(FONTS))), track_id=tid))
                tid += 1
        for block in range(int(rng.integers(0, 3))):  # sentences wrapped over two lines
            size = int(rng.integers(12, 24))
            cx, cy = float(rng.uniform(0.25, 0.75) * w), float(rng.uniform(0.1, 0.85) * h)
            fidx = int(rng.integers(len(FONTS)))
            for li in range(2):
                instances.append(draw_line(frame, random_text(rng, 6, 12), (cx, cy + li * size * 1.4), size, rng, font_index=fidx,
                                           track_id=tid, kind="subtitle", block_id=block, line_index=li))
                tid += 1
        label = FrameLabel(instances=instances)
        frames = np.repeat(frame[None], T, 0)
        return ClipSample(frames=frames, labels=[label] * T, meta={"stub": True})


# ----------------------------------------------------------------------------- fixed over-fitting set
def overfit_scene(rng: np.random.Generator, size: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, FrameLabel, list[QueryTarget]]:
    """One 640x640 scene with every case the wiring check needs, and a fixed typed query list."""
    h, w = size
    frame = background(rng, h, w)
    inst: list[TextInstance] = []
    queries: list[QueryTarget] = []
    fi = lambda: int(rng.integers(len(FONTS)))
    px = lambda lo=12, hi=22: int(rng.integers(lo, hi + 1))

    def add(text: str, cy: float, **kw: Any) -> TextInstance:
        cx = kw.pop("cx", float(rng.uniform(0.3, 0.7) * w))
        it = draw_line(frame, text, (cx, cy), kw.pop("size", px()), rng, font_index=fi(), track_id=len(inst), **kw)
        inst.append(it)
        return it

    # 1+2: a line and its off-by-one twin on the same screen
    a = random_text(rng, 7, 12, "zh")
    pos = int(rng.integers(1, len(a) - 1))
    twin = a[:pos] + str(rng.choice([c for c in ZH if c != a[pos]])) + a[pos + 1 :]
    sz = px()
    add(a, 28, size=sz)
    add(twin, 28 + sz * 1.6, size=sz)
    # 3: words with spaces, 4: repeated characters
    spaced = " ".join(str(x) for x in rng.choice(EN_WORDS, 4))[:26].strip()
    add(spaced, 100)
    rep = str(rng.choice(["哈哈哈哈大笑哈哈", "aabbaab ooo", "嘿嘿嘿你好好好", "1001 0110 111"]))
    add(rep, 140)
    # 5: slightly rotated, 6: any angle, 7: perspective with wide tracking and unequal end heights
    rot = random_text(rng, 6, 10)
    add(rot, 200, angle=float(rng.uniform(-9, 9)))
    anyrot = random_text(rng, 5, 8)
    add(anyrot, 330, cx=170.0, angle=float(rng.choice([180.0, rng.uniform(25, 155), rng.uniform(-155, -25)])), size=px(14, 22))
    persp = random_text(rng, 6, 9, "en" if rng.random() < 0.5 else "zh")
    add(persp, 330, cx=460.0, angle=float(rng.uniform(-12, 12)), persp=float(rng.uniform(0.3, 0.5)),
        tracking=float(rng.uniform(0.3, 0.8)), size=px(16, 24))
    # 8: a sentence wrapped over two lines
    l1, l2 = random_text(rng, 7, 10, "zh"), random_text(rng, 6, 9, "zh")
    sz = px(13, 20)
    add(l1, 470, size=sz, cx=w / 2, block_id=0, line_index=0, kind="subtitle")
    add(l2, 470 + sz * 1.4, size=sz, cx=w / 2, block_id=0, line_index=1, kind="subtitle")
    # 9: a long line (20-40 characters) for the one-character-off checks on long queries, and a filler
    long_text = random_text(rng, 22, 36, "zh" if rng.random() < 0.6 else "en")
    add(long_text, 560, size=px(12, 15), cx=w / 2)
    add(random_text(rng), 605, size=px(11, 14))
    label = FrameLabel(instances=inst)

    def pos_q(text: str) -> None:
        qt = query_target(label, text)
        assert qt.spans, f"expected a positive: {text!r}"
        queries.append(qt)

    def neg_q(text: str, kind: str) -> None:
        for _ in range(50):
            qt = query_target(label, text, neg_kind=kind)
            if not qt.spans and not qt.ignore_spans:
                queries.append(qt)
                return
            text = make_negative(text, "substitute", rng)
        raise RuntimeError("could not build a negative")

    pos_q(a)  # whole line; the twin must stay silent
    lo = max(pos - 2, 0)
    pos_q(a[lo : pos + 2])  # substring that contains the differing character: only on the original
    common = a[:pos] if pos >= 2 else a[pos + 1 :]
    pos_q(common)  # substring shared with the twin: two boxes
    neg_q(make_negative(a, "substitute", rng), "substitute")  # off-by-one of a visible line
    neg_q(make_negative(twin, str(rng.choice(["insert", "delete", "swap"])), rng), "insert")
    words = spaced.split(" ")
    pos_q(" ".join(words[1:3]) if len(words) >= 3 else spaced)  # contains a space
    pos_q({"哈哈哈哈大笑哈哈": "哈哈大笑", "aabbaab ooo": "bbaab", "嘿嘿嘿你好好好": "你好好", "1001 0110 111": "0110"}[rep])
    pos_q(rot)
    pos_q(anyrot[1:] if len(anyrot) > 3 else anyrot)
    pos_q(persp)
    pos_q(l1[-3:] + l2[:3])  # across the line break: one box per line
    neg_q(make_negative(persp, "substitute", rng), "substitute")
    pos_q(long_text)  # long query: found ...
    neg_q(make_negative(long_text, "substitute", rng), "substitute")  # ... but not with one character changed
    neg_q(make_negative(long_text, "substitute", rng), "substitute")
    return frame, label, queries


def make_overfit_set(n: int = 8, seed: int = 0, size: tuple[int, int] = (640, 640)) -> list[tuple[np.ndarray, FrameLabel, list[QueryTarget]]]:
    rng = np.random.default_rng(seed)
    return [overfit_scene(rng, size) for _ in range(n)]


def write_evalset(root: Path, triples: list[tuple[np.ndarray, FrameLabel, list[QueryTarget]]]) -> Path:
    """Dump (frame, label, queries) triples in the eval-set layout of ``qts.io``."""
    (root / "frames").mkdir(parents=True, exist_ok=True)
    items = []
    for i, (frame, label, queries) in enumerate(triples):
        name = f"frames/{i:06d}.png"
        cv2.imwrite(str(root / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        items.append(EvalItem(image=name, queries=queries, clip="stub", frame=i, label=label))
    write_index(root, items)
    return root
