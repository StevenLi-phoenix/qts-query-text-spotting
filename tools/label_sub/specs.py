"""Hand-written query specs of the four clips: which subtitle texts exist, where/when (frame ranges, inclusive) they
are on screen (hand-decided from the contact sheets), their ink style, optional hand seeds.

``present`` = frames where any trace of the sprite is on screen; outside it the query is a negative (absent) in the
clip.  ``keys`` = hand-drawn seed quads (one per visual line, reading order tl,tr,br,bl, 720p px) that are snapped to
the ink (or used as-is for frames in ``nosnap``).  ``region`` restricts the OCR match to a part of the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Quad = list[list[float]]


@dataclass
class QSpec:
    text: str
    lines: list[str]
    present: list[tuple[int, int]]
    tags: list[str] = field(default_factory=list)
    style: str = "outline"  # outline | plain  (see ink.py)
    region: tuple[int, int, int, int] | None = None
    keys: dict[int, list[Quad]] = field(default_factory=dict)
    nosnap: set[int] = field(default_factory=set)
    rotated: bool = False  # text is rotated: OCR / hand quads keep their orientation (else seeds are made axis-aligned)
    use_ocr: bool = True  # False: only hand keys seed this query
    char_edges: dict[int, list] | None = None  # per line, per character (a, b) fractions along the line (None = estimated)
    fit_x: int | None = None  # rigid sprite sliding in x: polynomial degree for x0(t) (size / y constant)
    static: bool = False  # sprite never moves: one quad (median of the opaque frames) for all frames


def Q(text: str, present, tags=(), lines=None, **kw) -> QSpec:
    kw.setdefault("static", "static" in tags)
    return QSpec(text, list(lines) if lines else [text], list(present), list(tags), **kw)


SPECS: dict[str, list[QSpec]] = {
    "ksp_a": [
        Q("a lot of power", [(4230, 4297)], ["static", "fade"], static=True, region=(0, 330, 1280, 640)),
        Q("Bill", [(4300, 4408)], ["move", "scale", "fade"], region=(450, 400, 1280, 720),
          keys={4392: [[[994, 531], [1032, 531], [1032, 551], [994, 551]]],
                4398: [[[988, 522], [1023, 522], [1023, 541], [988, 541]]],
                4404: [[[980, 534], [1019, 534], [1019, 553], [980, 553]]]}),
        Q("Bill's Mun Rocket", [(4316, 4406)], ["move", "scale", "fade", "partial"], region=(0, 380, 1280, 600)),
        Q("Bob's Mun rocket", [(4380, 4491)], ["static", "fade"], static=True, region=(0, 560, 1280, 720)),
    ],
    "ksp_b": [
        Q("the craft is split in two : an eve lander & a gilly lander", [(25828, 25934)], ["static"], style="plain", use_ocr=False,
          keys={25900: [[[74.7, 665.5], [1204, 665.5], [1204, 704], [74.7, 704]]]}, nosnap={25900}),
        Q("EVE", [(25855, 25900)], ["move", "partial"], region=(0, 0, 640, 300), fit_x=1),
        Q("GILLY", [(25855, 25933)], ["static"], region=(640, 0, 1280, 300)),
        Q("Each lander ajusts its trajectory", [(25941, 25949)], ["static"], style="plain", use_ocr=False,
          keys={25946: [[[306, 665.7], [976, 665.7], [976, 705.5], [306, 705.5]]]}, nosnap={25946}),
    ],
    "ksp_c": [
        Q("While Bob is aura farming...", [(9840, 9858)], ["static", "multiline"], lines=["While Bob", "is aura farming..."], style="plain",
          use_ocr=False, keys={9845: [[[366, 258.5], [913, 258.5], [913, 337.5], [366, 337.5]],
                                      [[204, 369], [1045.5, 369], [1045.5, 468.5], [204, 468.5]]]}, nosnap={9845}),
        Q("MUN", [(9859, 9969)], ["static", "rotate"], style="plain", rotated=True, use_ocr=False,
          keys={9900: [[[1236.5, 165], [1236.5, 410], [1158.5, 410], [1158.5, 165]]]}, nosnap={9900},
          char_edges={0: [(0.0, 0.312), (0.388, 0.655), (0.728, 1.0)]}),
        Q("The unmanned flight 5 is reaching its destination", [(9859, 9969)], ["static", "multiline"], style="plain", use_ocr=False,
          lines=["The unmanned flight 5 is reaching", "its destination"],
          keys={9930: [[[258, 621.5], [1007.5, 621.5], [1007.5, 662], [258, 662]],
                       [[486, 668], [793.5, 668], [793.5, 702], [486, 702]]]}, nosnap={9930}),
    ],
    "ksp_d": [
        Q("Bye", [(23385, 23489)], ["static"], style="plain", region=(400, 560, 900, 720)),
        Q("Damn it", [(23426, 23489)], ["static"], style="plain", region=(700, 250, 1000, 340)),
    ],
}
