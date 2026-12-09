"""Text sources for the synthetic generator: "any text that can appear on a game screen".

Player names are only one class (about a third of the lines). The rest is UI vocabulary,
sentences (subtitles, chat, toasts), titles, numbers with units, mixed-script strings.

Data comes from ``data/corpus`` (see its README) when present and falls back to built-in
rule-based generators otherwise. Large corpus files are memory-mapped with a cached newline
index (``cache_dir/corpus_idx``) so every DataLoader worker samples lines uniformly without
loading the files into memory. ``data/corpus/ui_strings_*.txt`` files are picked up
automatically whenever they exist.

Every string handed out here only contains characters the query-side glyph stack can draw
(``qts.data.glyphs.can_render``, the same function the model's queries are rendered with): a
corpus line that has one that cannot is resampled, so frames never show a real glyph whose query
glyph would be the bit-pattern fallback. Counts are logged at low frequency (``TextSource.filter_stats``).

Corpus lines are untrusted data: they are only sampled, cleaned and rendered, never executed or
logged.
"""

from __future__ import annotations

import hashlib
import logging
import mmap
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qts.data.glyphs import can_render, default_renderer
from qts.synth.config import SynthConfig

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------
# Built-in fallback material (neutral, hand-written).
# --------------------------------------------------------------------------------------------
_FALLBACK_HANZI = (
    "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事"
    "其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只"
    "主没公从知全己由太民第力把开两长部样重员性美头理已体实各现间问正气等手意明合常西外很门东高本加电"
    "系相题动表应通老口点马条量新给化物政解果期向原北光百少水些四路世山机比车月真走直信色文海内但九万"
    "八立工五平难做提入线报关接任建议次安使七场王风处被六清思连书反受何候件别感白社利指教叫更品张象数"
    "打放究深离尔德复导持形写台位论资米器统吗非切规片式先研制观转南达拉调格名热收满亲认单义流类团包济"
    "病极列史告证改般备志标造兴音易始飞确精早领英决城存治区眼须科讲布神响强按往识办约至示求断速轻组底"
    "跟愿划型半保随青集游完况费需落战士击毁敌友攻防胜负败杀死伤血枪弹炮坦克舰队装甲载具玩家伍级经验金"
    "币奖励务目结束继续返回设置退确取消准就绪排积助亡剩余距度燃料引擎油阀空雷导侦察驱逐巡洋航母潜艇"
)
_FALLBACK_UI = [
    "开始游戏", "继续", "设置", "退出", "确定", "取消", "返回", "任务完成", "任务失败", "胜利", "失败",
    "已被击毁", "攻击者为", "助攻", "击杀", "死亡", "得分", "排名", "等级", "经验值", "金币", "奖励",
    "准备就绪", "等待其他玩家", "正在加载", "连接中", "网络延迟", "剩余时间", "弹药", "燃料", "速度",
    "高度", "距离", "目标已摧毁", "占领据点", "据点被占领", "我方", "敌方", "队伍", "全部", "系统",
    "飞行员昏迷", "引擎损坏", "起火", "修理中", "装填中", "瞄准", "开火", "撤退", "集合", "补给",
    "START", "CONTINUE", "OPTIONS", "QUIT", "VICTORY", "DEFEAT", "MISSION COMPLETE", "LOADING",
    "PAUSED", "READY", "KILLS", "DEATHS", "ASSISTS", "SCORE", "LEVEL UP", "NEW RECORD", "RESPAWN",
    "Press E to interact", "Objective captured", "Enemy destroyed", "Reloading", "Low fuel",
]
_FALLBACK_SENT = [
    "敌军摧毁了我方的战区。我方将失去大量分数。", "我方占领了据点。", "请在规定时间内到达指定地点",
    "你的队伍需要支援", "目标已经被摧毁", "下一回合即将开始", "按住空格键跳过", "正在保存游戏进度",
    "The enemy has captured point B.", "Your team needs support.", "Next round starts in 10 seconds.",
]
_EN_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "fox", "golf", "hotel", "wolf", "hawk", "raven", "storm", "iron", "steel", "shadow", "ghost", "night", "red", "blue", "green", "black", "white", "silver", "gold", "star", "moon", "sun", "sky", "fire", "ice", "stone", "river", "lake", "hill", "north", "south", "east", "west", "king", "queen", "knight", "hunter", "sniper", "pilot", "tank", "ace", "rider", "bear", "lion", "tiger", "eagle", "falcon", "dragon", "viper", "cobra", "rocket", "blade", "arrow", "spark", "nova", "zero", "one", "two", "three", "nine", "lucky", "happy", "crazy", "silent", "rapid"]
_RU_WORDS = ["волк", "ястреб", "буря", "сталь", "тень", "ночь", "красный", "синий", "звезда", "луна", "огонь", "лёд", "камень", "река", "север", "юг", "восток", "запад", "король", "охотник", "пилот", "танк", "орёл", "сокол", "дракон", "ракета", "стрела", "ноль", "один", "два", "три"]
_JA_WORDS = ["さくら", "ゆうき", "ひかり", "そら", "かぜ", "ほし", "つき", "あお", "しろ", "くろ", "ねこ", "いぬ", "タロウ", "ハヤテ", "ミサキ", "サクラ", "ユウキ", "ソラ", "カゼ", "ホシ", "ツキ", "ブルー", "レッド", "ゴースト", "ナイト", "ストーム"]
_CLAN_FMT = ["[{}]", "={}=", "^{}^", "-{}-", "<{}>", "《{}》", "{{{}}}", "#{}", "|{}|", "{}丶", "【{}】"]
_NAME_DECOR = ["丶", "灬", "ゞ", "の", "★", "☆", "々", "※", "◆", "♂", "♀", "_", "·", "°", "~", "ღ", "Ψ"]
_ZH_VEH_TYPES = ["战", "复战", "重爆", "轻爆", "舰攻", "舰爆", "攻", "侦", "战车", "自走炮"]
_ZH_VEH_NUMS = ["一式", "二式", "三式", "九七式", "九六式", "零式", "四式", "五式", "九九式", "百式"]
_UNITS = ["km", "m", "km/h", "米", "公里", "%", "kg", "s", "秒", "分", "HP", "MP", "pts", "x", "毫米"]

# Script ranges used for statistics / balancing.
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_CYR = re.compile(r"[\u0400-\u04ff]")
_LOG_EVERY = 50_000  # corpus strings between two filter summaries (per process)
_CTRL = re.compile(r"[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\ufe00-\ufe0f]")


def clean_text(s: str) -> str:
    """Strip control/format characters and normalise whitespace to single ASCII spaces."""
    s = _CTRL.sub("", s)
    s = " ".join(s.split())
    # Drop combining marks and emoji-presentation symbols (no reliable glyph coverage).
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Me", "Cs", "Co", "Cn", "So") and ch not in "★☆◆◇■□●○▲△▼▽※♂♀♪♥♦♣♠ღΨ°":
            continue
        if ord(ch) >= 0x1F000:
            continue
        out.append(ch)
    return "".join(out).strip()


def _window_words(s: str, max_len: int, rng: np.random.Generator) -> str:
    """A window of at most ``max_len`` chars; texts with spaces are cut at word boundaries."""
    if " " in s and not _HAN.search(s):
        words = s.split(" ")
        st = int(rng.integers(0, len(words)))
        out = ""
        for w in words[st:]:
            cand = (out + " " + w) if out else w
            if len(cand) > max_len:
                break
            out = cand
        if out:
            return out
    st = int(rng.integers(0, len(s) - max_len + 1))
    return s[st : st + max_len].strip()


# --------------------------------------------------------------------------------------------
# Memory-mapped line files
# --------------------------------------------------------------------------------------------
class LineFile:
    """Uniform random line access to a large UTF-8 text file via mmap + cached newline index."""

    def __init__(self, path: Path, cache_dir: Path) -> None:
        self.path = path
        self._mm: mmap.mmap | None = None
        self._idx: np.ndarray | None = None
        self._cache_dir = cache_dir

    def _open(self) -> None:
        if self._mm is not None:
            return
        fd = os.open(self.path, os.O_RDONLY)
        try:
            self._mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        st = self.path.stat()
        key = hashlib.sha1(f"{self.path}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
        cp = self._cache_dir / f"{self.path.stem}_{key}.npy"
        if cp.is_file():
            self._idx = np.load(cp, mmap_mode="r")
        else:
            buf = np.frombuffer(self._mm, dtype=np.uint8)
            nl = np.flatnonzero(buf == 10)
            starts = np.concatenate([[0], nl + 1]).astype(np.int64)
            starts = starts[starts < buf.size]
            idx = starts.astype(np.uint32 if buf.size < 2**32 else np.uint64)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp, idx)
            os.replace(tmp, cp)
            self._idx = np.load(cp, mmap_mode="r")
            log.debug("indexed %s: %d lines", self.path.name, idx.size)

    def __len__(self) -> int:
        self._open()
        assert self._idx is not None
        return int(self._idx.size)

    def line(self, i: int) -> str:
        self._open()
        assert self._mm is not None and self._idx is not None
        a = int(self._idx[i])
        b = self._mm.find(b"\n", a)
        if b < 0:
            b = len(self._mm)
        return self._mm[a:b].decode("utf-8", errors="ignore")

    def sample(self, rng: np.random.Generator) -> str:
        n = len(self)
        if n == 0:
            return ""
        return self.line(int(rng.integers(n)))


# --------------------------------------------------------------------------------------------
# Text source
# --------------------------------------------------------------------------------------------
@dataclass
class Segment:
    """A piece of a line with a semantic role; fields let queries target e.g. just the name."""

    text: str
    role: str  # name | clan | vehicle | ui | sentence | number | title | misc | sep


# Categories of corpus files -> filename patterns.
_CORPUS_CATS: dict[str, tuple[str, ...]] = {
    "zh_title": ("zh_wiki_titles",),
    "zh_short": ("zh_danmaku",),
    "zh_sent": ("zh_comments_chat",),
    "en_title": ("en_wiki_titles",),
    "en_sent": ("en_tatoeba",),
    "ru_title": ("ru_wiki_titles",),
    "ru_sent": ("ru_tatoeba",),
    "ja_title": ("ja_wiki_titles",),
    "ja_sent": ("ja_tatoeba",),
    "name_en": ("names_minecraft_en", "names_synth_en", "names_seclists_usernames"),
    "name_zh_given": ("names_zh_given",),
}


class TextSource:
    """Samples strings for every text role. One instance per process (see ``get_text_source``)."""

    def __init__(self, cfg: SynthConfig) -> None:
        self.cfg = cfg
        root = cfg.data_root / "corpus"
        idx_dir = cfg.cache_dir / "corpus_idx"
        self.files: dict[str, list[LineFile]] = {}
        if root.is_dir():
            for cat, pats in _CORPUS_CATS.items():
                fs = [LineFile(root / f"{p}.txt", idx_dir) for p in pats if (root / f"{p}.txt").is_file()]
                if fs:
                    self.files[cat] = fs
            for p in sorted(root.glob("ui_strings_*.txt")):  # one file per language: ui_strings_<lang>.txt
                lang = p.stem.rsplit("_", 1)[-1]
                self.files.setdefault(f"ui_{lang}", []).append(LineFile(p, idx_dir))
                self.files.setdefault("ui", []).append(LineFile(p, idx_dir))
        self.hanzi, self.hanzi_p = self._load_freq(root / "hanzi_freq.tsv")
        n_hanzi = len(self.hanzi)
        keep = [i for i, c in enumerate(self.hanzi) if can_render(c)]
        if len(keep) < n_hanzi:  # characters the query-side glyph stack cannot draw
            w = self.hanzi_p[keep]
            self.hanzi, self.hanzi_p = [self.hanzi[i] for i in keep], w / w.sum()
        # corpus strings checked / rejected for unrenderable characters (per process, logged every _LOG_EVERY checks)
        self.filter_stats = {"checked": 0, "rejected": 0}
        self.rejected_chars: Counter[str] = Counter()
        log.info(
            "text source: corpus categories=%s ui=%s hanzi=%d (%d unrenderable dropped)",
            sorted(self.files),
            sorted(k for k in self.files if k.startswith("ui_")),
            len(self.hanzi),
            n_hanzi - len(self.hanzi),
        )

    @staticmethod
    def _load_freq(path: Path) -> tuple[list[str], np.ndarray]:
        chars: list[str] = []
        counts: list[float] = []
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 2 and len(p[0]) == 1:
                        try:
                            counts.append(float(p[1]))
                        except ValueError:
                            continue
                        chars.append(p[0])
                    if len(chars) >= 7000:
                        break
        if not chars:
            chars = list(dict.fromkeys(_FALLBACK_HANZI))
            counts = [1.0 / (i + 10) for i in range(len(chars))]
        w = np.sqrt(np.asarray(counts, dtype=np.float64))
        return chars, w / w.sum()

    # ---------------------------------------------------------------- primitives
    def _renderable(self, s: str) -> bool:
        """Whether the query-side glyph stack can draw every character of ``s`` (counted, summarised rarely)."""
        st = self.filter_stats
        st["checked"] += 1
        ok = can_render(s)
        if not ok:
            st["rejected"] += 1
            self.rejected_chars.update(default_renderer().uncovered(s))
        if st["checked"] % _LOG_EVERY == 0:
            log.info(
                "text filter: %d of %d corpus strings rejected for unrenderable characters (%.3f%%); distinct chars %d, top %s",
                st["rejected"], st["checked"], 100.0 * st["rejected"] / st["checked"], len(self.rejected_chars),
                [f"U+{ord(c):04X}x{n}" for c, n in self.rejected_chars.most_common(5)],
            )
        return ok

    def _corpus(self, rng: np.random.Generator, cat: str, max_len: int, min_len: int = 1) -> str | None:
        fs = self.files.get(cat)
        if not fs:
            return None
        for _ in range(6):
            f = fs[int(rng.integers(len(fs)))]
            s = clean_text(f.sample(rng))
            if cat.startswith("ui"):
                s = self._fill_placeholders(s, rng)
            if min_len <= len(s) <= max_len:
                if self._renderable(s):
                    return s
                continue  # resample the whole string rather than delete the character
            if len(s) > max_len >= 4:
                piece = _window_words(s, max_len, rng)
                if len(piece) >= min_len and self._renderable(piece):
                    return piece
        return None

    def _fill_placeholders(self, s: str, rng: np.random.Generator) -> str:
        """Localisation strings carry format slots (%d, %s, {0}, <b>, \\n): fill or drop them."""
        if "%" not in s and "{" not in s and "<" not in s and "\\" not in s and "$" not in s:
            return s

        def num(_m: re.Match[str]) -> str:
            return str(int(rng.integers(1, 1000)))

        def word(_m: re.Match[str]) -> str:
            return self.word(rng).capitalize() if rng.random() < 0.5 else self.hanzi_str(rng, 2)

        s = re.sub(r"%(?:\d+\$)?[-+ 0#]*\d*(?:\.\d+)?[dif]", num, s)
        s = re.sub(r"%(?:\d+\$)?[-+ 0#]*\d*[sS@]", word, s)
        s = re.sub(r"\{[^{}]{0,20}\}", num, s)
        s = re.sub(r"\$\w+", word, s)
        s = re.sub(r"<[^<>]{0,30}>|\\[nrt]|&\w+;|%%", " ", s)
        return " ".join(s.split())

    def hanzi_str(self, rng: np.random.Generator, n: int) -> str:
        idx = rng.choice(len(self.hanzi), size=n, p=self.hanzi_p)
        return "".join(self.hanzi[i] for i in idx)

    def hanzi_char(self, rng: np.random.Generator) -> str:
        return self.hanzi[int(rng.choice(len(self.hanzi), p=self.hanzi_p))]

    # ---------------------------------------------------------------- roles
    def zh_phrase(self, rng: np.random.Generator, max_len: int = 14) -> str:
        r = rng.random()
        s: str | None = None
        for attempt in range(2):
            if r < 0.3:
                s = self._corpus(rng, "zh_title", max_len, 2)
            elif r < 0.55:
                s = self._corpus(rng, "zh_short", max_len, 2)
            elif r < 0.9:
                s = self._corpus(rng, "ui_zh", max_len, 2) or self._corpus(rng, "zh_title", max_len, 2)
            if s and _HAN.search(s):
                return s
            r = rng.random() * 0.9
        if rng.random() < 0.5:
            return _FALLBACK_UI[int(rng.integers(len(_FALLBACK_UI)))][:max_len]
        return self.hanzi_str(rng, int(rng.integers(2, max(3, min(max_len, 9)))))

    def sentence(self, rng: np.random.Generator, lang: str = "zh", max_len: int = 28) -> str:
        cat = {"zh": "zh_sent", "en": "en_sent", "ru": "ru_sent", "ja": "ja_sent"}.get(lang, "zh_sent")
        s = self._corpus(rng, cat, max_len, 3)
        if not s and lang == "zh":
            s = self._corpus(rng, "zh_short", max_len, 3)
        if not s:
            s = _FALLBACK_SENT[int(rng.integers(len(_FALLBACK_SENT)))][:max_len]
        return s

    def long_sentence(self, rng: np.random.Generator, lang: str = "en", min_len: int = 33, max_len: int = 64) -> str:
        """A line of ``min_len``..``max_len`` characters (video-subtitle length) with spaces and punctuation.

        Taken from the sentence corpus when a sentence of that length exists; otherwise two shorter
        sentences are joined (and cut at a word boundary). Chinese lines occasionally carry an
        embedded Latin word / number between spaces (mixed-language subtitles).
        """
        cat = {"zh": "zh_sent", "en": "en_sent", "ru": "ru_sent", "ja": "ja_sent"}.get(lang, "zh_sent")
        s: str | None = None
        for _ in range(4):
            s = self._corpus(rng, cat, max_len, min_len)
            if s:
                break
        if not s:
            parts: list[str] = []
            for _ in range(4):
                p = self.sentence(rng, lang, max(8, max_len // 2))
                if p:
                    parts.append(p)
                if len(" ".join(parts)) >= min_len + 4:
                    break
            sep = "，" if lang in ("zh", "ja") and rng.random() < 0.7 else (" " if lang not in ("zh", "ja") else "")
            s = sep.join(x.rstrip("。.,，") if i < len(parts) - 1 else x for i, x in enumerate(parts))
            if len(s) > max_len:
                s = _window_words(s, max_len, rng) if " " in s and not _HAN.search(s) else s[:max_len]
            s = s.strip()
        if lang == "zh" and rng.random() < 0.12 and len(s) + 10 <= max_len:
            ins = self.word(rng, "en").capitalize() if rng.random() < 0.6 else self.number(rng)
            k = int(rng.integers(3, max(4, len(s) - 2)))
            s = f"{s[:k]} {ins} {s[k:]}"
        while len(s) < min_len and len(s) + 8 <= max_len:  # corpus miss: pad with a second clause
            s = s + (" " if lang not in ("zh", "ja") else "，") + self.sentence(rng, lang, 12)
        return s[:max_len].strip()

    def ui_string(self, rng: np.random.Generator, max_len: int = 20, lang: str | None = None) -> str:
        """Game UI wording (open-source game localisation files), mostly Chinese."""
        if lang is None:
            lang = str(rng.choice(["zh", "en", "ja", "ru"], p=[0.55, 0.27, 0.1, 0.08]))
        s = self._corpus(rng, f"ui_{lang}", max_len, 1) if rng.random() < 0.85 else None
        if not s:
            s = self._corpus(rng, "ui", max_len, 1) if rng.random() < 0.5 else None
        if not s:
            s = _FALLBACK_UI[int(rng.integers(len(_FALLBACK_UI)))]
        return s[:max_len].strip() or _FALLBACK_UI[0]

    def title(self, rng: np.random.Generator, max_len: int = 16) -> str:
        r = rng.random()
        if r < 0.45:
            s = self._corpus(rng, "zh_title", max_len, 2)
        elif r < 0.65:
            s = self._corpus(rng, "en_title", max_len, 2)
        elif r < 0.75:
            s = self._corpus(rng, "ja_title", max_len, 2)
        elif r < 0.82:
            s = self._corpus(rng, "ru_title", max_len, 2)
        else:
            s = self.ui_string(rng, max_len)
        return s or self.zh_phrase(rng, max_len)

    def word(self, rng: np.random.Generator, lang: str = "en") -> str:
        lst = {"en": _EN_WORDS, "ru": _RU_WORDS, "ja": _JA_WORDS}[lang]
        return lst[int(rng.integers(len(lst)))]

    def number(self, rng: np.random.Generator) -> str:
        r = rng.random()
        if r < 0.25:
            v = rng.uniform(0.1, 30)
            return f"{v:.2f} {_UNITS[int(rng.integers(3))]}"
        if r < 0.45:
            return f"{int(rng.integers(0, 5000))} {_UNITS[int(rng.integers(len(_UNITS)))]}"
        if r < 0.55:
            return f"{int(rng.integers(0, 60)):02d}:{int(rng.integers(0, 60)):02d}"
        if r < 0.65:
            a = int(rng.integers(1, 3000))
            return f"{a}/{int(rng.integers(a, 3001))}"
        if r < 0.72:
            return f"{int(rng.integers(0, 101))}%"
        if r < 0.8:
            return f"+{int(rng.integers(1, 2000))}"
        if r < 0.86:
            return f"Lv.{int(rng.integers(1, 120))}"
        if r < 0.92:
            return f"x{int(rng.integers(2, 99))}"
        return f"{int(rng.integers(1000, 10_000_000)):,}"

    # ---------------------------------------------------------------- player names
    def player_name(self, rng: np.random.Generator) -> str:
        r = rng.random()
        name: str | None = None
        if r < 0.38:
            name = self._corpus(rng, "name_en", 18, 3)
            if name and rng.random() < 0.3:
                name += str(int(rng.integers(0, 10 ** int(rng.integers(1, 5)))))
        elif r < 0.6:
            name = self._zh_nick(rng)
        elif r < 0.68:
            name = self._corpus(rng, "name_zh_given", 4, 2)
        elif r < 0.76:
            w = self.word(rng, "ja")
            name = w + (str(int(rng.integers(0, 100))) if rng.random() < 0.4 else "")
        elif r < 0.82:
            w = self.word(rng, "ru").capitalize()
            name = w + ("_" + str(int(rng.integers(0, 1000))) if rng.random() < 0.5 else "")
        if not name:
            name = self._latin_handle(rng)
        if rng.random() < 0.18:
            tag = self._clan_tag(rng)
            name = tag + (" " if rng.random() < 0.6 else "") + name
        if rng.random() < 0.08:
            d = _NAME_DECOR[int(rng.integers(len(_NAME_DECOR)))]
            name = d + name if rng.random() < 0.5 else name + d
        name = clean_text(name)[:24]
        if not self._renderable(name):  # cannot happen with filtered parts; keeps the guarantee local
            name = self._latin_handle(rng)
        return name

    def _latin_handle(self, rng: np.random.Generator) -> str:
        w1 = self.word(rng, "en")
        w2 = self.word(rng, "en")
        style = int(rng.integers(6))
        num = str(int(rng.integers(0, 10 ** int(rng.integers(1, 5)))))
        if style == 0:
            return w1.capitalize() + w2.capitalize() + num
        if style == 1:
            return f"{w1}_{w2}{num}"
        if style == 2:
            return f"{w1.upper()}{num}"
        if style == 3:
            return f"{w1}-{w2[:3]}{num}"
        if style == 4:
            return f"xX_{w1.capitalize()}_Xx"
        return f"{w1.capitalize()}#{num[:2]}"

    def _clan_tag(self, rng: np.random.Generator) -> str:
        if rng.random() < 0.7:
            core = "".join(chr(int(c)) for c in rng.integers(65, 91, size=int(rng.integers(2, 6))))
        else:
            core = self.hanzi_str(rng, int(rng.integers(1, 4)))
        return _CLAN_FMT[int(rng.integers(len(_CLAN_FMT)))].format(core)

    def _zh_nick(self, rng: np.random.Generator) -> str:
        """Chinese online nickname by rules (no nickname corpus exists)."""
        r = rng.random()
        if r < 0.35:
            core = self._corpus(rng, "zh_short", 8, 2) or self.hanzi_str(rng, 3)
        elif r < 0.6:
            core = self._corpus(rng, "zh_title", 7, 2) or self.hanzi_str(rng, 3)
        else:
            core = self.hanzi_str(rng, int(rng.integers(2, 6)))
        core = "".join(c for c in core if not c.isspace())[:10]
        r2 = rng.random()
        if r2 < 0.2:
            core += str(int(rng.integers(0, 10000)))
        elif r2 < 0.32:
            core = self.word(rng, "en") + core if rng.random() < 0.5 else core + self.word(rng, "en")
        elif r2 < 0.42:
            # two phrases with a space, like long nicknames in the case video
            core = core + " " + self.hanzi_str(rng, int(rng.integers(2, 7)))
        return core

    def vehicle(self, rng: np.random.Generator) -> str:
        r = rng.random()
        if r < 0.4:
            letters = "".join(chr(int(c)) for c in rng.integers(65, 91, size=int(rng.integers(1, 4))))
            s = f"{letters}{'-' if rng.random() < 0.6 else ' '}{int(rng.integers(1, 300))}"
            if rng.random() < 0.35:
                s += rng.choice(["A", "B", "C", "D", "E", "F-4", "G", "M", " V", "-2", "-2M"])
            return s
        if r < 0.7:
            s = _ZH_VEH_NUMS[int(rng.integers(len(_ZH_VEH_NUMS)))] + _ZH_VEH_TYPES[int(rng.integers(len(_ZH_VEH_TYPES)))]
            if rng.random() < 0.4:
                s += rng.choice(["甲型", "乙型", "丙型", "改", "II"])
            return s
        if r < 0.82:
            pre = rng.choice(["Як", "Ил", "Ла", "Ту", "Т", "ИС", "МиГ", "Пе", "КВ"])
            return f"{pre}-{int(rng.integers(1, 100))}"
        if r < 0.9:
            return self.hanzi_str(rng, int(rng.integers(2, 5)))
        return f"{self.word(rng, 'en').capitalize()} {rng.choice(['I', 'II', 'III', 'IV', 'Mk.2', 'H', 'E'])}"

    # ---------------------------------------------------------------- generic "any screen text"
    def any_text(self, rng: np.random.Generator, max_len: int = 18) -> list[Segment]:
        """A generic on-screen string. Mix: zh UI/phrases (main), sentences, en/ru/ja, numbers, names."""
        r = rng.random()
        if r < 0.22:
            return [Segment(self.zh_phrase(rng, max_len), "ui")]
        if r < 0.32:
            return [Segment(self.ui_string(rng, max_len), "ui")]
        if r < 0.44:
            return [Segment(self.sentence(rng, "zh", max_len), "sentence")]
        if r < 0.52:
            return [Segment(self.title(rng, max_len), "title")]
        if r < 0.58:
            lang = str(rng.choice(["en", "ru", "ja"], p=[0.6, 0.2, 0.2]))
            return [Segment(self.sentence(rng, lang, max_len), "sentence")]
        if r < 0.68:
            # label: value
            key = self.zh_phrase(rng, 6) if rng.random() < 0.7 else self.word(rng).capitalize()
            sep = rng.choice([": ", "：", " ", " - "])
            return [Segment(key, "ui"), Segment(str(sep), "sep"), Segment(self.number(rng), "number")]
        if r < 0.76:
            return [Segment(self.number(rng), "number")]
        if r < 0.84:
            # mixed script phrase
            a = self.zh_phrase(rng, 6)
            b = self.word(rng, str(rng.choice(["en", "ja", "ru"])))
            return [Segment(a + (" " if rng.random() < 0.5 else "") + b, "misc")]
        if r < 0.92:
            return [Segment(self.player_name(rng), "name")]
        # random characters (OCR-style noise strings)
        n = int(rng.integers(2, 10))
        alpha = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789"
        if rng.random() < 0.5:
            s = "".join(alpha[int(i)] for i in rng.integers(len(alpha), size=n))
        else:
            s = self.hanzi_str(rng, n)
        return [Segment(s, "misc")]


_SOURCES: dict[tuple[str, str], TextSource] = {}


def get_text_source(cfg: SynthConfig | None = None) -> TextSource:
    """Per-process singleton (keyed by data/cache roots)."""
    cfg = cfg or SynthConfig()
    key = (str(cfg.data_root), str(cfg.cache_dir))
    src = _SOURCES.get(key)
    if src is None:
        src = TextSource(cfg)
        _SOURCES[key] = src
    return src
