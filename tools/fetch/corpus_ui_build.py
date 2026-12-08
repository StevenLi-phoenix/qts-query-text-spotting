#!/usr/bin/env python3
"""Build UI-string corpora (zh/en/ru/ja) from open-source game localisation files.

Input : data/_dl/ui/<source>/repo/...  (downloaded by corpus_ui_download.sh; untrusted,
        parsed only, never executed). Run with `python3 -I`.
Output: data/corpus/ui_strings_{zh,en,ru,ja}.txt  (one string per line, de-duplicated)
        logs/corpus_ui_build_<ts>.log, logs/corpus_ui_build_stats.json

Cleaning: strip tags / colour codes / mnemonic markers, replace format placeholders
with example values, drop code-like or >60-char lines, drop untranslated entries.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import random
import re
import sys
from collections import OrderedDict

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DL = os.path.join(ROOT, "data", "_dl", "ui")
OUT = os.path.join(ROOT, "data", "corpus")
LOG_DIR = os.path.join(ROOT, "logs")
MAX_LEN = 60
RNG = random.Random(20260101)  # deterministic placeholder examples

TS = dt.datetime.now().strftime("%Y%m%d%H%M%S")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, f"corpus_ui_build_{TS}.log")


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, file=sys.stderr)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- parsers
PO_ESC = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


def po_unescape(s: str) -> str:
    return re.sub(r"\\(.)", lambda m: PO_ESC.get(m.group(1), m.group(1)), s)


def parse_po(path: str):
    """Yield (msgid, [msgstr...]) for non-fuzzy entries with a non-empty msgid."""
    entries = []
    cur = None  # dict
    field = None
    fuzzy = False

    def flush():
        nonlocal cur, fuzzy
        if cur and cur["msgid"] and not fuzzy:
            entries.append((cur["msgid"], [v for _, v in sorted(cur["msgstr"].items()) if v]))
        cur, fuzzy = None, False

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                flush()
                field = None
                continue
            if line.startswith("#,"):
                if "fuzzy" in line:
                    fuzzy = True
                continue
            if line.startswith("#"):
                continue
            m = re.match(r'(msgctxt|msgid_plural|msgid|msgstr(?:\[(\d+)\])?)\s+"(.*)"$', line)
            if m:
                key, idx, val = m.group(1), m.group(2), po_unescape(m.group(3))
                if key in ("msgctxt", "msgid"):
                    if cur is not None and (cur["msgid"] or cur["msgstr"]):
                        flush()
                    if cur is None:
                        cur = {"msgid": "", "msgstr": {}}
                if key == "msgid":
                    cur["msgid"] = val
                elif key.startswith("msgstr"):
                    cur["msgstr"][int(idx or 0)] = val
                field = key if key != "msgctxt" else None
                if key.startswith("msgstr"):
                    field = ("msgstr", int(idx or 0))
                elif key == "msgid":
                    field = "msgid"
                continue
            if line.startswith('"') and cur is not None and field is not None:
                val = po_unescape(line[1:-1])
                if field == "msgid":
                    cur["msgid"] += val
                elif isinstance(field, tuple):
                    cur["msgstr"][field[1]] = cur["msgstr"].get(field[1], "") + val
    flush()
    return entries


PROP_ESC = {"n": "\n", "t": "\t", "r": "\r", "f": "\f"}


def prop_unescape(s: str) -> str:
    def rep(m):
        g = m.group(1)
        if g.startswith("u") and len(g) == 5:
            try:
                return chr(int(g[1:], 16))
            except ValueError:
                return g
        return PROP_ESC.get(g, g)
    return re.sub(r"\\(u[0-9a-fA-F]{4}|.)", rep, s)


def parse_props(path: str) -> "OrderedDict[str, str]":
    out: "OrderedDict[str, str]" = OrderedDict()
    if not os.path.exists(path):
        return out
    buf = None
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if buf is not None:
                line = buf + line.lstrip()
                buf = None
            else:
                s = line.lstrip()
                if not s or s[0] in "#!":
                    continue
                line = s
            if re.search(r"(?<!\\)(\\\\)*\\$", line):
                buf = line[:-1]
                continue
            m = re.match(r"((?:[^=:\\\s]|\\.)*)\s*[=:]\s*(.*)$", line)
            if not m:
                m = re.match(r"((?:[^=:\\\s]|\\.)+)\s*()$", line)
                if not m:
                    continue
            out[prop_unescape(m.group(1))] = prop_unescape(m.group(2))
    return out


def parse_colon_txt(path: str) -> "OrderedDict[str, str]":
    """OpenTTD / OpenRCT2 format: `STR_XXXX :value` lines, `#` comments."""
    out: "OrderedDict[str, str]" = OrderedDict()
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = re.match(r"^\s*(STR_[A-Za-z0-9_]+)\s*:(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


def parse_ftl_dir(dirpath: str) -> "OrderedDict[str, str]":
    """Veloren Fluent (.ftl): `key = value`, indented continuation lines, `.attr = value`."""
    out: "OrderedDict[str, str]" = OrderedDict()
    for path in sorted(glob.glob(os.path.join(dirpath, "*.ftl"))):
        key, parts = None, []

        def commit():
            if key is not None:
                out[f"{os.path.basename(path)}::{key}"] = " ".join(p for p in parts if p).strip()

        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                m = re.match(r"^\s*(\.?[A-Za-z][\w-]*)\s*=\s*(.*)$", line)
                if m and (not line[:1].isspace() or line.lstrip().startswith(".")):
                    commit()
                    key, parts = m.group(1), [m.group(2)]
                elif key is not None and line[:1].isspace():
                    parts.append(line.strip())
                else:
                    commit()
                    key, parts = None, []
            commit()
    return out


def parse_tr(path: str) -> "OrderedDict[str, str]":
    """Luanti builtin .tr format: `english=translation`."""
    out: "OrderedDict[str, str]" = OrderedDict()
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k] = v
    return out


# ---------------------------------------------------------------- cleaning
ENTITY_RE = re.compile(r"&(amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9a-fA-F]+);")
ENTITY_MAP = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "nbsp": " "}
NUMERIC_CODE = re.compile(r"COMMA|INT|CURRENCY|NUM|FIXED|PERCENT|FLOAT|DATE|YEAR|DAY|VELOCITY|DIST|POWER|SPEED|PRICE|MONEY|FORCE|LENGTH", re.I)
CJK_OR_ALPHA = re.compile(r"[^\W\d_]", re.UNICODE)
IDENT_LIKE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$|^[A-Za-z0-9_]+$")

EXAMPLES = {
    "zh": ["铁剑", "金币", "森林", "勇者", "据点", "能量", "城堡", "商队"],
    "ja": ["鉄", "金貨", "森", "勇者", "拠点", "エネルギー", "城", "隊商"],
    "ru": ["Железо", "Золото", "Лес", "Отряд", "Крепость", "Энергия"],
    "en": ["Iron", "Gold", "Forest", "Alpha", "Tier", "Rare", "Shield", "Crate"],
}


def example_num() -> str:
    r = RNG.random()
    if r < 0.6:
        return str(RNG.randint(1, 99))
    if r < 0.85:
        return str(RNG.randint(100, 9999))
    return f"{RNG.randint(1, 9)}.{RNG.randint(0, 9)}"


def example_word(lang: str) -> str:
    return RNG.choice(EXAMPLES[lang])


def fill_placeholders(s: str, lang: str) -> str:
    # printf-style: %%, %s, %d, %1$s, %.2f, %ld ...
    s = re.sub(r"%%", "\x00PCT\x00", s)
    s = re.sub(r"%(?:\d+\$)?[-+ 0#]*\d*(?:\.\d+)?(?:hh|h|ll|l|z|j|t|L)?[diuxXoeEfFgGcspSn@]",
               lambda m: example_num() if m.group(0)[-1] in "diuxXofeEfFgG" else example_word(lang), s)
    s = s.replace("\x00PCT\x00", "%")
    # brace placeholders: {0} {} {0:.2f} {Name} {{ }} ; uppercase codes {BLACK} {COMMA16}
    def brace(m):
        body = m.group(1)
        if re.fullmatch(r"[A-Z0-9_]+", body):
            return example_num() if NUMERIC_CODE.search(body) else ""
        if re.match(r"^\d*(:.*)?$", body):
            return example_num()
        return example_word(lang)
    s = re.sub(r"\{\{?([^{}]*)\}?\}", brace, s)
    # shell/WML-ish: $1, $name|, ${x}, @1 (luanti)
    s = re.sub(r"\$\{[^}]*\}", lambda m: example_word(lang), s)
    s = re.sub(r"\$\d+", lambda m: example_num(), s)
    s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*\|?", lambda m: example_word(lang), s)
    s = re.sub(r"@\d+", lambda m: example_num(), s)
    return s


def clean_piece(s: str, lang: str):
    s = re.sub(r"\x1b\([^)]*\)|\x1b.", "", s)             # luanti colour escapes
    s = re.sub(r"\[(?:#[0-9a-fA-F]{3,8}|[a-zA-Z_]*)\]", "", s)  # mindustry [accent] [] [#hex]
    s = re.sub(r"<[^>]{0,200}>", "", s)                   # html/pango tags
    s = ENTITY_RE.sub(lambda m: ENTITY_MAP.get(m.group(1), ""), s)
    s = re.sub(r"(?<![A-Za-z0-9&])&(?=[A-Za-z])", "", s)  # &File mnemonic
    s = re.sub(r"(?<![A-Za-z0-9_])_(?=[A-Za-z])", "", s)  # _File mnemonic
    s = fill_placeholders(s, lang)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_entry(s: str, lang: str):
    """Return list of clean lines (a message with newlines yields several)."""
    out = []
    for piece in re.split(r"\n|\\n", s):
        c = clean_piece(piece, lang)
        if not c:
            continue
        if len(c) > MAX_LEN:
            continue
        if not CJK_OR_ALPHA.search(c):
            continue
        if re.search(r"[{}\\<>|=;`~^]|\$|%|@|/\*|://", c):
            continue
        if IDENT_LIKE.match(c) and ("_" in c or "." in c or c.islower()):
            continue
        if re.search(r"\w_\w", c) or c.startswith("?"):  # snake_case / debug identifiers
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------- sources
def globs(pattern: str):
    return sorted(glob.glob(os.path.join(DL, pattern), recursive=True))


def src(name: str, rel: str) -> str:
    return os.path.join(DL, name, "repo", rel)


def pairs_props(name: str, target_rel: str, en_rel: str, lang: str, stats: dict):
    """(raw target value, english value) pairs for properties / colon files."""
    return None


def collect_targets(lang: str):
    """Return list of (source_label, [raw strings]) for the given target language."""
    out = []

    def add_props(label, tgt, en):
        t, e = parse_props(tgt), parse_props(en) if en else {}
        vals = []
        for k, v in t.items():
            if not v or (k in e and e[k] == v):
                continue  # empty or untranslated fallback
            vals.append(v)
        out.append((label, vals))

    def add_colon(label, tgt, en):
        t, e = parse_colon_txt(tgt), parse_colon_txt(en) if en else {}
        vals = [v for k, v in t.items() if v and not (k in e and e[k] == v)]
        out.append((label, vals))

    def add_po(label, paths):
        vals = []
        for p in paths:
            for msgid, strs in parse_po(p):
                for s in strs:
                    if s != msgid:
                        vals.append(s)
        out.append((label, vals))

    def add_ftl(label, tgt_dir, en_dir):
        base = os.path.join(DL, label, "repo", "assets", "voxygen", "i18n")
        t = parse_ftl_dir(os.path.join(base, tgt_dir))
        e = parse_ftl_dir(os.path.join(base, en_dir))
        vals = [v for k, v in t.items() if v and not (k in e and e[k] == v)]
        out.append((label, vals))

    def add_tr(label, path):
        t = parse_tr(path)
        vals = [v for k, v in t.items() if v and v != k]
        out.append((label, vals))

    if lang == "zh":
        add_props("mindustry", src("mindustry", "core/assets/bundles/bundle_zh_CN.properties"),
                  src("mindustry", "core/assets/bundles/bundle.properties"))
        add_colon("openttd", src("openttd", "src/lang/simplified_chinese.txt"), src("openttd", "src/lang/english.txt"))
        add_colon("openrct2", src("openrct2", "data/language/zh-CN.txt"), src("openrct2", "data/language/en-GB.txt"))
        add_po("wesnoth", globs("wesnoth/repo/po/**/zh_CN.po"))
        add_po("luanti", globs("luanti/repo/po/zh_CN/*.po"))
        add_tr("luanti-builtin", src("luanti", "builtin/locale/__builtin.zh_CN.tr"))
        add_po("freeciv", [src("freeciv", "translations/core/zh_CN.po")])
        add_props("unciv", src("unciv", "android/assets/jsons/translations/Simplified_Chinese.properties"),
                  src("unciv", "android/assets/jsons/translations/English.properties"))
        for f in globs("spd/repo/core/src/main/assets/messages/**/*_zh.properties"):
            base = f[: -len("_zh.properties")] + ".properties"
            add_props("spd", f, base)
        add_po("stk", [src("stk", "data/po/zh_CN.po")])
        add_po("0ad", globs("0ad/repo/binaries/data/l10n/zh.engine.po") + globs("0ad/repo/binaries/data/l10n/zh_SG.engine.po"))
        add_ftl("veloren", "zh-Hans", "en")
        add_po("wz2100", [src("wz2100", "po/zh_CN.po")])
        add_po("widelands", globs("widelands/repo/data/i18n/translations/**/zh_CN.po"))
    elif lang == "ja":
        add_props("mindustry", src("mindustry", "core/assets/bundles/bundle_ja.properties"),
                  src("mindustry", "core/assets/bundles/bundle.properties"))
        add_colon("openttd", src("openttd", "src/lang/japanese.txt"), src("openttd", "src/lang/english.txt"))
        add_colon("openrct2", src("openrct2", "data/language/ja-JP.txt"), src("openrct2", "data/language/en-GB.txt"))
        add_po("wesnoth", globs("wesnoth/repo/po/**/ja.po"))
        add_po("luanti", globs("luanti/repo/po/ja/*.po"))
        add_tr("luanti-builtin", src("luanti", "builtin/locale/__builtin.ja.tr"))
        add_po("freeciv", [src("freeciv", "translations/core/ja.po")])
        add_props("unciv", src("unciv", "android/assets/jsons/translations/Japanese.properties"),
                  src("unciv", "android/assets/jsons/translations/English.properties"))
        for f in globs("spd/repo/core/src/main/assets/messages/**/*_ja.properties"):
            add_props("spd", f, f[: -len("_ja.properties")] + ".properties")
        add_po("stk", [src("stk", "data/po/ja.po")])
        add_po("0ad", globs("0ad/repo/binaries/data/l10n/ja.engine.po"))
        add_ftl("veloren", "ja", "en")
        add_po("wz2100", [src("wz2100", "po/ja_JP.po")])
        add_po("widelands", globs("widelands/repo/data/i18n/translations/**/ja.po"))
    elif lang == "ru":
        add_props("mindustry", src("mindustry", "core/assets/bundles/bundle_ru.properties"),
                  src("mindustry", "core/assets/bundles/bundle.properties"))
        add_colon("openttd", src("openttd", "src/lang/russian.txt"), src("openttd", "src/lang/english.txt"))
        add_colon("openrct2", src("openrct2", "data/language/ru-RU.txt"), src("openrct2", "data/language/en-GB.txt"))
        add_po("wesnoth", globs("wesnoth/repo/po/**/ru.po"))
        add_po("luanti", globs("luanti/repo/po/ru/*.po"))
        add_tr("luanti-builtin", src("luanti", "builtin/locale/__builtin.ru.tr"))
        add_po("freeciv", [src("freeciv", "translations/core/ru.po")])
        add_props("unciv", src("unciv", "android/assets/jsons/translations/Russian.properties"),
                  src("unciv", "android/assets/jsons/translations/English.properties"))
        for f in globs("spd/repo/core/src/main/assets/messages/**/*_ru.properties"):
            add_props("spd", f, f[: -len("_ru.properties")] + ".properties")
        add_po("stk", [src("stk", "data/po/ru.po")])
        add_po("0ad", globs("0ad/repo/binaries/data/l10n/ru.engine.po") + globs("0ad/repo/binaries/data/l10n/ru_UA.engine.po"))
        add_ftl("veloren", "ru", "en")
        add_po("wz2100", [src("wz2100", "po/ru.po")])
        add_po("widelands", globs("widelands/repo/data/i18n/translations/**/ru.po"))
    return out


def collect_english():
    """English source strings (msgids / English value files) from every source."""
    out = []
    vals = []
    for p in globs("wesnoth/repo/po/**/*.po") + globs("wesnoth/repo/po/**/*.pot"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("wesnoth", list(vals))); vals = []
    for p in globs("luanti/repo/po/**/*.po") + globs("luanti/repo/po/**/*.pot"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("luanti", list(vals))); vals = []
    for p in globs("freeciv/repo/translations/core/*.po"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("freeciv", list(vals))); vals = []
    for p in globs("stk/repo/data/po/*.po"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("stk", list(vals))); vals = []
    for p in globs("0ad/repo/binaries/data/l10n/*.engine.po"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("0ad", list(vals))); vals = []
    for p in globs("wz2100/repo/po/*.po"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("wz2100", list(vals))); vals = []
    for p in globs("widelands/repo/data/i18n/translations/**/*.po") + globs("widelands/repo/data/i18n/translations/**/*.pot"):
        vals += [m for m, _ in parse_po(p)]
    out.append(("widelands", list(vals))); vals = []
    out.append(("veloren", list(parse_ftl_dir(os.path.join(DL, "veloren", "repo", "assets", "voxygen", "i18n", "en")).values())))
    out.append(("mindustry", list(parse_props(src("mindustry", "core/assets/bundles/bundle.properties")).values())))
    out.append(("openttd", list(parse_colon_txt(src("openttd", "src/lang/english.txt")).values())))
    out.append(("openrct2", list(parse_colon_txt(src("openrct2", "data/language/en-GB.txt")).values())))
    out.append(("unciv", list(parse_props(src("unciv", "android/assets/jsons/translations/English.properties")).values())))
    spd_vals = []
    for f in globs("spd/repo/core/src/main/assets/messages/**/*.properties"):
        if re.search(r"_(zh|zh-hant|ja|ru)\.properties$", f):
            continue
        spd_vals += list(parse_props(f).values())
    out.append(("spd", spd_vals))
    out.append(("luanti-builtin", list(parse_tr(src("luanti", "builtin/locale/__builtin.zh_CN.tr")).keys())))
    return out


def process(label_groups, lang: str):
    seen: "OrderedDict[str, str]" = OrderedDict()   # line -> first source
    per_src = {}
    for label, raws in label_groups:
        kept = 0
        raw_n = 0
        for raw in raws:
            raw_n += 1
            for line in clean_entry(raw, lang):
                if line not in seen:
                    seen[line] = label
                    kept += 1
        per_src.setdefault(label, {"raw": 0, "new_lines": 0})
        per_src[label]["raw"] += raw_n
        per_src[label]["new_lines"] += kept
        log(f"  [{lang}] {label}: raw={raw_n} new_unique_lines={kept}")
    return seen, per_src


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    stats = {"built_at": TS, "files": {}}
    for lang in ("zh", "en", "ru", "ja"):
        log(f"=== building ui_strings_{lang}")
        groups = collect_english() if lang == "en" else collect_targets(lang)
        seen, per_src = process(groups, lang)
        path = os.path.join(OUT, f"ui_strings_{lang}.txt")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for line in seen:
                f.write(line + "\n")
        os.replace(tmp, path)
        log(f"wrote {path}: {len(seen)} lines")
        stats["files"][lang] = {"lines": len(seen), "sources": per_src}
    with open(os.path.join(LOG_DIR, "corpus_ui_build_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
