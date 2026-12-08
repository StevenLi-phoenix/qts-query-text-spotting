"""Build confusable-character group files. Run: python3 -I tools/fetch/confusables_build.py"""
import unicodedata, collections
from pathlib import Path
DL = Path("/home/lishuyu/Codes/yolo-ocr/data/_dl"); OUT = Path("/home/lishuyu/Codes/yolo-ocr/data/corpus")
# 1) SIGHAN Bakeoff 2013 similar-shape sets (via SpellGCN repo): "head,neighbors" -> "head n1 n2 ..." one group per line
rows = set(); n = 0
for name in ("SimilarShape_simplied.txt", "Bakeoff2013_CharacterSet_SimilarShape.txt"):
    p = DL/"c_gh_SpellGCN/data/gcn_graph.ty_xj"/name
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "," not in line or line[0] in " \u3000,": continue
        h, rest = line.split(",", 1); chars = [h] + [c for c in rest.strip() if not c.isspace() and c != h]
        if len(chars) >= 2 and "�" not in "".join(chars): rows.add(" ".join(dict.fromkeys(chars)))
(OUT/"confusables_zh_shape.txt").write_text("\n".join(sorted(rows))+"\n", encoding="utf-8")
print("zh_shape groups", len(rows))
# 2) Latin/digit/symbol + cross-script homoglyphs + kana/kanji lookalikes
hand = ["0 O o Q D", "1 l I | ! i j", "5 S s", "8 B", "2 Z z", "6 b G", "9 g q", "U V u v", "C c G", "E F", "M N W", "n h r", "m rn nn", "w vv W", "d cl", "g q", "a o e", "u v",
  "- _ — – ~", ". , : ;", "' ` ´ \"", "( [ { <", ") ] } >", "/ \\ |", "# H", "$ S 5", "@ a 0", "Il1|", "O0Oo",
  "Ь b 6", "З 3 Э", "Ч 4", "Я R", "И N", "Ш W", "Ц U", "Б 6", "В B 8", "Н H", "Р P", "С C", "Т T", "У y Y", "Х X", "а a", "е e", "о o", "р p", "с c", "х x", "у y", "Ё Е",
  "カ 力", "ロ 口", "エ 工", "ニ 二", "ハ 八", "ト 卜", "タ 夕", "ー 一 ｜ -", "ヘ へ", "リ り", "ペ ぺ", "ベ べ", "ソ ン", "シ ツ", "ノ ① 丿", "チ 千", "サ 廿", "ケ 个", "ヒ 匕", "モ 毛", "ネ 礻", "コ ョ", "ヌ ス", "ク ワ", "ウ ワ", "マ ム", "ぬ め", "る ろ", "わ れ ね", "き さ", "は ほ", "い り", "こ ご"]
groups = collections.OrderedDict((" ".join(h.split()) if " " in h else " ".join(h), None) for h in hand)
tgt = collections.defaultdict(set)
for line in (DL/"c_unicode_confusables/confusables.txt").read_text(encoding="utf-8-sig").splitlines():
    if not line or line.startswith("#"): continue
    p = line.split(";")
    if len(p) < 3: continue
    src = p[0].strip().split(); dst = p[1].strip().split()
    if len(src) != 1 or len(dst) != 1: continue
    s, d = chr(int(src[0], 16)), chr(int(dst[0], 16))
    if d.isascii() and d.isalnum():
        nm = unicodedata.name(s, "")
        if nm.startswith(("CYRILLIC", "GREEK", "FULLWIDTH", "LATIN", "DIGIT", "MATHEMATICAL")) and not nm.startswith("MATHEMATICAL"):
            tgt[d].add(s)
for d in sorted(tgt): groups[" ".join([d] + sorted(tgt[d]))] = None
(OUT/"confusables_latin_misc.txt").write_text("\n".join(groups)+"\n", encoding="utf-8")
print("latin/misc groups", len(groups))
