"""Curate downloaded fonts into data/fonts/<source>/ and write manifest.jsonl (fontTools cmap-measured coverage).
Run: uv run --with fonttools python -I tools/fetch/fonts_curate.py"""
import hashlib, json, os, re, shutil, sys
from pathlib import Path
from fontTools.ttLib import TTFont

ROOT = Path("/home/lishuyu/Codes/yolo-ocr/data"); DL = ROOT/"_dl"; OUT = ROOT/"fonts"
GB1 = set()
for hi in range(0xB0, 0xD8):
    for lo in range(0xA1, 0xFF):
        try: GB1.add(bytes([hi, lo]).decode("gb2312"))
        except UnicodeDecodeError: pass
assert len(GB1) == 3755, len(GB1)
GB1cp = {ord(c) for c in GB1}

# (source, dir, include-regex, exclude-regex, license, url)
S = []
def add(src, d, inc, exc, lic, url): S.append((src, DL/d, re.compile(inc, re.I), re.compile(exc, re.I) if exc else None, lic, url))
add("alibaba_puhuiti", "gh_AlibabaPuHuiTi/font/AlibabaPuHuiTi", r"\.ttf$", None, "Alibaba PuHuiTi Font License (free commercial use)", "https://github.com/hongzhi725/AlibabaPuHuiTi (mirror of https://www.alibabafonts.com/)")
add("alibaba_sans", "gh_AlibabaPuHuiTi/font/AlibabaSans", r"\.ttf$", None, "Alibaba Sans Font License (free commercial use)", "https://github.com/hongzhi725/AlibabaPuHuiTi (mirror of https://www.alibabafonts.com/)")
add("harmonyos_sans", "rel_harmonyos/z", r"HarmonyOS_Sans(_SC|_TC)?_(Thin|Light|Regular|Medium|Bold|Black)\.ttf$|HarmonyOS_Sans_Condensed_(Regular|Bold)\.ttf$", None, "HarmonyOS Sans Fonts License (free commercial use)", "https://developer.harmonyos.com/cn/docs/design/des-guides/font-0000001157868583 (npm harmonyos-sans)")
add("lxgw_wenkai", "rel_lxgw_wenkai_lite/x", r"\.ttf$", None, "OFL-1.1", "https://github.com/lxgw/LxgwWenKai-Lite")
add("lxgw_neoxihei", "rel_lxgw_neoxihei", r"\.ttf$", None, "OFL-1.1", "https://github.com/lxgw/LxgwNeoXiHei")
add("lxgw_neozhisong", "rel_lxgw_neozhisong", r"\.ttf$", None, "OFL-1.1", "https://github.com/lxgw/LxgwNeoZhiSong")
add("smiley_sans", "rel_smiley_sans/x", r"\.(ttf|otf)$", None, "OFL-1.1", "https://github.com/atelier-anchor/smiley-sans")
add("zpix", "rel_zpix", r"\.ttf$", None, "OFL-1.1", "https://github.com/SolidZORO/zpix-pixel-font")
add("sourcehan_sans_sc", "rel_sourcehan_sans_sc/x", r"\.otf$", None, "OFL-1.1", "https://github.com/adobe-fonts/source-han-sans")
add("sourcehan_serif_sc", "rel_sourcehan_serif_sc/x", r"\.otf$", None, "OFL-1.1", "https://github.com/adobe-fonts/source-han-serif")
add("resource_han_rounded", "rel_resource_han_rounded_cn/x", r"\.(ttf|otf)$", None, "OFL-1.1", "https://github.com/CyanoHao/Resource-Han-Rounded")
add("maple_mono_cn", "rel_maple_mono_cn/x", r"\.ttf$", r"italic", "OFL-1.1", "https://github.com/subframe7536/maple-font")
add("gensen_rounded", "rel_gensen_rounded_tc", r"\.(ttf|otf)$", None, "OFL-1.1", "https://github.com/ButTaiwan/gensen-font")
add("genyo_min", "rel_genyo_min_tc", r"\.(ttf|otf)$", None, "OFL-1.1", "https://github.com/ButTaiwan/genyo-font")
add("fusion_pixel", "rel_fusion_pixel_fusion-pixel-font-12px-proportional-ttf", r"\.ttf$", None, "OFL-1.1", "https://github.com/TakWolf/fusion-pixel-font")
add("fusion_pixel", "rel_fusion_pixel_fusion-pixel-font-8px-monospaced-ttf", r"\.ttf$", None, "OFL-1.1", "https://github.com/TakWolf/fusion-pixel-font")
add("cubic11", "rel_cubic11", r"\.ttf$", None, "OFL-1.1", "https://github.com/ACh-K/Cubic-11")
# google fonts: license from first path component
GF = DL/"googlefonts_repo"
for lic_dir, lic in (("ofl", "OFL-1.1"), ("apache", "Apache-2.0"), ("ufl", "UFL-1.0")):
    if (GF/lic_dir).is_dir():
        add("googlefonts_"+lic_dir, f"googlefonts_repo/{lic_dir}", r"\.ttf$", r"/(static)/|italic|-?bolditalic", lic, f"https://github.com/google/fonts/tree/main/{lic_dir}")

def cp_stats(cmap):
    cps = set(cmap)
    cjk = sum(1 for c in cps if 0x4E00 <= c <= 0x9FFF)
    gb = len(cps & GB1cp)/3755
    latin = all(ord(c) in cps for c in "ABCXYZabcxyz0123456789")
    cyr = sum(1 for c in range(0x410, 0x450) if c in cps) >= 60
    kana = sum(1 for c in range(0x3041, 0x3097) if c in cps) >= 80 and sum(1 for c in range(0x30A1, 0x30FB) if c in cps) >= 80
    hang = sum(1 for c in range(0xAC00, 0xD7A4) if c in cps) >= 1000
    return dict(cjk_han=cjk, gb2312_l1_cov=round(gb, 4), latin=latin, cyrillic=cyr, kana=kana, hangul=hang)

def names(f):
    n = f["name"]
    g = lambda i: (n.getDebugName(i) or "").strip()
    fam = g(16) or g(1); sub = g(17) or g(2)
    return fam, sub

CAT = [("pixel", r"pixel|zpix|cubic|silkscreen|press ?start|vt323|dotgothic|bitcount|jersey|jacquard|tiny5|handjet|pixelify|sixcaps"),
       ("brush_hand", r"zhi mang|liu jian|ma shan|long cang|caveat|marker|pacifico|marck|kiwi|yomogi|permanent|neucha"),
       ("rounded", r"round|maru|fredoka|nunito|quicksand|comfortaa|rubik|mochiy|hachimaru"),
       ("serif", r"serif|song|min|playfair|cinzel|pt serif|slab|shippori|zen antique|sawarabi mincho|source han serif|wenkai|kai"),
       ("mono", r"mono|code|vt323|courier|ubuntu mono|share tech|maple"),
       ("display_heavy", r"zcool|black|anton|bungee|bebas|staatliches|righteous|titan|archivo black|russo|bangers|lobster|creepster|reggae|dela|rocknroll|train|stick|smiley|fjalla|audiowide|orbitron|blackops|saira|teko|tektur|michroma|exo|jura|aldrich|electrolize|chakra|rajdhani|unifraktur|pirata|special elite"),
       ("condensed_sans", r"condensed|narrow|oswald|barlow|teko")]
def category(fam, sub, path):
    s = (fam+" "+sub+" "+path).lower()
    for c, rx in CAT:
        if re.search(rx, s): return c
    return "sans"

recs, seen = [], set()
log = open("/home/lishuyu/Codes/yolo-ocr/logs/fonts_curate.log", "w")
def L(*a):
    print(*a); print(*a, file=log); log.flush()
if OUT.exists():
    for p in OUT.iterdir():
        if p.is_dir(): shutil.rmtree(p)
for src, base, inc, exc, lic, url in S:
    if not base.is_dir(): L("MISSING", base); continue
    for p in sorted(base.rglob("*")):
        if not p.is_file(): continue
        rel = "/"+p.relative_to(base).as_posix()
        if not inc.search(rel) or (exc and exc.search(rel)): continue
        try:
            f = TTFont(str(p), lazy=True, fontNumber=0)
            cmap = f.getBestCmap()
            assert cmap and len(cmap) > 20
            fam, sub = names(f); w = f["OS/2"].usWeightClass
            var = "fvar" in f
            st = cp_stats(cmap); f.close()
        except Exception as e:
            L("SKIP-BROKEN", p, repr(e)); continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen: L("SKIP-DUP", p); continue
        seen.add(h)
        sub_dir = p.relative_to(base).parts
        if src.startswith("googlefonts_"): fam_dir = sub_dir[0]; url2 = url+"/"+fam_dir
        else: fam_dir = ""; url2 = url
        dst = OUT/src/fam_dir/p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists(): dst = dst.with_name(f"{dst.stem}-{h[:6]}{dst.suffix}")
        shutil.copy2(p, dst)
        recs.append(dict(path=dst.relative_to(OUT).as_posix(), family=fam, style=sub, weight=w, variable=var,
                         license=lic, source_url=url2, source=src, category=category(fam, sub, rel), size_bytes=dst.stat().st_size, **st))
# split by family (hash order), ~10% files heldout, >=4 Chinese families heldout
fams = {}
for r in recs: fams.setdefault(r["family"].lower(), []).append(r)
key = lambda f: hashlib.sha1(("yolo-ocr-split:"+f).encode()).hexdigest()
isz = lambda rs: max(x["gb2312_l1_cov"] for x in rs) >= 0.95
held = set(); nheld = 0; N = len(recs)
zh = sorted([f for f, rs in fams.items() if isz(rs)], key=key)
# one per distinct source-category to keep heldout style-diverse
seen_cat = set()
for f in zh:
    c = (fams[f][0]["category"])
    if c in seen_cat: continue
    if len([h for h in held if isz(fams[h])]) >= 5: break
    held.add(f); seen_cat.add(c); nheld += len(fams[f])
for f in sorted(fams, key=key):
    if nheld >= 0.10*N: break
    if f in held or len(fams[f]) > 8: continue
    held.add(f); nheld += len(fams[f])
for r in recs: r["split"] = "heldout" if r["family"].lower() in held else "train"
with open(OUT/"manifest.jsonl", "w") as fo:
    for r in sorted(recs, key=lambda r: r["path"]): fo.write(json.dumps(r, ensure_ascii=False)+"\n")
zhn = sum(1 for r in recs if r["gb2312_l1_cov"] >= 0.95)
L(f"total={len(recs)} zh>=95%={zhn} heldout={sum(r['split']=='heldout' for r in recs)} zh_heldout={sum(r['split']=='heldout' and r['gb2312_l1_cov']>=.95 for r in recs)} heldout_zh_families={[f for f in held if isz(fams[f])]}")
