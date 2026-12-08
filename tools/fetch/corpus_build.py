"""Build data/corpus/* from raw downloads in data/_dl/c_*. Run: uv run --with pyarrow python -I tools/fetch/corpus_build.py"""
import bz2, collections, csv, gzip, io, json, random, re, sys
from pathlib import Path
import pyarrow.parquet as pq

DL = Path("/home/lishuyu/Codes/yolo-ocr/data/_dl"); OUT = Path("/home/lishuyu/Codes/yolo-ocr/data/corpus"); OUT.mkdir(parents=True, exist_ok=True)
rnd = random.Random(20260101)
HAN = re.compile(r"[㐀-䶿一-鿿]")
KANA = re.compile(r"[぀-ヿ]")
CYR = re.compile(r"[Ѐ-ӿ]")
WS = re.compile(r"\s+")
def clean(s): return WS.sub(" ", s.replace("​", "").replace("﻿", "")).strip()
def log(*a): print(*a, flush=True)
stats = {}
def write(name, lines, minlen=1, maxlen=64, need=None, cap=None, sample=None):
    seen = set(); out = []
    for s in lines:
        s = clean(s)
        if not (minlen <= len(s) <= maxlen) or s in seen: continue
        if need and not need.search(s): continue
        seen.add(s); out.append(s)
    if sample and len(out) > sample: out = rnd.sample(out, sample)
    if cap and len(out) > cap: out = out[:cap]
    (OUT/name).write_text("\n".join(out)+"\n", encoding="utf-8")
    stats[name] = len(out); log(name, len(out))

def wiki_titles(l):
    with gzip.open(DL/f"c_wiki_titles_{l}"/f"{l}wiki-latest-all-titles-in-ns0.gz", "rt", encoding="utf-8", errors="ignore") as f:
        next(f, None)
        for line in f: yield line.rstrip("\n").replace("_", " ")
def tatoeba(l):
    with bz2.open(DL/f"c_tatoeba_{l}"/f"{l}_sentences.tsv.bz2", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3: yield p[2]
def txt_lines(p, drop_edges=False):
    with open(p, encoding="utf-8", errors="ignore") as f: ls = f.read().split("\n")
    return ls[1:-1] if drop_edges else ls

# ---- Chinese
write("zh_wiki_titles.txt", wiki_titles("zh"), 2, 30, HAN)
dm = []
dm += txt_lines(DL/"c_danmaku_guichu"/"selected_guichu_danmaku.txt")
for n in ("head.txt", "mid.txt"): dm += txt_lines(DL/"c_danmaku_guichu_raw"/n, True)
t = pq.read_table(DL/"c_danmaku_wybxc"/"train-00000-of-00001.parquet", columns=["text"]); dm += t.column("text").to_pylist()
write("zh_danmaku.txt", dm, 2, 60, HAN)
cm = []
with open(DL/"c_weibo_senti"/"weibo_senti_100k.csv", encoding="utf-8-sig", errors="ignore") as f:
    r = csv.reader(f); next(r)
    cm += [row[1] for row in r if len(row) > 1]
for p, keys in (("c_bilibili_chat/train.jsonl", ("instruction", "output")),):
    for line in open(DL/p, encoding="utf-8"):
        d = json.loads(line); cm += [d.get(k, "") for k in keys]
for line in open(DL/"c_bilibili_comments"/"train.jsonl", encoding="utf-8"):
    d = json.loads(line)
    for c in d.get("conversations", []):
        if c.get("from") != "system": cm.append(c.get("value", ""))
cm += list(tatoeba("cmn"))
write("zh_comments_chat.txt", cm, 2, 80, HAN)
# ---- English
write("en_tatoeba.txt", tatoeba("eng"), 2, 100)
write("en_wiki_titles.txt", wiki_titles("en"), 2, 40, re.compile(r"[A-Za-z]"), sample=800000)
# ---- Russian / Japanese
write("ru_tatoeba.txt", tatoeba("rus"), 2, 100, CYR)
write("ru_wiki_titles.txt", wiki_titles("ru"), 2, 40, CYR, sample=200000)
write("ja_tatoeba.txt", tatoeba("jpn"), 2, 80, re.compile(r"[぀-ヿ一-鿿]"))
write("ja_wiki_titles.txt", wiki_titles("ja"), 2, 30, KANA, sample=200000)
# ---- Player-name-style
mc = []
for i in range(6): mc += txt_lines(DL/"c_minecraft_names"/f"part{i}.txt", True)
write("names_minecraft_en.txt", mc, 3, 20, sample=1000000)
sy = []
for f in ("general", "fantasy_male", "fantasy_female", "linux_male", "linux_female"): sy += txt_lines(DL/"c_synth_usernames"/f"{f}.txt")
write("names_synth_en.txt", sy, 2, 24)
write("names_seclists_usernames.txt", txt_lines(DL/"c_seclists_usernames"/"xato-dup.txt"), 2, 24, sample=300000)
zn = []
for line in txt_lines(DL/"c_chinese_names"/"names120w.txt")[3:]:
    p = line.split(",")
    if p and HAN.search(p[0]): zn.append(p[0])
write("names_zh_given.txt", zn, 2, 8, HAN)
# ---- Han character frequency from zhwiki text shard (+ danmaku/comments)
cnt = collections.Counter()
pf = pq.ParquetFile(DL/"c_wikipedia_zh_shard"/"train-00002-of-00006.parquet")
for b in pf.iter_batches(columns=["text"], batch_size=2000):
    for s in b.column("text").to_pylist():
        cnt.update(HAN.findall(s))
nwiki = sum(cnt.values())
for n in ("zh_danmaku.txt", "zh_comments_chat.txt", "zh_wiki_titles.txt"):
    for s in (OUT/n).read_text(encoding="utf-8").split("\n"): cnt.update(HAN.findall(s))
ranked = cnt.most_common()
(OUT/"hanzi_freq.tsv").write_text("".join(f"{c}\t{n}\n" for c, n in ranked), encoding="utf-8")
stats["hanzi_freq.tsv"] = len(ranked); log("hanzi_freq", len(ranked), "wiki han chars", nwiki, "top", "".join(c for c, _ in ranked[:20]))
json.dump(stats, open(OUT/".stats.json", "w"), indent=1)
