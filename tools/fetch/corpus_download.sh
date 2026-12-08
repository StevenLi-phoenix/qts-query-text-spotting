#!/usr/bin/env bash
# Download raw corpus sources, each into its own dir data/_dl/c_<name>. Untrusted data: nothing is executed. Rerunnable.
set -euo pipefail
DL=/home/lishuyu/Codes/yolo-ocr/data/_dl; CURL=/usr/bin/curl
log(){ echo "[$(date +%T)] $*"; }
get(){ local name=$1 url=$2 out=${3:-$(basename "$2")}; local d=$DL/c_$name; mkdir -p "$d"
  if [ ! -s "$d/$out" ]; then log "GET $name <- $url"; $CURL -fL --retry 3 -m 1800 -o "$d/$out.part" "$url" && mv "$d/$out.part" "$d/$out"; else log "have $name/$out"; fi; }
chunk(){ local name=$1 url=$2 out=$3 start=$4 len=$5; local d=$DL/c_$name; mkdir -p "$d"
  if [ ! -s "$d/$out" ]; then log "RANGE $name $start+$len"; $CURL -fL --retry 3 -m 900 -r "$start-$((start+len-1))" -o "$d/$out.part" "$url" && mv "$d/$out.part" "$d/$out"; fi; }
for l in zh en ru ja; do get wiki_titles_$l https://dumps.wikimedia.org/${l}wiki/latest/${l}wiki-latest-all-titles-in-ns0.gz; done
for l in eng rus jpn cmn; do get tatoeba_$l https://downloads.tatoeba.org/exports/per_language/$l/${l}_sentences.tsv.bz2; done
HF=https://huggingface.co/datasets
get danmaku_guichu $HF/WUJUNCHAO/Danmaku/resolve/main/selected_guichu_danmaku.txt
chunk danmaku_guichu_raw $HF/WUJUNCHAO/Danmaku/resolve/main/guichuBullet-screenText.txt head.txt 0 120000000
chunk danmaku_guichu_raw $HF/WUJUNCHAO/Danmaku/resolve/main/guichuBullet-screenText.txt mid.txt 300000000 120000000
get danmaku_wybxc $HF/wybxc/danmaku/resolve/main/data/train-00000-of-00001.parquet
get weibo_senti $HF/dirtycomputer/weibo_senti_100k/resolve/main/weibo_senti_100k.csv
get bilibili_comments $HF/theblackcat102/bilibili_comments_sharegpt/resolve/main/train.jsonl
get bilibili_chat $HF/helloollel/chat_dataset_bilibili/resolve/main/train.jsonl
get lccc_slim $HF/lorinma/Slim-LCCC-zh/resolve/main/LCCC_sharegpt_10K.jsonl || log "WARN lccc failed"
get wikipedia_zh_shard $HF/wikimedia/wikipedia/resolve/main/20231101.zh/train-00002-of-00006.parquet
for i in 0 1 2 3 4 5; do chunk minecraft_names $HF/mudkipdev/minecraft-usernames/resolve/main/usernames.txt part$i.txt $((i*110000000)) 12000000; done
for f in general fantasy_male fantasy_female linux_male linux_female; do get synth_usernames $HF/SicariusSicariiStuff/Synth_Usernames/resolve/main/$f.txt; done
get seclists_usernames https://raw.githubusercontent.com/danielmiessler/SecLists/master/Usernames/xato-net-10-million-usernames-dup.txt xato-dup.txt
get chinese_names https://raw.githubusercontent.com/wainshine/Chinese-Names-Corpus/master/Chinese_Names_Corpus/Chinese_Names_Corpus_Gender%EF%BC%88120W%EF%BC%89.txt names120w.txt
get unicode_confusables https://www.unicode.org/Public/security/latest/confusables.txt
log done
