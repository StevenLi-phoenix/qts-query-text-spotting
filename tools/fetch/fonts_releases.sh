#!/usr/bin/env bash
# Download font release assets, each into its own dir under data/_dl/rel_<name>; extract with unzip/7z only (never execute). Rerunnable.
set -euo pipefail
DL=/home/lishuyu/Codes/yolo-ocr/data/_dl
log(){ echo "[$(date +%T)] $*"; }
CURL=/usr/bin/curl
get(){ # name url [extract]
  local name=$1 url=$2 d=$DL/rel_$1; mkdir -p "$d"; local f=$d/$(basename "$url")
  if [ ! -s "$f" ]; then log "GET $name $url"; $CURL -fL --retry 3 -m 900 -o "$f.part" "$url" && mv "$f.part" "$f"; fi
  case "$f" in
    *.zip) [ -d "$d/x" ] || unzip -q -o "$f" -d "$d/x";;
    *.7z) [ -d "$d/x" ] || 7z x -y -o"$d/x" "$f" >/dev/null;;
  esac
}
gh(){ echo https://github.com/$1/releases/download/$2/$3; }
get lxgw_wenkai_lite $(gh lxgw/LxgwWenKai-Lite v1.530 lxgw-wenkai-lite-v1.530.zip)
get lxgw_neoxihei $(gh lxgw/LxgwNeoXiHei v1.309 LXGWNeoXiHei.ttf)
get lxgw_neozhisong $(gh lxgw/LxgwNeoZhiSong v1.071 LXGWNeoZhiSong.ttf)
get smiley_sans $(gh atelier-anchor/smiley-sans v2.0.1 smiley-sans-v2.0.1.zip)
get zpix $(gh SolidZORO/zpix-pixel-font $($CURL -s https://api.github.com/repos/SolidZORO/zpix-pixel-font/releases/latest | jq -r .tag_name) zpix.ttf)
get sourcehan_sans_sc $(gh adobe-fonts/source-han-sans 2.005R 09_SourceHanSansSC.zip)
get sourcehan_serif_sc $(gh adobe-fonts/source-han-serif 2.003R 09_SourceHanSerifSC.zip)
get resource_han_rounded_cn $(gh CyanoHao/Resource-Han-Rounded v0.990 RHR-CN-0.990.7z)
get maple_mono_cn $(gh subframe7536/maple-font v7.9 MapleMono-CN.zip)
get gensen_rounded_tc $(gh ButTaiwan/gensen-font v2.100 GenSenRounded2TC-otf.zip)
get genyo_min_tc $(gh ButTaiwan/genyo-font v2.100 GenYoMin2TC-otf.zip)
# fusion pixel: pick asset names from API
for a in $($CURL -s https://api.github.com/repos/TakWolf/fusion-pixel-font/releases/latest | jq -r '.assets[].name' | grep -E '^fusion-pixel-font-(12px-proportional|8px-monospaced)-ttf-v'); do
  get fusion_pixel_${a%-v20*} $(gh TakWolf/fusion-pixel-font $($CURL -s https://api.github.com/repos/TakWolf/fusion-pixel-font/releases/latest | jq -r .tag_name) "$a")
done
# Cubic 11
for u in $($CURL -s https://api.github.com/repos/ACh-K/Cubic-11/releases | jq -r '.[0].assets[]?.browser_download_url' | head -3); do get cubic11 "$u"; done
# HarmonyOS Sans via npm tarball
mkdir -p $DL/rel_harmonyos; if [ ! -d $DL/rel_harmonyos/x ]; then
  T=$($CURL -s https://registry.npmjs.org/harmonyos-sans/latest | jq -r .dist.tarball); log "npm $T"; $CURL -fL -o $DL/rel_harmonyos/pkg.tgz "$T"; mkdir -p $DL/rel_harmonyos/x; tar xzf $DL/rel_harmonyos/pkg.tgz -C $DL/rel_harmonyos/x; fi
log done
