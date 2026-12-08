#!/usr/bin/env bash
# Sparse-clone google/fonts and check out selected OFL/Apache families into data/fonts/googlefonts (rerunnable)
set -euo pipefail
ROOT=/home/lishuyu/Codes/yolo-ocr/data
DL=$ROOT/_dl/googlefonts_repo
log(){ echo "[$(date +%T)] $*"; }
if [ ! -d "$DL/.git" ]; then
  log "clone google/fonts (blobless, sparse)"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google/fonts.git "$DL"
fi
cd "$DL"
FAM=(zcoolqingkehuangyou zcoolxiaowei zcoolkuaile mashanzheng longcang liujianmaocao zhimangxing notosanssc notoserifsc notosanstc notosansjp notoserifjp notosanskr lxgwwenkaitc lxgwwenkaimonotc
 pressstart2p vt323 silkscreen pixelifysans dotgothic16 bitcountsingle jersey10 jacquard12 tiny5 handjet sixcaps
 bebasneue oswald anton barlowcondensed barlowsemicondensed robotocondensed robotomono robotoslab ibmplexsansjp ibmplexmono jetbrainsmono firacode sharetechmono
 orbitron rajdhani teko exo2 audiowide russoone russoone ubuntumono ptsans ptsanscaption ptsansnarrow ptserif ptmono playfairdisplay lobster pacifico caveat permanentmarker bangers
 blackopsone saira sairacondensed sairaextracondensed chakrapetch kanit montserrat opensans lato inter archivoblack archivonarrow fjallaone abelone staatliches righteous creepster specialelite cinzel unifrakturcook
 notosans notoserif notosansmono comfortaa nunito quicksand fredoka cuteFont rubik rubikmonoone titanone bungee bungeeinline pirataone ruslanDisplay marckscript neucha jura tektur michroma electrolize aldrich zenkakugothicnew mplus1p mplusrounded1c kosugimaru sawarabigothic sawarabimincho kiwimaru hachimarupop reggaeone yusei magic potta delagothicone rocknrollone dotgothic16 stick trainone
 shipporimincho kleeone yomogi zenmarugothic zenantique mochiypopone)
FAM=("${FAM[@]}")
# lowercase + drop unknown
LIST=()
for f in "${FAM[@]}"; do f=$(echo "$f" | tr 'A-Z' 'a-z'); for lic in ofl apache ufl; do [ -n "$(git ls-tree --name-only HEAD "$lic/$f" 2>/dev/null)" ] && LIST+=("$lic/$f"); done; done
log "families found: ${#LIST[@]}"
git sparse-checkout set --no-cone "${LIST[@]/%//}" >/dev/null 2>&1 || git sparse-checkout set "${LIST[@]}"
git checkout 2>&1 | tail -2 || true
printf '%s\n' "${LIST[@]}" > "$ROOT/_dl/googlefonts_families.txt"
log done; du -sh "$DL"
