"""Merge per-game parts -> data/bg/manifest.jsonl (split by game, integrity-checked) + summary stats.

Heldout = ~10% of games, whole games, spread over genres. Clips that fail ffprobe/size checks are deleted and dropped.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import math
import subprocess

import bg_common as C

LG = C.setup_log("bg_build")
HELDOUT = [  # genre-diverse; same game never crosses split
    "valorant", "stardew_valley", "forza_horizon_5", "sid_meiers_civilization_vi", "genshin", "world_of_warcraft",
    "terraria", "cyberpunk2077", "the_sims_4", "hollow_knight", "overwatch", "dark_souls_iii", "euro_truck_simulator_2",
    "league_of_legends", "microsoft_flight_simulator", "ea_fc_24", "honor_of_kings", "starcraft_2", "celeste",
    "world_of_tanks", "pubg_mobile", "wuthering_waves",
]
CAP_FRAC = 0.03


def check(row: dict) -> bool:
    p = C.BG / row["path"]
    try:
        if not p.exists() or p.stat().st_size < 20_000:
            return False
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                            "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(p)],
                           capture_output=True, text=True, timeout=60)
        w, h, n = r.stdout.strip().split(",")
        return int(w) == C.OUT_W and int(h) == C.OUT_H and int(n) == row["n_frames"]
    except Exception:  # noqa: BLE001
        return False


def main():
    rows = []
    for p in sorted(C.PARTS.glob("*.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    LG.info("parts rows: %d", len(rows))
    vfile = C.BG / "_verified.txt"
    verified = set(vfile.read_text().split("\n")) if vfile.exists() else set()
    todo = [r for r in rows if r["path"] not in verified]
    with cf.ThreadPoolExecutor(8) as ex:
        res = dict(zip((r["path"] for r in todo), ex.map(check, todo)))
    ok = [r["path"] in verified or res[r["path"]] for r in rows]
    verified |= {p for p, o in res.items() if o}
    vfile.write_text("\n".join(sorted(verified)))
    bad = [r for r, o in zip(rows, ok) if not o]
    for r in bad:
        LG.warning("dropping broken clip %s", r["path"])
        (C.BG / r["path"]).unlink(missing_ok=True)
    rows = [r for r, o in zip(rows, ok) if o]
    # remove orphans on disk (clips not in any part, e.g. from interrupted games)
    known = {r["path"] for r in rows}
    done_games = {r["game"] for r in rows}
    for f in (C.BG / "clips").rglob("*"):  # games still running (no part yet) are left alone
        if f.is_file() and f.parent.name in done_games and str(f.relative_to(C.BG)) not in known:
            LG.warning("orphan removed %s", f)
            f.unlink()
    by = collections.defaultdict(list)
    for r in rows:
        by[r["game"]].append(r)
    cap = int(CAP_FRAC * len(rows))
    for g, lst in by.items():  # enforce per-game cap
        if len(lst) > cap:
            for r in lst[cap:]:
                (C.BG / r["path"]).unlink(missing_ok=True)
            by[g] = lst[:cap]
    # split is sticky: once a game is in split_assign.json it never changes (training may already use it)
    sfile = C.BG / "split_assign.json"
    assign = json.loads(sfile.read_text()) if sfile.exists() else {}
    for g in by:
        if g not in assign:
            assign[g] = "heldout" if g in HELDOUT else "train"
    sfile.write_text(json.dumps(assign, indent=0, sort_keys=True))
    held = [g for g in by if assign[g] == "heldout"]
    old = [json.loads(l)["game"] for l in (C.BG / "manifest.jsonl").read_text().splitlines()] if (C.BG / "manifest.jsonl").exists() else []
    order = list(dict.fromkeys(g for g in old if g in by))  # existing games keep their position; new ones are appended
    games = order + sorted(g for g in by if g not in order)
    need = math.ceil(0.10 * len(games))
    if len(held) < need:
        LG.warning("heldout %d < ~10%% (%d)", len(held), need)
    for g in games:
        for r in by[g]:
            r["split"] = assign[g]
    out = [r for g in games for r in by[g]]
    keys = ["path", "game", "source", "split", "w", "h", "fps", "n_frames", "t_src", "rec", "rec_dur", "genre"]
    with open(C.BG / "manifest.jsonl.tmp", "w") as f:
        for r in out:
            f.write(json.dumps({k: r[k] for k in keys if k in r}, ensure_ascii=False) + "\n")
    (C.BG / "manifest.jsonl.tmp").replace(C.BG / "manifest.jsonl")
    spans = []
    for g in games:
        ts = [r["t_src"] / max(r["rec_dur"], 1) for r in by[g]]
        spans.append((min(ts), max(ts), len({r["rec"] for r in by[g]})))
    LG.info("games=%d clips=%d heldout_games=%d train_games=%d heldout_clips=%d dropped_broken=%d",
            len(games), len(out), len(held), len(games) - len(held), sum(len(by[g]) for g in held), len(bad))
    LG.info("per-game clips min/med/max=%d/%d/%d", min(map(len, by.values())),
            sorted(map(len, by.values()))[len(by) // 2], max(map(len, by.values())))
    LG.info("recordings per game mean=%.1f; mean t_src coverage (max-min as fraction of rec dur)=%.2f",
            sum(s[2] for s in spans) / len(spans), sum(s[1] - s[0] for s in spans) / len(spans))
    LG.info("by source: %s", dict(collections.Counter(r["source"] for r in out)))


if __name__ == "__main__":
    main()
