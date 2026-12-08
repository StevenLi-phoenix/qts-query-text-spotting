"""YouTube supplement for the background-clip library: games absent from Lumine2.

  python bg_youtube.py run [--workers 3] [--games a,b] [--quota 40]

Per game: search "<query>", pick a long no-commentary gameplay video (exclusion rules below), fetch ~22 short
sections spread over the whole video with `yt-dlp --download-sections` (720p avc1, 1 request set per video),
cut up to 2 one-second clips per section, 1280x720 / 30fps all-intra. Resumable per game (_parts marker).
Run with: uvx yt-dlp must be available; this script shells out to `uvx yt-dlp`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

import bg_common as C

LG = C.setup_log("bg_youtube")
WORK = C.DL / "youtube"
N_SEC, SEC_LEN, CLIP_OFFS = 26, 5, (0.3, 2.7)
# eval-set / banned sources
BAN_IDS = {"J6ZHrNRN6UQ", "iXDnFYu91vY"}
BAN_TITLE = re.compile(r"star\s*wars|opening crawl", re.I)
KAOROU_DUR = (788 - 150, 788 + 150)  # War Thunder: skip anything that could be the evaluation recording

# slug, search query, genre
GAMES = [
    ("war_thunder", "War Thunder gameplay no commentary", "air/vehicle"),
    ("world_of_tanks", "World of Tanks gameplay no commentary", "vehicle"),
    ("world_of_warships", "World of Warships gameplay no commentary", "vehicle"),
    ("microsoft_flight_simulator", "Microsoft Flight Simulator 2020 gameplay no commentary", "air/vehicle"),
    ("ace_combat_7", "Ace Combat 7 gameplay no commentary", "air/vehicle"),
    ("dcs_world", "DCS World gameplay no commentary", "air/vehicle"),
    ("elite_dangerous", "Elite Dangerous gameplay no commentary", "space"),
    ("eve_online", "EVE Online gameplay no commentary", "mmo/space"),
    ("gran_turismo_7", "Gran Turismo 7 gameplay no commentary", "racing"),
    ("assetto_corsa", "Assetto Corsa gameplay no commentary", "racing"),
    ("f1_23", "F1 23 gameplay no commentary", "racing"),
    ("rocket_league", "Rocket League gameplay no commentary", "sports"),
    ("apex_legends", "Apex Legends gameplay no commentary", "shooter"),
    ("fortnite", "Fortnite gameplay no commentary", "shooter"),
    ("halo_infinite", "Halo Infinite gameplay no commentary", "shooter"),
    ("destiny_2", "Destiny 2 gameplay no commentary", "shooter"),
    ("team_fortress_2", "Team Fortress 2 gameplay no commentary", "shooter"),
    ("the_finals", "THE FINALS gameplay no commentary", "shooter"),
    ("helldivers_2", "Helldivers 2 gameplay no commentary", "shooter"),
    ("league_of_legends", "League of Legends gameplay no commentary", "moba"),
    ("dota_2", "Dota 2 gameplay no commentary", "moba"),
    ("mobile_legends", "Mobile Legends gameplay no commentary", "moba/mobile"),
    ("honor_of_kings", "王者荣耀 实况 无解说", "moba/mobile/cn"),
    ("smite", "SMITE gameplay no commentary", "moba"),
    ("final_fantasy_xiv", "Final Fantasy XIV gameplay no commentary", "mmo"),
    ("lost_ark", "Lost Ark gameplay no commentary", "mmo"),
    ("guild_wars_2", "Guild Wars 2 gameplay no commentary", "mmo"),
    ("black_desert_online", "Black Desert Online gameplay no commentary", "mmo"),
    ("old_school_runescape", "Old School RuneScape gameplay no commentary", "mmo/2d"),
    ("new_world", "New World MMO gameplay no commentary", "mmo"),
    ("elder_scrolls_online", "Elder Scrolls Online gameplay no commentary", "mmo"),
    ("ea_fc_24", "EA Sports FC 24 gameplay no commentary", "sports"),
    ("nba_2k24", "NBA 2K24 gameplay no commentary", "sports"),
    ("madden_nfl_24", "Madden NFL 24 gameplay no commentary", "sports"),
    ("football_manager_2024", "Football Manager 2024 gameplay no commentary", "sports/strategy"),
    ("mlb_the_show_24", "MLB The Show 24 gameplay no commentary", "sports"),
    ("starcraft_2", "StarCraft II gameplay no commentary", "strategy"),
    ("age_of_empires_iv", "Age of Empires IV gameplay no commentary", "strategy"),
    ("total_war_warhammer_3", "Total War Warhammer 3 gameplay no commentary", "strategy"),
    ("crusader_kings_3", "Crusader Kings III gameplay no commentary", "strategy"),
    ("cities_skylines", "Cities Skylines gameplay no commentary", "strategy"),
    ("hearts_of_iron_4", "Hearts of Iron IV gameplay no commentary", "strategy"),
    ("factorio", "Factorio gameplay no commentary", "strategy"),
    ("celeste", "Celeste gameplay no commentary", "pixel/2d"),
    ("undertale", "Undertale gameplay no commentary", "pixel/2d"),
    ("cuphead", "Cuphead gameplay no commentary", "2d"),
    ("shovel_knight", "Shovel Knight gameplay no commentary", "pixel/2d"),
    ("noita", "Noita gameplay no commentary", "pixel/2d"),
    ("enter_the_gungeon", "Enter the Gungeon gameplay no commentary", "pixel/2d"),
    ("minecraft", "Minecraft survival gameplay no commentary", "sandbox"),
    ("roblox", "Roblox gameplay no commentary", "sandbox"),
    ("among_us", "Among Us gameplay no commentary", "2d/party"),
    ("slay_the_spire", "Slay the Spire gameplay no commentary", "card/2d"),
    ("balatro", "Balatro gameplay no commentary", "card/2d"),
    ("palworld", "Palworld gameplay no commentary", "survival"),
    ("lethal_company", "Lethal Company gameplay no commentary", "horror"),
    ("dead_by_daylight", "Dead by Daylight gameplay no commentary", "horror"),
    ("pubg_mobile", "PUBG Mobile gameplay no commentary screen recording", "mobile/shooter"),
    ("honkai_star_rail", "Honkai Star Rail gameplay no commentary", "mobile/rpg"),
    ("clash_royale", "Clash Royale gameplay no commentary", "mobile"),
    ("brawl_stars", "Brawl Stars gameplay no commentary", "mobile"),
    ("free_fire", "Free Fire gameplay no commentary", "mobile/shooter"),
    ("call_of_duty_mobile", "Call of Duty Mobile gameplay no commentary", "mobile/shooter"),
    ("arknights", "明日方舟 实况 无解说", "mobile/cn"),
    ("naraka_bladepoint", "永劫无间 实况 无解说", "cn/action"),
    ("eggy_party", "蛋仔派对 实况 无解说", "mobile/cn"),
    ("wuthering_waves", "鸣潮 实况 无解说", "cn/rpg"),
    ("zenless_zone_zero", "绝区零 实况 无解说", "cn/rpg"),
    ("justice_online_mobile", "逆水寒 手游 实况 无解说", "cn/mmo"),
    ("peacekeeper_elite", "和平精英 实况 无解说", "mobile/cn"),
]


def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def ytdlp(*args):
    return ["uvx", "yt-dlp", "--no-warnings", "--no-playlist", *args]


def pick_videos(slug: str, query: str) -> list[dict]:
    r = run(ytdlp("--flat-playlist", "--dump-json", f"ytsearch8:{query}"), 180)
    cands = []
    for ln in r.stdout.splitlines():
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        dur, title = d.get("duration") or 0, d.get("title") or ""
        if d.get("id") in BAN_IDS or BAN_TITLE.search(title):
            continue
        if dur < 900 or dur > 4 * 3600:
            continue
        if slug == "war_thunder" and (KAOROU_DUR[0] <= dur <= KAOROU_DUR[1]):
            continue
        cands.append(d)
    # prefer titles that say no commentary / gameplay
    cands.sort(key=lambda d: -(bool(re.search(r"no commentary|无解说|gameplay|实况|walkthrough", d.get("title", ""), re.I))))
    return cands[:4]


def fetch_sections(vid: dict, wd: Path, rng: random.Random) -> list[tuple[float, Path]]:
    dur = vid["duration"]
    lo, hi = max(20, dur * 0.03), dur * 0.97 - SEC_LEN
    starts = [int(lo + (hi - lo) * (i + rng.uniform(0.1, 0.9)) / N_SEC) for i in range(N_SEC)]
    args = []
    for s in starts:
        args += ["--download-sections", f"*{s}-{s + SEC_LEN}"]
    wd.mkdir(parents=True, exist_ok=True)
    cmd = ytdlp("-f", "136/232/bv*[height<=720][vcodec^=avc1]/bv*[height<=720]", *args, "--ignore-errors", "-o", str(wd / "%(id)s_%(section_start)s.%(ext)s"), f"https://www.youtube.com/watch?v={vid['id']}")
    r = run(cmd, 1800)
    if r.returncode not in (0, 1) or not list(wd.glob("*.mp4")):
        LG.warning("yt-dlp rc=%s %s", r.returncode, r.stderr[-400:].replace("\n", " | "))
    out = []
    for f in sorted(wd.glob("*.mp4")):
        m = re.search(r"_(\d+)(?:\.0+)?\.mp4$", f.name)
        if m:
            out.append((float(m.group(1)), f))
    return out


def probe(f: Path) -> tuple[int, int, float]:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate",
             "-of", "json", str(f)], 30)
    s = json.loads(r.stdout)["streams"][0]
    n, d = s["avg_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(d or 1)


def try_video(slug: str, vid: dict, rng: random.Random) -> list[tuple[float, Path]] | None:
    wd = WORK / slug
    if wd.exists():
        shutil.rmtree(wd)  # own leftovers from an interrupted attempt
    secs = fetch_sections(vid, wd, rng)
    if len(secs) < 6:
        LG.warning("%s %s: only %d sections", slug, vid["id"], len(secs))
        return None
    w, h, _ = probe(secs[0][1])
    if not 1.3 <= w / h <= 2.5:
        LG.warning("%s %s: aspect %dx%d, trying next candidate", slug, vid["id"], w, h)
        return None
    return secs


def process_game(slug: str, query: str, genre: str, quota: int) -> dict:
    t0 = time.time()
    rng = random.Random(slug)
    secs, vid = None, None
    for vid in pick_videos(slug, query):
        LG.info("%s -> %s (%s, %ds) %s", slug, vid["id"], vid.get("title", "")[:70], vid["duration"], genre)
        secs = try_video(slug, vid, rng)
        if secs:
            break
    if not secs:
        raise RuntimeError("no suitable video / sections")
    wd = WORK / slug
    C.reset_game_dir(slug)
    rows, seen_static, rej = [], [], {}
    for t_sec, f in secs:
        try:
            w, h, fps = probe(f)
        except Exception as e:  # noqa: BLE001
            LG.warning("%s probe failed %s", slug, e)
            continue
        if not 1.3 <= w / h <= 2.5:
            rej["aspect"] = rej.get("aspect", 0) + 1
            continue
        # non-16:9 (ultrawide phones, 4:3): center-crop to 16:9 instead of padding with black bars
        vf = "" if abs(w / h - 16 / 9) < 0.03 else ("crop=ih*16/9:ih," if w / h > 16 / 9 else "crop=iw:iw*9/16,")
        pick = 2 if fps > 45 else 1
        for off in CLIP_OFFS:
            out = C.BG / "clips" / slug / f"{vid['id']}_{int((t_sec + off) * 10):06d}.mp4"
            try:
                nf, th = C.encode_clip(None, out, ["-ss", str(off)], pick, extra_vf=vf, src=f)
            except Exception as e:  # noqa: BLE001
                LG.warning("%s clip failed %s", slug, str(e)[:150])
                continue
            if nf < 28:
                rej["short"] = rej.get("short", 0) + 1
                out.unlink(missing_ok=True)
                continue
            st = C.clip_stats(th)
            why = C.reject_reason(st, seen_static)
            if why:
                rej[why] = rej.get(why, 0) + 1
                out.unlink(missing_ok=True)
                continue
            if st["motion"] < 2.0:
                seen_static.append(st["thumb"])
            rows.append({"path": f"clips/{slug}/{out.name}", "game": slug, "source": "youtube", "split": "train",
                         "w": C.OUT_W, "h": C.OUT_H, "fps": C.OUT_FPS, "n_frames": nf,
                         "t_src": round(t_sec + off, 2), "rec": vid["id"], "rec_dur": float(vid["duration"]),
                         "genre": genre})
    if len(rows) < 8:
        raise RuntimeError(f"too few clips ({len(rows)}): {rej}")
    if len(rows) > quota:
        rng.shuffle(rows)
        for r in rows[quota:]:
            (C.BG / r["path"]).unlink(missing_ok=True)
        rows = sorted(rows[:quota], key=lambda r: r["t_src"])
    C.write_part(slug, "youtube", rows)
    # intermediate section files are our own: remove after clips verified
    shutil.rmtree(wd)
    LG.info("DONE %s clips=%d rejected=%s in %.0fs", slug, len(rows), rej, time.time() - t0)
    return {"game": slug, "clips": len(rows)}


def cmd_run(a):
    todo = [g for g in GAMES if (not a.games or g[0] in a.games.split(",")) and not C.part_done(g[0], "youtube")]
    if a.part:
        i, n = map(int, a.part.split("/"))
        todo = todo[i::n]
    LG.info("run: %d todo", len(todo))
    failed = []

    def one(g):
        try:
            return process_game(g[0], g[1], g[2], a.quota)
        except Exception as e:  # noqa: BLE001
            LG.error("GAME FAILED %s: %s", g[0], e)
            failed.append(g[0])
            return {"game": g[0], "clips": 0}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, todo))
    LG.info("finished: ok=%d failed=%s clips=%d", sum(1 for r in res if r["clips"]), failed, sum(r["clips"] for r in res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--games", default="")
    ap.add_argument("--part", default="", help="i/n: take every n-th todo game starting at i")
    ap.add_argument("--quota", type=int, default=40)
    cmd_run(ap.parse_args())
