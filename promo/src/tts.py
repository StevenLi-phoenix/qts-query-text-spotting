"""Synthesize the narration with edge-tts; raw audio and word timings go to disk before any use.

usage: tts.py LANG [--voice V] [--rate R] [--only a1,b2] [--out work/tts]
Writes OUT/LANG/<id>.mp3, <id>.json (word boundaries in seconds + cache key), OUT/LANG/index.json (durations).
Lines whose text, voice and rate are unchanged are skipped.
"""
import argparse, asyncio, json, logging, subprocess, sys
from pathlib import Path

import edge_tts

sys.path.insert(0, str(Path(__file__).parent))
from script import LINES, VOICE  # noqa: E402

log = logging.getLogger("tts")
ROOT = Path(__file__).resolve().parent.parent


async def synth(text: str, voice: str, rate: str, mp3: Path) -> list[dict]:
    words, audio = [], bytearray()
    com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    async for ch in com.stream():
        if ch["type"] == "audio": audio.extend(ch["data"])
        elif ch["type"] in ("WordBoundary", "SentenceBoundary"):
            words.append({"t": ch["offset"] / 1e7, "d": ch["duration"] / 1e7, "w": ch["text"], "k": ch["type"][0]})
    mp3.write_bytes(bytes(audio))
    return words


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["en", "zh"])
    ap.add_argument("--voice", default=""); ap.add_argument("--rate", default="")
    ap.add_argument("--only", default=""); ap.add_argument("--out", default=str(ROOT / "work" / "tts"))
    a = ap.parse_args()
    voice = a.voice or VOICE[a.lang][0]; rate = a.rate or VOICE[a.lang][1]
    out = Path(a.out) / a.lang; out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    index = {}
    for ln in LINES:
        if only and ln.id not in only: continue
        js, mp3 = out / f"{ln.id}.json", out / f"{ln.id}.mp3"
        key = {"tts": ln.tts(a.lang), "voice": voice, "rate": rate}
        old = json.loads(js.read_text()) if js.exists() else {}
        if old.get("key") == key and mp3.exists():
            index[ln.id] = old["dur"]; continue
        for attempt in range(4):
            try:
                words = asyncio.run(synth(ln.tts(a.lang), voice, rate, mp3)); break
            except Exception as e:  # network hiccups: retry, then fail loudly
                log.warning("%s attempt %d failed: %s", ln.id, attempt + 1, e)
                if attempt == 3: raise
        dur = duration(mp3)
        js.write_text(json.dumps({"key": key, "dur": dur, "words": words}, ensure_ascii=False, indent=1))
        index[ln.id] = dur
        log.info("%s %.2fs %d marks  %s", ln.id, dur, len(words), ln.tts(a.lang)[:40])
    if not only:
        (out / "index.json").write_text(json.dumps(index, indent=1))
    log.info("total narration %.1f s over %d lines", sum(index.values()), len(index))


if __name__ == "__main__":
    main()
