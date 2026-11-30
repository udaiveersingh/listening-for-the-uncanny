"""
Prepare study clips - run whenever songs are added or changed.

1. Scans songs_raw/AI/<Genre>/*.mp3 and songs_raw/Human/<Genre>/*.mp3
2. Updates clips.csv: one row per song with a neutral ID (e.g. hiphop_AI_03.mp3),
   its label, genre, title and source path. Existing rows (and any start_s you
   edited) are kept; new songs are added.
3. Writes a 60-second clip per song into clips/<ID>.mp3 that
     * starts at start_s (default 0 = the first 60 s of the song)
     * has the SAME loudness as every other clip
     * fades in over 1 s and out over 1.5 s
   Clips that already exist are skipped. Use --force to rebuild all
   (do this after changing any start_s).

Needs ffmpeg. With Anaconda:  conda install -c conda-forge ffmpeg
Run:  python prepare_clips.py          (or: python prepare_clips.py --force)
"""

import csv
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "songs_raw")
OUT_DIR = os.path.join(HERE, "clips")
CLIPS_LIST = os.path.join(HERE, "clips.csv")
FIELDS = ["file", "label", "genre", "title", "source", "start_s"]

CLIP_S = 60.0
MIN_S = 55.0          # songs shorter than this (after start_s) are left out
FADE_IN_S = 1.0
FADE_OUT_S = 1.5
LOUDNESS = "I=-16:TP=-1.5:LRA=11"
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".flac", ".ogg")


# Folder names are matched loosely: "Hip Hop", "hip-hop", "HipHop" -> hiphop.
# Add an entry here if AI and Human folders use different names for one genre.
GENRE_ALIASES = {"rock": "rock", "metal": "rock", "rockmetal": "rock"}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def genre_key(folder):
    k = re.sub(r"[^a-z0-9]+", "", folder.lower())
    return GENRE_ALIASES.get(k, k)


def clean_title(name):
    t = os.path.splitext(name)[0]
    t = re.sub(r"\s*-\s*usesuno\.com\s*$", "", t, flags=re.I)   # Suno download suffix
    t = re.sub(r"\s*\(\d+\)\s*$", "", t)                          # "Song (1)" duplicates
    return t.strip()


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    return float(r.stdout.strip())


def scan():
    found = []
    for label_dir in os.listdir(RAW_DIR) if os.path.isdir(RAW_DIR) else []:
        label = {"ai": "AI", "human": "HUMAN"}.get(label_dir.lower())
        if not label:
            continue
        for genre_dir in sorted(os.listdir(os.path.join(RAW_DIR, label_dir))):
            gpath = os.path.join(RAW_DIR, label_dir, genre_dir)
            if not os.path.isdir(gpath):
                continue
            for f in sorted(os.listdir(gpath)):
                if f.lower().endswith(AUDIO_EXT):
                    found.append({"label": label, "genre": genre_key(genre_dir),
                                  "title": clean_title(f),
                                  "source": f"{label_dir}/{genre_dir}/{f}"})
    return found


def update_list(found):
    old = []
    if os.path.exists(CLIPS_LIST):
        with open(CLIPS_LIST, newline="", encoding="utf-8-sig") as f:
            old = [r for r in csv.DictReader(f) if r.get("source")]
    by_source = {r["source"]: r for r in old}
    used = Counter()
    for r in old:
        m = re.search(r"_(\d+)\.mp3$", r["file"])
        key = (r["genre"], r["label"])
        used[key] = max(used[key], int(m.group(1)) if m else 0)

    rows, new = [], 0
    for s in found:
        if s["source"] in by_source:
            rows.append(by_source[s["source"]])
            continue
        key = (s["genre"], s["label"])
        used[key] += 1
        rows.append({**s, "file": f"{s['genre']}_{s['label']}_{used[key]:02d}.mp3", "start_s": "0"})
        new += 1
    removed = [r["source"] for r in old if r["source"] not in {s["source"] for s in found}]
    rows.sort(key=lambda r: (r["genre"], r["label"], r["file"]))
    with open(CLIPS_LIST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows, new, removed


def report(rows):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["genre"]][r["label"]] += 1
    print("\nSongs per genre:")
    print(f"  {'genre':14s} {'AI':>4s} {'HUMAN':>6s}")
    for g in sorted(counts):
        flag = "" if counts[g]["AI"] and counts[g]["HUMAN"] else "   <- needs both AI and HUMAN to be used"
        print(f"  {g:14s} {counts[g]['AI']:4d} {counts[g]['HUMAN']:6d}{flag}")
    titles = Counter((r["genre"], r["label"], r["title"].lower()) for r in rows)
    dups = [k for k, n in titles.items() if n > 1]
    if dups:
        print("\nSame title appears more than once (two versions of one song?):")
        for g, l, t in dups:
            print(f"  {g} / {l} / {t}")
        print("  The session script never gives one participant two songs with the same title.")


def main():
    force = "--force" in sys.argv
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it with:  conda install -c conda-forge ffmpeg")
    found = scan()
    if not found:
        sys.exit("No songs found. Expected songs_raw/AI/<Genre>/*.mp3 and songs_raw/Human/<Genre>/*.mp3")
    rows, new, removed = update_list(found)
    print(f"clips.csv: {len(rows)} songs ({new} new)")
    if removed:
        print("No longer in songs_raw/ (dropped from clips.csv):\n  " + "\n  ".join(removed))

    os.makedirs(OUT_DIR, exist_ok=True)
    problems, made, skipped = [], 0, 0

    # leave out songs that are too short for a full clip
    keep, too_short = [], []
    for r in rows:
        src = os.path.join(RAW_DIR, *r["source"].split("/"))
        try:
            r["_len"] = min(CLIP_S, duration(src) - float(r.get("start_s") or 0))
        except ValueError:
            problems.append(f"could not read (online-only in OneDrive?): {r['source']}")
            continue
        if r["_len"] < MIN_S:
            too_short.append(r)
            old = os.path.join(OUT_DIR, r["file"])
            if os.path.exists(old):
                os.remove(old)
        else:
            keep.append(r)
    if too_short:
        print(f"\nLeft out {len(too_short)} song(s) shorter than {MIN_S:.0f}s:")
        for r in too_short:
            print(f"  {r['_len']:5.1f}s  {r['source']}")
    rows = keep
    with open(CLIPS_LIST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    report(rows)

    print()
    for r in rows:
        dst = os.path.join(OUT_DIR, r["file"])
        if os.path.exists(dst) and not force:
            skipped += 1
            continue
        src = os.path.join(RAW_DIR, *r["source"].split("/"))
        start = float(r.get("start_s") or 0)
        length = r["_len"]
        fade_out_at = max(0.0, length - FADE_OUT_S)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", f"{length:.3f}",
               "-vn", "-i", src,
               "-af", f"loudnorm={LOUDNESS},afade=t=in:d={FADE_IN_S},"
                      f"afade=t=out:st={fade_out_at:.3f}:d={FADE_OUT_S}",
               "-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", dst]
        subprocess.run(cmd, check=True)
        made += 1
        print(f"  made {r['file']:24s} {r['title'][:40]:40s} {length:5.1f}s")

    print(f"\n{made} clips made, {skipped} already existed (use --force to rebuild).")
    if problems:
        print("Check these:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()