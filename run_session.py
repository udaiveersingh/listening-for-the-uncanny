"""
HTI study - session runner
==========================
Plays the music clips, records Gazepoint pupil/gaze data, and logs every
mouse click (left = AI, right = HUMAN) plus the post-clip ratings.

Everything is stamped with the laptop clock (Unix time in milliseconds),
the same clock the MAXREFDES280 PPG software uses, so all files line up
afterwards without any manual matching.

Before running:
  1. Gazepoint Control is open and calibrated (eyes visible, green dot).
  2. The PPG band is connected in the MAXREFDES280 software, Start is pressed
     and File Log is running.
  3. Songs are prepared with prepare_clips.py (clips/ folder) and listed in clips.csv.

Run:   python run_session.py
Abort: press ESC at any time (everything recorded so far is kept).
"""

import collections
import csv
import datetime as dt
import os
import random
import re
import socket
import sys
import threading
import time

import pygame

# ----------------------------------------------------------------- settings
HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(HERE, "clips")
CLIPS_LIST = os.path.join(HERE, "clips.csv")
DATA_DIR = os.path.join(HERE, "data")

GAZEPOINT_HOST = os.environ.get("GP_HOST", "127.0.0.1")
GAZEPOINT_PORT = int(os.environ.get("GP_PORT", "4242"))

START_BASELINE_S = 10      # quiet rest before the first clip
REST_BETWEEN_S = 20        # quiet rest before every other clip
CLIP_MAX_S = 60            # safety cap; clips made by prepare_clips.py are already 60 s
FADE_OUT_MS = 1500         # gentle fade if the cap is hit (a hard cut startles people)
SHUFFLE_CLIPS = True       # random order per participant (seeded by participant ID)
N_GENRES = 2               # genres per participant (rotated so all genres get used evenly)
PER_GENRE = 2              # songs per genre per label -> 2 genres x (2 AI + 2 human) = 8 songs

# Tracking checks before each song (pauses the session until the participant is back in place)
CHECK_WINDOW_S = 4         # look at the last N seconds of the rest
MIN_VALID = 0.70           # at least 70% of samples with both pupils found
MAX_DIST_CHANGE_M = 0.10   # head may move at most 10 cm closer/further than at the start
BACK_IN_PLACE_S = 3        # must be good this long before the session continues

# Folder where the MAXREFDES280 software saves its File Log (the folder you pick
# when you turn File Log on). If set, the PPG files from this session are copied
# into data/<ID>/ppg/ automatically. Leave "" to copy them by hand.
PPG_LOG_DIR = r""

BG = (90, 90, 90)          # one constant grey for EVERY screen (pupils react to light)
FG = (150, 150, 150)       # dim text so screen brightness barely changes
FULLSCREEN = os.environ.get("WINDOWED") != "1"
PARTICIPANT_SCREEN = None  # None = ask at start when 2+ screens are connected; or a number (0, 1, ...)

# Gazepoint Open Gaze API data streams to switch on
GP_STREAMS = [
    "ENABLE_SEND_TIME", "ENABLE_SEND_TIME_TICK", "ENABLE_SEND_COUNTER",
    "ENABLE_SEND_PUPILMM", "ENABLE_SEND_PUPIL_LEFT", "ENABLE_SEND_PUPIL_RIGHT",
    "ENABLE_SEND_BLINK", "ENABLE_SEND_POG_BEST", "ENABLE_SEND_POG_FIX",
    "ENABLE_SEND_EYE_LEFT", "ENABLE_SEND_EYE_RIGHT",
]


def now_ms():
    return time.time() * 1000.0


def local_str(ms):
    return dt.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


# ------------------------------------------------------------ gaze recorder
class GazeRecorder(threading.Thread):
    """Reads the Gazepoint data stream and writes every sample to gaze.csv."""

    ATTR = re.compile(r'(\w+)="([^"]*)"')

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.stop_flag = threading.Event()
        self.samples = 0
        self.valid_pupil = 0
        self.error = None
        self.sock = None
        self.recent = collections.deque(maxlen=60 * 30)   # (time_s, both_valid, distance_m)
        self.ref_dist = None

    def connect(self):
        self.sock = socket.create_connection((GAZEPOINT_HOST, GAZEPOINT_PORT), timeout=5)
        cmds = "".join(f'<SET ID="{s}" STATE="1" />\r\n' for s in GP_STREAMS)
        cmds += '<SET ID="ENABLE_SEND_DATA" STATE="1" />\r\n'
        self.sock.sendall(cmds.encode())
        self.sock.settimeout(1.0)

    def run(self):
        buf = ""
        writer = None
        fields = None
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            while not self.stop_flag.is_set():
                try:
                    chunk = self.sock.recv(65536)
                except socket.timeout:
                    continue
                except OSError as e:
                    self.error = str(e)
                    break
                if not chunk:
                    self.error = "Gazepoint closed the connection"
                    break
                t = now_ms()  # laptop time this chunk arrived
                buf += chunk.decode(errors="ignore")
                while "\r\n" in buf:
                    line, buf = buf.split("\r\n", 1)
                    if not line.startswith("<REC"):
                        continue
                    row = dict(self.ATTR.findall(line))
                    if writer is None:
                        fields = ["host_time_ms", "host_time_local"] + list(row.keys())
                        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                        writer.writeheader()
                    row["host_time_ms"] = f"{t:.1f}"
                    row["host_time_local"] = local_str(t)
                    writer.writerow(row)
                    self.samples += 1
                    ok = row.get("LPMMV") == "1" and row.get("RPMMV") == "1"
                    zs = [float(row[k]) for k in ("LEYEZ", "REYEZ")
                          if row.get(k) and float(row[k]) > 0.2]
                    self.recent.append((t / 1000, ok, sum(zs) / len(zs) if zs else None))
                    if row.get("LPMMV") == "1" or row.get("RPMMV") == "1":
                        self.valid_pupil += 1
                f.flush()
        try:
            self.sock.close()
        except OSError:
            pass

    def quality(self, seconds):
        """(fraction valid, median eye distance in m) over the last `seconds`."""
        cutoff = time.time() - seconds
        pts = [p for p in list(self.recent) if p[0] >= cutoff]
        if not pts:
            return 0.0, None
        zs = sorted(p[2] for p in pts if p[2])
        return sum(p[1] for p in pts) / len(pts), (zs[len(zs) // 2] if zs else None)

    def is_good(self, seconds):
        valid, dist = self.quality(seconds)
        if valid < MIN_VALID:
            return False, valid, dist
        if self.ref_dist and dist and abs(dist - self.ref_dist) > MAX_DIST_CHANGE_M:
            return False, valid, dist
        return True, valid, dist

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=3)


# ------------------------------------------------------------ event logger
class EventLog:
    FIELDS = ["host_time_ms", "host_time_local", "event", "trial", "file",
              "true_label", "genre", "value"]

    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()

    def log(self, event, trial="", clip=None, value=""):
        t = now_ms()
        clip = clip or {}
        self.w.writerow({
            "host_time_ms": f"{t:.1f}", "host_time_local": local_str(t),
            "event": event, "trial": trial, "file": clip.get("file", ""),
            "true_label": clip.get("label", ""), "genre": clip.get("genre", ""),
            "value": value,
        })
        self.f.flush()

    def close(self):
        self.f.close()


# ------------------------------------------------------------ helpers
class Abort(Exception):
    pass


def load_clips():
    if not os.path.exists(CLIPS_LIST):
        sys.exit(f"Missing {CLIPS_LIST}. Run prepare_clips.py first.")
    with open(CLIPS_LIST, newline="", encoding="utf-8-sig") as f:
        clips = [r for r in csv.DictReader(f) if r.get("file", "").strip()]
    for c in clips:
        c["label"] = c["label"].strip().upper()
        c.setdefault("title", c["file"])
    missing = [c["file"] for c in clips if not os.path.exists(os.path.join(CLIPS_DIR, c["file"]))]
    if missing:
        sys.exit("These are in clips.csv but not in clips/ - run prepare_clips.py:\n  " + "\n  ".join(missing))
    bad = [c["file"] for c in clips if c["label"] not in ("AI", "HUMAN")]
    if bad:
        sys.exit("label must be AI or HUMAN for:\n  " + "\n  ".join(bad))
    return clips


def past_play_counts():
    """How often each clip was already played to earlier participants."""
    counts = {}
    if not os.path.isdir(DATA_DIR):
        return counts
    for d in os.listdir(DATA_DIR):
        p = os.path.join(DATA_DIR, d, "clip_order.csv")
        if "_attempt" in d or not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                counts[r["file"]] = counts.get(r["file"], 0) + 1
    return counts


def choose_clips(clips, pid):
    """N_GENRES genres, each with PER_GENRE AI + PER_GENRE HUMAN clips.
    Prefers genres and clips heard least so far; never two songs with the same title."""
    rng = random.Random(pid)
    counts = past_play_counts()
    genres = sorted({c["genre"] for c in clips})
    eligible, skipped = [], []
    for g in genres:
        n_ai = len([c for c in clips if c["genre"] == g and c["label"] == "AI"])
        n_hu = len([c for c in clips if c["genre"] == g and c["label"] == "HUMAN"])
        if n_ai >= PER_GENRE and n_hu >= PER_GENRE:
            eligible.append(g)
        else:
            skipped.append(f"{g} ({n_ai} AI, {n_hu} HUMAN)")
    genre_use = {g: sum(counts.get(c["file"], 0) for c in clips if c["genre"] == g) for g in eligible}
    rng.shuffle(eligible)
    eligible.sort(key=lambda g: genre_use[g])
    picked_genres = eligible[:N_GENRES]
    chosen = []
    for g in picked_genres:
        for label in ("AI", "HUMAN"):
            pool = [c for c in clips if c["genre"] == g and c["label"] == label]
            rng.shuffle(pool)
            pool.sort(key=lambda c: counts.get(c["file"], 0))
            titles, n = set(), 0
            for c in pool:
                if n >= PER_GENRE:
                    break
                if c["title"].lower() not in titles:
                    chosen.append(c)
                    titles.add(c["title"].lower())
                    n += 1
    print("Genres for this participant: " + ", ".join(picked_genres))
    if skipped:
        print("Not enough songs (skipped): " + ", ".join(skipped))
    if SHUFFLE_CLIPS:
        rng.shuffle(chosen)
    return chosen


def preflight_gaze(rec, seconds=5):
    print(f"Checking eye tracker for {seconds} s - participant sits in final position, looks at the screen centre...")
    s0, v0 = rec.samples, rec.valid_pupil
    time.sleep(seconds)
    n, v = rec.samples - s0, rec.valid_pupil - v0
    rate = n / seconds
    pct = 100 * v / n if n else 0
    _, dist = rec.quality(seconds)
    rec.ref_dist = dist
    print(f"  {rate:.0f} samples/s, pupil valid {pct:.0f}%, eye distance "
          + (f"{dist * 100:.0f} cm (kept as the reference position)" if dist else "unknown"))
    if rate < 40:
        print("  WARNING: very few samples. Is Gazepoint Control running and the camera found?")
    elif pct < 80:
        print("  WARNING: pupil often lost. Re-seat the participant / recalibrate.")
    return rate, pct


def pick_screen():
    """With an extended display, put the session on the participant's monitor
    and keep the laptop screen free for Gazepoint Control."""
    pygame.display.init()
    sizes = pygame.display.get_desktop_sizes()
    if PARTICIPANT_SCREEN is not None:
        return PARTICIPANT_SCREEN
    if len(sizes) < 2:
        print("One screen found - the session will use it.")
        return 0
    print("\nScreens found (Windows 'Extend' mode):")
    for i, (w, h) in enumerate(sizes):
        print(f"  {i}: {w} x {h}" + ("  (main display)" if i == 0 else ""))
    while True:
        a = input("Which screen does the PARTICIPANT look at? ").strip()
        if a.isdigit() and int(a) < len(sizes):
            return int(a)


class Screen:
    def __init__(self, display=0):
        pygame.init()
        pygame.mixer.init()
        flags = pygame.FULLSCREEN if FULLSCREEN else 0
        size = (0, 0) if FULLSCREEN else (1000, 600)
        if FULLSCREEN:
            size = pygame.display.get_desktop_sizes()[display]
        self.s = pygame.display.set_mode(size, flags, display=display)
        pygame.display.set_caption("HTI session")
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)   # keep the mouse inside the session window, so no click is lost
        self.font = pygame.font.SysFont(None, 40)
        self.small = pygame.font.SysFont(None, 28)

    def show(self, lines=(), cross=False):
        self.s.fill(BG)
        w, h = self.s.get_size()
        if cross:
            pygame.draw.line(self.s, FG, (w // 2 - 15, h // 2), (w // 2 + 15, h // 2), 3)
            pygame.draw.line(self.s, FG, (w // 2, h // 2 - 15), (w // 2, h // 2 + 15), 3)
        y = h // 2 - 30 * len(lines) + (80 if cross else 0)
        for ln in lines:
            img = self.font.render(ln, True, FG)
            self.s.blit(img, img.get_rect(center=(w // 2, y)))
            y += 60
        pygame.display.flip()

    @staticmethod
    def check_abort(ev):
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            raise Abort()
        if ev.type == pygame.QUIT:
            raise Abort()


def wait_key(keys):
    """Wait for one of the given pygame keys; return it."""
    while True:
        for ev in pygame.event.get():
            Screen.check_abort(ev)
            if ev.type == pygame.KEYDOWN and ev.key in keys:
                return ev.key
        time.sleep(0.005)


def check_position(screen, log, rec, trial):
    """If tracking is poor, pause and show a live position guide until it is good again."""
    good, valid, dist = rec.is_good(CHECK_WINDOW_S)
    if good:
        return
    log.log("tracking_pause_start", trial,
            value=f"valid={valid:.0%}; dist={dist and round(dist * 100)}cm; ref={rec.ref_dist and round(rec.ref_dist * 100)}cm")
    print(f"  PAUSED before trial {trial}: pupil valid {valid:.0%}, distance "
          f"{dist and round(dist * 100)} cm (start {rec.ref_dist and round(rec.ref_dist * 100)} cm). "
          "Help the participant back into position; C = continue anyway.")
    good_since = None
    while True:
        for ev in pygame.event.get():
            Screen.check_abort(ev)
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_c:
                log.log("tracking_pause_end", trial, value="continued by experimenter")
                return
        good, valid, dist = rec.is_good(1.0)
        good_since = (good_since or time.time()) if good else None
        if good_since and time.time() - good_since >= BACK_IN_PLACE_S:
            log.log("tracking_pause_end", trial, value="back in position")
            return
        draw_position_guide(screen, valid, dist, rec.ref_dist)
        time.sleep(0.05)


def draw_position_guide(screen, valid, dist, ref):
    s = screen.s
    s.fill(BG)
    w, h = s.get_size()
    lines = ["Short pause - please sit as you did at the start",
             "and look at the centre of the screen."]
    if valid < MIN_VALID:
        lines.append("Your eyes are not visible to the tracker.")
    for i, ln in enumerate(lines):
        img = screen.font.render(ln, True, FG)
        s.blit(img, img.get_rect(center=(w // 2, h // 2 - 120 + i * 50)))
    bx, by, bw = w // 2 - 250, h // 2 + 60, 500
    pygame.draw.rect(s, FG, (bx, by, bw, 6))
    pygame.draw.rect(s, (110, 150, 110), (bx + bw // 2 - 50, by - 4, 100, 14))   # target zone
    for txt, x in (("closer", bx - 60), ("further", bx + bw + 60)):
        img = screen.small.render(txt, True, FG)
        s.blit(img, img.get_rect(center=(x, by + 3)))
    if dist and ref:
        off = max(-1, min(1, (dist - ref) / (MAX_DIST_CHANGE_M * 3)))
        ok = abs(dist - ref) <= MAX_DIST_CHANGE_M and valid >= MIN_VALID
        pygame.draw.circle(s, (60, 170, 60) if ok else (190, 70, 60), (int(bx + bw / 2 + off * bw / 2), by + 3), 14)
    pygame.display.flip()


def rest(screen, log, seconds, trial, label):
    screen.show(["Relax and keep looking here"], cross=True)
    log.log(f"{label}_start", trial)
    end = time.time() + seconds
    while time.time() < end:
        for ev in pygame.event.get():
            Screen.check_abort(ev)
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                log.log("click_during_rest", trial, value="AI" if ev.button == 1 else "HUMAN")
        time.sleep(0.005)
    log.log(f"{label}_end", trial)


def play_clip(screen, log, clip, trial, rec=None):
    pygame.mixer.music.load(os.path.join(CLIPS_DIR, clip["file"]))
    screen.show([], cross=True)
    pygame.event.clear()
    pygame.mixer.music.play()
    log.log("clip_start", trial, clip)
    t0 = time.time()
    clicks = 0
    fading = False
    while pygame.mixer.music.get_busy():
        if CLIP_MAX_S and not fading and time.time() - t0 >= CLIP_MAX_S - FADE_OUT_MS / 1000:
            pygame.mixer.music.fadeout(FADE_OUT_MS)
            fading = True
        for ev in pygame.event.get():
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                pygame.mixer.music.stop()
            Screen.check_abort(ev)
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                which = "AI" if ev.button == 1 else "HUMAN"
                log.log("click", trial, clip, which)
                clicks += 1
        time.sleep(0.002)
    dur = time.time() - t0
    q = ""
    if rec:
        valid, dist = rec.quality(dur)
        moved = abs(dist - rec.ref_dist) * 100 if dist and rec.ref_dist else float("nan")
        q = f"; pupil_valid={valid:.0%}; moved_cm={moved:.0f}"
        flag = "   <- poor tracking" if valid < MIN_VALID or moved > MAX_DIST_CHANGE_M * 100 else ""
        print(f"      tracking during song: pupil valid {valid:.0%}, moved {moved:.0f} cm{flag}")
    log.log("clip_end", trial, clip, f"{dur:.2f}s{q}")
    return clicks


def ask_ratings(screen, log, clip, trial):
    screen.show(["Overall, was this song AI or human?", "Press A = AI    H = Human"])
    k = wait_key([pygame.K_a, pygame.K_h])
    log.log("judgement", trial, clip, "AI" if k == pygame.K_a else "HUMAN")
    screen.show(["How confident are you?", "1 = guessing   ...   5 = certain"])
    nums = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5,
            pygame.K_KP1, pygame.K_KP2, pygame.K_KP3, pygame.K_KP4, pygame.K_KP5]
    k = wait_key(nums)
    log.log("confidence", trial, clip, str(nums.index(k) % 5 + 1))


# ------------------------------------------------------------ main
def main():
    clips = load_clips()
    pid = input("Participant ID (e.g. P01): ").strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", pid):
        sys.exit("Use only letters, numbers, - or _ (e.g. P01). No names.")
    out = os.path.join(DATA_DIR, pid)
    attempt = 1
    if os.path.exists(out) and os.listdir(out):
        print(f"\n{pid} already has a recorded session.")
        ans = input("Type REDO to keep the old one as an archive and record again, "
                    "or press Enter to quit: ").strip().upper()
        if ans != "REDO":
            sys.exit("Nothing changed.")
        n = 1
        while os.path.exists(f"{out}_attempt{n}"):
            n += 1
        os.rename(out, f"{out}_attempt{n}")
        attempt = n + 1
        print(f"Old session moved to {pid}_attempt{n}. Recording attempt {attempt}.")
    os.makedirs(os.path.join(out, "ppg"), exist_ok=True)

    order = choose_clips(clips, pid)
    if not order:
        sys.exit("No genre has both AI and HUMAN clips yet - nothing to play.")
    with open(os.path.join(out, "clip_order.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["trial", "file", "label", "genre", "title", "source"])
        w.writeheader()
        for i, c in enumerate(order, 1):
            w.writerow({"trial": i, "file": c["file"], "label": c["label"], "genre": c.get("genre", ""),
                        "title": c.get("title", ""), "source": c.get("source", "")})
    mins = (START_BASELINE_S + len(order) * (REST_BETWEEN_S + (CLIP_MAX_S or 60) + 10)) / 60
    print(f"{len(order)} songs selected for {pid} (about {mins:.0f} min).")

    print("\nChecklist - confirm each before continuing:")
    print("  [ ] PPG band on wrist, MAXREFDES280 software connected, Start pressed, File Log ON")
    print("  [ ] Gazepoint sits under the PARTICIPANT's monitor; in Gazepoint Control 'Select Screen' = that monitor")
    print("  [ ] Gazepoint Control open, participant calibrated, eyes visible")
    print("  [ ] Headphones on, volume set, phone silent")
    input("Press Enter when all are done...")

    display = pick_screen()
    rec = GazeRecorder(os.path.join(out, "gaze.csv"))
    try:
        rec.connect()
    except OSError as e:
        sys.exit(f"Could not reach Gazepoint Control on port {GAZEPOINT_PORT}: {e}")
    rec.start()
    while True:
        rate, pct = preflight_gaze(rec)
        ans = input("Enter = continue,  R = check again,  Q = quit: ").strip().lower()
        if ans == "q":
            rec.stop()
            sys.exit("Stopped before the session started.")
        if ans != "r":
            break

    log = EventLog(os.path.join(out, "events.csv"))
    log.log("session_start", value=f"participant={pid}; attempt={attempt}; "
                                   f"gaze_rate={rate:.0f}; pupil_valid={pct:.0f}%")
    session_start_ms = now_ms()
    print("\nInstructions are now on the participant's screen.")
    print("Nothing plays until SPACE is pressed. ESC aborts at any time.")

    screen = Screen(display)
    try:
        screen.show(["You will hear several songs.",
                     "While listening: LEFT click = sounds AI,  RIGHT click = sounds human.",
                     "Click whenever you feel it, as often as you like.",
                     "Keep your eyes on the cross and stay still.",
                     "Press SPACE to begin."])
        wait_key([pygame.K_SPACE])
        for i, clip in enumerate(order, 1):
            rest(screen, log, START_BASELINE_S if i == 1 else REST_BETWEEN_S, i,
                 "baseline" if i == 1 else "rest")
            check_position(screen, log, rec, i)
            n = play_clip(screen, log, clip, i, rec)
            print(f"  trial {i}/{len(order)}: {clip['file']}  clicks={n}")
            ask_ratings(screen, log, clip, i)
        screen.show(["Done - thank you!"])
        log.log("session_end")
        time.sleep(2)
    except Abort:
        pygame.mixer.music.stop()
        log.log("session_aborted")
        print("Session aborted with ESC - data so far is saved.")
    finally:
        pygame.quit()
        rec.stop()
        log.close()

    print(f"\nSaved to {out}")
    print(f"  gaze samples: {rec.samples}" + (f"  (stream error: {rec.error})" if rec.error else ""))
    copy_ppg(os.path.join(out, "ppg"), session_start_ms)


def copy_ppg(dest, session_start_ms):
    if not PPG_LOG_DIR or not os.path.isdir(PPG_LOG_DIR):
        print("Now stop the PPG File Log and copy its files (.ppg.csv, psnr csvs, .bin) into\n  " + dest)
        return
    input("Stop the PPG File Log in the MAXREFDES280 software, then press Enter to copy its files...")
    import shutil
    since = session_start_ms / 1000   # the PPG log is still being written during the session,
                                      # so its last-modified time is after the start; older
                                      # participants' files are skipped
    files = [f for f in os.listdir(PPG_LOG_DIR)
             if f.startswith(("MAX86171", "psnr")) and os.path.getmtime(os.path.join(PPG_LOG_DIR, f)) >= since]
    for f in files:
        shutil.copy2(os.path.join(PPG_LOG_DIR, f), dest)
    if files:
        print(f"Copied {len(files)} PPG file(s) into {dest}:\n  " + "\n  ".join(sorted(files)))
    else:
        print(f"No new PPG files found in {PPG_LOG_DIR}. Copy them by hand into {dest}")


if __name__ == "__main__":
    main()