"""
HTI study - analysis of all recorded sessions
=============================================
Reads every data/<ID>/ folder (events.csv, gaze.csv, clip_order.csv, ppg/*.ppg.csv)
and writes to analysis/:

  quality.csv          one row per participant: is each data stream usable?
  trials.csv           one row per song: truth, judgement, confidence, clicks,
                       pupil change vs pre-song rest, heart rate, data quality flags
  clicks.csv           one row per click, with pupil response around it
  overview_<ID>.png    whole session at a glance (heart rate, pupil, clicks)
  click_pupil.png      average pupil response around "AI" vs "human" clicks

Run:  python analyze.py              (all participants)
      python analyze.py P04 P05      (only some)
Needs: pip install pandas numpy scipy matplotlib
"""

import glob
import os
import sys
from io import StringIO

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "analysis")

PUPIL_MIN, PUPIL_MAX = 1.5, 9.0     # physiologically plausible pupil size (mm)
LR_MAX_DIFF = 0.7                   # left/right difference may not jump by more than 0.7 mm
BASE_S = 5                          # pupil/HR baseline: last 5 s of the rest before a song
CLICK_WIN = (-3.0, 4.0)             # seconds around a click
CLICK_BASE = (-3.0, -2.0)           # baseline window before a click
GOOD_PUPIL = 0.50                   # min fraction of clean pupil samples in a song
GOOD_PPG = 0.80                     # min share of beat intervals that look plausible


# ------------------------------------------------------------------ loading
def load_ppg(folder):
    files = glob.glob(os.path.join(folder, "ppg", "*.ppg.csv"))
    if not files:
        return None
    lines = open(files[0], encoding="utf-8", errors="ignore").read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("timestamp,"))
    e = next((i for i, l in enumerate(lines) if l.startswith("stop time")), len(lines))
    p = pd.read_csv(StringIO("\n".join(lines[h:e]))).dropna(subset=["LEDC1_PD1"])
    p = p.sort_values("timestamp").reset_index(drop=True)
    fs = 1000 / np.median(np.diff(p.timestamp))
    b, a = butter(2, [0.7, 3.5], btype="band", fs=fs)
    raw = {}
    for c in ("LEDC1_PD1", "LEDC1_PD2"):
        x = p[c].astype(float)
        med = x.rolling(int(fs * 5), center=True, min_periods=1).median()
        x = x.where((x - med).abs() < 0.3 * med.abs() + 500, med)      # remove single spikes
        raw[c] = filtfilt(b, a, x.values)
    y = pd.Series(raw["LEDC1_PD1"] + raw["LEDC1_PD2"])
    scale = y.abs().rolling(int(fs * 3), center=True, min_periods=1).median() + 1e-9
    p["pulse"] = (y / scale).clip(-6, 6).values                          # amplitude-normalised pulse
    pk, _ = find_peaks(p["pulse"].values, distance=fs * 0.33, prominence=0.8)
    p.attrs["beats"] = p.timestamp.values[pk]
    p["acc"] = np.sqrt(p.ACCX ** 2 + p.ACCY ** 2 + p.ACCZ ** 2)
    p.attrs["fs"] = fs
    return p


def load_gaze(folder):
    g = pd.read_csv(os.path.join(folder, "gaze.csv"))
    ok = ((g.LPMMV == 1) & (g.RPMMV == 1)
          & g.LPMM.between(PUPIL_MIN, PUPIL_MAX) & g.RPMM.between(PUPIL_MIN, PUPIL_MAX)
          )
    both = (g.LPMMV == 1) & (g.RPMMV == 1)
    diff = g.LPMM - g.RPMM
    typical = diff[both & ok].median()                        # some people have a steady L/R offset
    ok &= (diff - typical).abs() < LR_MAX_DIFF                 # reject only sudden mismatches
    raw = ((g.LPMM + g.RPMM) / 2).where(ok)
    # smooth (0.25 s median) and fill only short gaps (< 0.5 s, e.g. blinks)
    g["pupil"] = raw.rolling(15, center=True, min_periods=5).median().interpolate(limit=30, limit_area="inside")
    g["clean"] = ok
    z = g[["LEYEZ", "REYEZ"]].where(g[["LEYEZ", "REYEZ"]] > 0.2).mean(axis=1) if "LEYEZ" in g else np.nan
    g["dist"] = z
    g["t"] = g.host_time_ms
    return g


# ------------------------------------------------------------------ measures
def beats_between(p, t0, t1):
    b = p.attrs["beats"]
    return b[(b >= t0) & (b < t1)]


def heart_rate(p, t0, t1):
    """Median HR (bpm) and quality (share of plausible, consistent beat intervals) in [t0, t1) ms."""
    if p is None:
        return np.nan, np.nan
    ibi = np.diff(beats_between(p, t0, t1))
    if len(ibi) < 3:
        return np.nan, 0.0
    med = np.median(ibi[(ibi > 333) & (ibi < 1500)]) if ((ibi > 333) & (ibi < 1500)).any() else np.nan
    good = (np.abs(ibi - med) < 0.25 * med) if med == med else np.zeros(len(ibi), bool)
    hr = 60000 / np.median(ibi[good]) if good.sum() >= 3 else np.nan
    return hr, good.mean()


def pupil_stats(g, t0, t1):
    m = (g.t >= t0) & (g.t < t1)
    if m.sum() == 0:
        return np.nan, 0.0, np.nan
    return g.pupil[m].mean(), g.clean[m].mean(), g.dist[m].median()


def lr_agreement(g):
    """Correlation of 1-s medians of left vs right pupil: >0.8 good, <0.5 unusable."""
    v = (g.LPMMV == 1) & (g.RPMMV == 1)
    r = g.loc[v, ["LPMM", "RPMM"]].rolling(60).median().dropna()
    return r.LPMM.corr(r.RPMM) if len(r) > 100 else np.nan


# ------------------------------------------------------------------ per participant
def analyse(pid):
    folder = os.path.join(DATA, pid)
    ev = pd.read_csv(os.path.join(folder, "events.csv"))
    g = load_gaze(folder)
    p = load_ppg(folder)
    s0, s1 = ev.host_time_ms.iloc[0], ev.host_time_ms.iloc[-1]
    if p is not None and (p.timestamp.max() < s0 or p.timestamp.min() > s1):
        print(f"  WARNING {pid}: the PPG file in ppg/ was recorded at a different time than this session"
              " (wrong file copied?) - heart rate left out for this participant")
        p = None

    qual = dict(participant=pid,
                session_min=round((s1 - s0) / 60000, 1),
                gaze_hz=round(len(g) / ((g.t.iloc[-1] - g.t.iloc[0]) / 1000), 1),
                pupil_clean=round(g.clean[(g.t >= s0) & (g.t <= s1)].mean(), 2),
                pupil_LR_agreement=round(lr_agreement(g), 2),
                ppg=p is not None,
                ppg_covers_session=bool(p is not None and p.timestamp.min() <= s0 and p.timestamp.max() >= s1),
                ppg_raw_level=int(p.LEDC1_PD1.median()) if p is not None else None)

    trials, clicks = [], []
    starts = ev[ev.event == "clip_start"]
    for _, cs in starts.iterrows():
        tr = cs.trial
        ce = ev[(ev.event == "clip_end") & (ev.trial == tr)].host_time_ms.iloc[0]
        t0 = cs.host_time_ms
        get = lambda name: ev[(ev.event == name) & (ev.trial == tr)].value
        judg = get("judgement").iloc[0] if len(get("judgement")) else np.nan
        conf = float(get("confidence").iloc[0]) if len(get("confidence")) else np.nan
        tc = ev[(ev.event == "click") & (ev.trial == tr)]

        base_p, _, base_d = pupil_stats(g, t0 - BASE_S * 1000, t0)
        song_p, clean, song_d = pupil_stats(g, t0 + 2000, ce)      # skip first 2 s (onset response)
        base_hr, base_q = heart_rate(p, t0 - 10000, t0)
        if not (base_q >= GOOD_PPG):          # movement before the song: no trustworthy baseline
            base_hr = np.nan
        hr, peak = heart_rate(p, t0, ce)

        trials.append(dict(
            participant=pid, trial=int(tr), file=cs.file, genre=cs.genre, truth=cs.true_label,
            judged=judg, correct=(judg == cs.true_label), confidence=conf,
            clicks=len(tc), ai_clicks=int((tc.value == "AI").sum()), human_clicks=int((tc.value == "HUMAN").sum()),
            first_click_s=round((tc.host_time_ms.min() - t0) / 1000, 1) if len(tc) else np.nan,
            pupil_mm=round(song_p, 3), pupil_change_mm=round(song_p - base_p, 3),
            pupil_clean=round(clean, 2), dist_change_cm=round((song_d - base_d) * 100, 1) if base_d == base_d else np.nan,
            hr=round(hr, 1), hr_change=round(hr - base_hr, 1), ppg_quality=round(peak, 2),
            pupil_ok=clean >= GOOD_PUPIL, ppg_ok=bool(peak >= GOOD_PPG and base_hr == base_hr)))

        for _, c in tc.iterrows():
            tt = c.host_time_ms
            w = (g.t >= tt + CLICK_WIN[0] * 1000) & (g.t < tt + CLICK_WIN[1] * 1000)
            x = (g.t[w] - tt) / 1000
            y = g.pupil[w]
            b = y[(x >= CLICK_BASE[0]) & (x < CLICK_BASE[1])].mean()
            grid = np.arange(CLICK_WIN[0], CLICK_WIN[1], 0.1)
            ok = y.notna()
            curve = np.interp(grid, x[ok], (y - b)[ok]) if ok.sum() > 0.6 * len(y) and b == b else np.full(len(grid), np.nan)
            clicks.append(dict(participant=pid, trial=int(tr), truth=cs.true_label, click=c.value,
                               t_in_song_s=round((tt - t0) / 1000, 1),
                               pupil_peak_change=round(np.nanmax(curve[(grid >= 0) & (grid <= 3)]), 3) if np.isfinite(curve).any() else np.nan,
                               **{f"p{v:+.1f}": round(c_, 4) for v, c_ in zip(grid, curve)}))

    plot_overview(pid, ev, g, p)
    return qual, trials, clicks


def plot_overview(pid, ev, g, p):
    s0 = ev.host_time_ms.iloc[0]
    tm = lambda v: (np.asarray(v) - s0) / 60000
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 3, 1]))
    if p is not None:
        tb = p.attrs["beats"]
        hr = 60000 / np.diff(tb)
        okh = (hr > 40) & (hr < 160)
        ax[0].plot(tm(tb[1:][okh]), pd.Series(hr[okh]).rolling(7, center=True).median(), lw=.8, color="crimson")
    ax[0].set_ylabel("Heart rate (bpm)")
    ax[1].plot(tm(g.t), g.pupil, lw=.6, color="navy")
    ax[1].set_ylabel("Pupil (mm, cleaned)")
    for _, cs in ev[ev.event == "clip_start"].iterrows():
        ce = ev[(ev.event == "clip_end") & (ev.trial == cs.trial)].host_time_ms.iloc[0]
        col = "orange" if cs.true_label == "AI" else "green"
        for a in ax[:2]:
            a.axvspan(tm(cs.host_time_ms), tm(ce), color=col, alpha=.12)
        j = ev[(ev.event == "judgement") & (ev.trial == cs.trial)].value
        ax[1].text(tm(cs.host_time_ms), ax[1].get_ylim()[1], f"T{int(cs.trial)} {cs.true_label[0]}→{j.iloc[0][0] if len(j) else '?'}",
                   fontsize=8, va="top")
    for _, c in ev[ev.event == "click"].iterrows():
        ax[2].axvline(tm(c.host_time_ms), color="orange" if c.value == "AI" else "green", lw=1.5)
    ax[2].set_yticks([])
    ax[2].set_ylabel("Clicks")
    ax[2].set_xlabel("minutes since session start")
    ax[0].set_title(f"{pid} — shaded: song (orange AI, green human); T#: truth→judgement; clicks: orange 'AI', green 'human'")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"overview_{pid}.png"), dpi=90)
    plt.close()


def plot_clicks(ck, good):
    cols = [c for c in ck.columns if c.startswith("p") and c[1] in "+-"]
    grid = np.array([float(c[1:]) for c in cols])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lab, col in (("AI", "orange"), ("HUMAN", "green")):
        d = ck[(ck.click == lab) & ck.participant.isin(good)][cols].dropna()
        if len(d) < 2:
            continue
        m, se = d.mean().values, d.std().values / np.sqrt(len(d))
        ax.plot(grid, m, color=col, label=f'"{lab}" clicks (n={len(d)})')
        ax.fill_between(grid, m - se, m + se, color=col, alpha=.2)
    ax.axvline(0, color="k", lw=.8)
    ax.axhline(0, color="gray", lw=.5)
    ax.set_xlabel("seconds from click")
    ax.set_ylabel("pupil change (mm)")
    ax.set_title("Pupil around clicks (mean ± SE, participants with usable pupil data)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "click_pupil.png"), dpi=100)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = sys.argv[1:] or sorted(d for d in os.listdir(DATA)
                                 if os.path.exists(os.path.join(DATA, d, "events.csv")) and "_attempt" not in d)
    Q, T, C = [], [], []
    for pid in ids:
        print("analysing", pid)
        q, t, c = analyse(pid)
        Q.append(q); T += t; C += c
    q, t, c = pd.DataFrame(Q), pd.DataFrame(T), pd.DataFrame(C)
    q.to_csv(os.path.join(OUT, "quality.csv"), index=False)
    t.to_csv(os.path.join(OUT, "trials.csv"), index=False)
    c.to_csv(os.path.join(OUT, "clicks.csv"), index=False)
    good = q.participant[q.pupil_clean >= 0.5].tolist()   # participants with usable pupil data
    if len(c):
        plot_clicks(c, good)

    pd.set_option("display.width", 220)
    print("\nDATA QUALITY\n", q.to_string(index=False))
    print("\nTRIALS\n", t[["participant", "trial", "genre", "truth", "judged", "confidence", "clicks",
                         "ai_clicks", "human_clicks", "pupil_change_mm", "pupil_clean", "hr", "hr_change",
                         "ppg_quality"]].to_string(index=False))
    print(f"\nAccuracy: {t.correct.mean():.0%} ({t.correct.sum()}/{len(t)})")
    print(t.groupby("truth").agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                 confidence=("confidence", "mean"), clicks=("clicks", "mean")).round(2))
    print(f"\nOutput in {OUT}")


if __name__ == "__main__":
    main()