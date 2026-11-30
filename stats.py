"""
HTI study - group statistics. Run analyze.py first (it writes analysis/trials.csv and clicks.csv).

  python stats.py

Prints the main results and saves analysis/results_*.png.
Pupil analyses only use participants whose pupil data is reliable
(left/right agreement >= 0.8 in analysis/quality.csv); heart-rate analyses
only use songs with good pulse detection.
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "analysis")

t = pd.read_csv(os.path.join(A, "trials.csv"))
c = pd.read_csv(os.path.join(A, "clicks.csv"))
q = pd.read_csv(os.path.join(A, "quality.csv"))
pupil_ok_people = q.participant[q.pupil_LR_agreement >= 0.8].tolist()

t["judged_ai"] = (t.judged == "AI").astype(int)
t["is_ai"] = (t.truth == "AI").astype(int)
t["correct"] = t.correct.astype(int)
t["ai_share"] = t.ai_clicks / t.clicks.replace(0, np.nan)


def mixed(formula, data, label):
    try:
        m = smf.mixedlm(formula, data, groups=data["participant"]).fit(reml=False)
        rows = [(k, m.params[k], m.bse[k], m.pvalues[k]) for k in m.params.index if k not in ("Group Var",)]
        print(f"  {label}  (n songs={len(data)}, people={data.participant.nunique()})")
        for k, b, se, p in rows:
            if k == "Intercept":
                continue
            print(f"     {k:28s} effect {b:+.3f}  (SE {se:.3f})  p = {p:.3f}")
        return m
    except Exception as e:
        print(f"  {label}: model failed ({e})")


def section(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ------------------------------------------------------------- behaviour
section("1. CAN PEOPLE TELL AI FROM HUMAN MUSIC?")
n, k = len(t), t.correct.sum()
print(f"Accuracy {k}/{n} = {k / n:.0%}   (chance 50%, binomial p = {stats.binomtest(k, n, 0.5).pvalue:.2f})")
pp = t.groupby("participant").correct.mean()
print(f"Per person: {', '.join(f'{i} {v:.0%}' for i, v in pp.items())}")
hit = t[t.is_ai == 1].judged_ai.mean()
fa = t[t.is_ai == 0].judged_ai.mean()
z = stats.norm.ppf
d = z(np.clip(hit, .01, .99)) - z(np.clip(fa, .01, .99))
print(f"AI songs called AI: {hit:.0%}   human songs called AI: {fa:.0%}   d' = {d:.2f}")
print(f"Overall share of 'AI' answers: {t.judged_ai.mean():.0%}")
print("\nAccuracy by genre:")
print(t.groupby("genre").agg(songs=("correct", "size"), accuracy=("correct", "mean")).round(2).to_string())
print("\nConfidence when right vs wrong:")
print(t.groupby("correct").confidence.agg(["mean", "count"]).round(2).rename(index={0: "wrong", 1: "right"}).to_string())
m = smf.mixedlm("confidence ~ correct", t, groups=t.participant).fit(reml=False)
print(f"  mixed model: right answers rated {m.params['correct']:+.2f} confidence points, p = {m.pvalues['correct']:.2f}")

section("2. DO CLICKS FOLLOW BELIEF OR TRUTH?")
d2 = t.dropna(subset=["ai_share"])
print(f"Share of clicks that were 'AI' (songs with >=1 click, n={len(d2)}):")
print(f"  by final judgement:  judged AI {d2[d2.judged_ai == 1].ai_share.mean():.0%}   judged human {d2[d2.judged_ai == 0].ai_share.mean():.0%}")
print(f"  by real source:      AI songs  {d2[d2.is_ai == 1].ai_share.mean():.0%}   human songs  {d2[d2.is_ai == 0].ai_share.mean():.0%}")
import statsmodels.api as sm
ck = c.merge(t[["participant", "trial", "judged_ai", "is_ai"]], on=["participant", "trial"])
ck["y"] = (ck.click == "AI").astype(int)
gm = smf.gee("y ~ judged_ai + is_ai", groups="participant", data=ck, family=sm.families.Binomial()).fit()
ci = np.exp(gm.conf_int())
print(f"  Each click 'AI' vs 'human' ~ judgement + truth (logistic GEE, clustered by person, {len(ck)} clicks):")
for k_, lab in (("judged_ai", "final judgement AI"), ("is_ai", "song really AI")):
    print(f"     {lab:22s} odds ratio {np.exp(gm.params[k_]):5.2f}  (95% CI {ci.loc[k_, 0]:.2f}-{ci.loc[k_, 1]:.2f})  p = {gm.pvalues[k_]:.4f}")
print("\nClicks per song by trial position (does activity change over the session?):")
print(t.groupby("trial").clicks.mean().round(2).to_string())
r, p = stats.spearmanr(t.trial, t.clicks)
print(f"  Spearman r = {r:.2f}, p = {p:.3f}")
fc = t.dropna(subset=["first_click_s"])
print(f"\nFirst click (s into song): AI songs {fc[fc.is_ai == 1].first_click_s.mean():.1f}, human songs {fc[fc.is_ai == 0].first_click_s.mean():.1f}")
mixed("first_click_s ~ is_ai", fc, "first-click time ~ truth")

# ------------------------------------------------------------- physiology per song
section("3. PUPIL DURING THE SONG (change vs the rest before it)")
pu = t[t.participant.isin(pupil_ok_people) & t.pupil_ok.astype(bool)].dropna(subset=["pupil_change_mm"])
print(f"Participants used: {', '.join(pupil_ok_people)}")
for col, lab in (("judged", "by judgement"), ("truth", "by real source")):
    g = pu.groupby(col).pupil_change_mm.agg(["mean", "count"])
    print(f"  {lab}: " + "   ".join(f"{i} {r['mean']:+.3f} mm (n={int(r['count'])})" for i, r in g.iterrows()))
mixed("pupil_change_mm ~ judged_ai + is_ai", pu, "pupil change ~ judgement + truth")
mixed("pupil_change_mm ~ correct", pu, "pupil change ~ correct")
mixed("pupil_change_mm ~ confidence", pu, "pupil change ~ confidence")

section("4. HEART RATE DURING THE SONG (change vs the rest before it)")
hr = t[t.ppg_ok.astype(bool)].dropna(subset=["hr_change"])
for col, lab in (("judged", "by judgement"), ("truth", "by real source")):
    g = hr.groupby(col).hr_change.agg(["mean", "count"])
    print(f"  {lab}: " + "   ".join(f"{i} {r['mean']:+.1f} bpm (n={int(r['count'])})" for i, r in g.iterrows()))
mixed("hr_change ~ judged_ai + is_ai", hr, "HR change ~ judgement + truth")
mixed("hr_change ~ correct", hr, "HR change ~ correct")
per_hr = hr.groupby("participant").hr_change.mean()
print(f"  Songs vs the rest before them: {per_hr.mean():+.1f} bpm across {len(per_hr)} people, p = {stats.ttest_1samp(per_hr, 0).pvalue:.3f}")

# ------------------------------------------------------------- click-locked pupil
section("5. PUPIL AROUND EACH CLICK ('AI' vs 'human' clicks)")
cols = [x for x in c.columns if x.startswith("p") and x[1] in "+-"]
grid = np.array([float(x[1:]) for x in cols])
cc = c[c.participant.isin(pupil_ok_people)].dropna(subset=cols)
win = (grid >= 0.5) & (grid <= 2.5)
cc["resp"] = cc[cols].values[:, win].mean(axis=1)
print(f"Clicks with clean pupil data: {len(cc)} ({(cc.click == 'AI').sum()} AI, {(cc.click == 'HUMAN').sum()} human) "
      f"from {cc.participant.nunique()} people")
per = cc.groupby(["participant", "click"]).resp.mean().unstack().dropna()
if len(per) >= 3:
    tt = stats.ttest_rel(per.AI, per.HUMAN)
    w = stats.wilcoxon(per.AI, per.HUMAN)
    print(f"Mean pupil change 0.5-2.5 s after click: AI {per.AI.mean():+.3f} mm, human {per.HUMAN.mean():+.3f} mm "
          f"(people with both: {len(per)})")
    print(f"  paired t-test p = {tt.pvalue:.3f}   Wilcoxon p = {w.pvalue:.3f}")
cc["click_ai"] = (cc.click == "AI").astype(int)
cc["truth_ai"] = (cc.truth == "AI").astype(int)
mixed("resp ~ click_ai + truth_ai", cc, "pupil response ~ click type + truth")
for a_, b_ in ((-1, 0), (0, 1), (1, 2), (2, 3)):
    v = cc.groupby("participant")[cols].mean().values[:, (grid >= a_) & (grid < b_)].mean(axis=1)
    print(f"  pupil {a_:+d} to {b_:+d} s around a click: {v.mean():+.3f} mm  (p = {stats.ttest_1samp(v, 0).pvalue:.3f})")
print(f"Overall response after any click: {cc.resp.mean():+.3f} mm  (one-sample t p = {stats.ttest_1samp(cc.groupby('participant').resp.mean(), 0).pvalue:.3f})")

# ------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for lab, col in (("AI", "darkorange"), ("HUMAN", "seagreen")):
    d_ = cc[cc.click == lab]
    pm = d_.groupby("participant")[cols].mean()
    m_, se = pm.mean().values, pm.std().values / np.sqrt(len(pm))
    ax[0].plot(grid, m_, color=col, label=f'"{lab.lower()}" clicks ({len(d_)} clicks, {len(pm)} people)')
    ax[0].fill_between(grid, m_ - se, m_ + se, color=col, alpha=.2)
ax[0].axvline(0, color="k", lw=.8); ax[0].axhline(0, color="gray", lw=.5)
ax[0].set(xlabel="seconds from click", ylabel="pupil change (mm)", title="Pupil around clicks (mean ± SE across people)")
ax[0].legend(fontsize=8)

for i, (col, lab, unit, data) in enumerate((("pupil_change_mm", "Pupil change during song", "mm", pu),
                                             ("hr_change", "Heart-rate change during song", "bpm", hr))):
    a = ax[i + 1]
    pos = 0
    for grp, cname in (("judged", "judged"), ("truth", "really")):
        for v, colr in (("AI", "darkorange"), ("HUMAN", "seagreen")):
            per_p = data[data[grp] == v].groupby("participant")[col].mean()
            a.bar(pos, per_p.mean(), yerr=per_p.std() / np.sqrt(len(per_p)), color=colr, alpha=.8, capsize=4)
            a.scatter(np.full(len(per_p), pos) + np.random.uniform(-.15, .15, len(per_p)), per_p, s=10, color="k", zorder=3)
            pos += 1
        pos += .6
    a.set_xticks([0, 1, 2.6, 3.6]); a.set_xticklabels(["judged\nAI", "judged\nhuman", "really\nAI", "really\nhuman"])
    a.axhline(0, color="gray", lw=.5)
    a.set(ylabel=unit, title=f"{lab} (dots = people)")
plt.tight_layout()
plt.savefig(os.path.join(A, "results_physiology.png"), dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pp.sort_values().plot.bar(ax=ax[0], color="steelblue")
ax[0].axhline(.5, color="red", ls="--"); ax[0].set(title="Accuracy per participant", ylabel="share correct", xlabel="")
g = d2.groupby(["participant", "judged"]).ai_share.mean().unstack()
g2 = d2.groupby(["participant", "truth"]).ai_share.mean().unstack()
ax[1].bar([0, 1], [g.AI.mean(), g.HUMAN.mean()], color=["darkorange", "seagreen"], alpha=.8)
ax[1].bar([2.6, 3.6], [g2.AI.mean(), g2.HUMAN.mean()], color=["darkorange", "seagreen"], alpha=.4)
ax[1].set_xticks([0, 1, 2.6, 3.6]); ax[1].set_xticklabels(["judged\nAI", "judged\nhuman", "really\nAI", "really\nhuman"])
ax[1].set(title="Share of clicks that said 'AI'", ylabel="share of clicks")
plt.tight_layout()
plt.savefig(os.path.join(A, "results_behaviour.png"), dpi=110)
print(f"\nFigures saved in {A}")