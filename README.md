# Listening for the Uncanny: Physiological and Behavioral Dynamics During Human Judgment of AI-Generated Music

HTI (Human–Technology Interaction) course project · CSAI, Plaksha University
Trinav Talukdar · Udaiveer Singh · Yatharth Nehra

> **In one line:** listeners could not tell AI-generated music from human music (50% accuracy), yet their moment-to-moment suspicion while listening followed what they came to *believe*, not what the music actually *was*. Each judgement was marked by a brief pupil dilation.

**Contents:** [1. Problem statement](#1-problem-statement) · [2. Literature survey](#2-literature-survey) · [3. Experiment protocol](#3-experiment-protocol) · [4. Data collection, preprocessing and methods](#4-data-collection-preprocessing-and-methods) · [5. Results, performance metrics and deployability](#5-results-performance-metrics-and-deployability) · [6. Impact](#6-impact) · [7. Repository and reproduction](#7-repository-and-reproduction)

---

## 1. Problem statement

AI music generators (Suno, Udio and others) now produce full songs with vocals that are released on streaming platforms alongside human work. People are routinely asked, explicitly or implicitly, to decide whether what they hear was made by a person.

Existing work measures this as a **final verdict**: was the answer right or wrong, and how confident was the listener. That single label hides the **process**: when suspicion starts while listening, whether it builds steadily or flips, and what the body does while a listener weighs the evidence. Without the process, we cannot tell whether listeners respond to real properties of AI music or to their own expectations.

**Research question:** *What does the moment-to-moment process of suspicion look like when people judge whether music is AI-generated, and do behavioural and physiological responses follow what the listener believes, or what is actually true?*

**Hypotheses**
| | Hypothesis |
|---|---|
| **H1** | Listeners cannot reliably tell AI-generated from human-made music (accuracy near chance). |
| **H2** | In-listening suspicion follows the listener's eventual belief rather than the song's true source. |
| **H3** | Committing to a judgement while listening is accompanied by a transient pupil dilation. |
| **H4** | Physiological arousal (pupil size, heart rate) differs between AI and human music, or between songs judged AI and judged human. |
| **H5** | Listeners flag AI songs earlier than human songs. |

**Applications and potential impact**
- **Disclosure and labelling policy:** if people cannot hear the difference, labelling AI music on platforms has to rely on provenance, not on listeners.
- **Detection and trust tools:** knowing that suspicion follows belief tells designers that human judgement cannot serve as ground truth for training or validating AI-music detectors.
- **HCI and media literacy:** a reusable, synchronised method for studying trust and suspicion as they unfold, transferable to voice, video and text.
- **Music industry and artists:** evidence for how audiences perceive AI music, relevant to attribution and compensation debates.

---

## 2. Literature survey

| Area | What existing work established | Gap we address |
|---|---|---|
| Synthetic-media detection | People often perform near chance when separating authentic from synthetic media. | What happens *during* the attempt. |
| Deepfake perception (FakeET) | Eye movements and EEG carry information related to real/fake video perception. | Audio; responses during active judgement. |
| Active AI detection (Shi et al.) | Detection framing changes gaze; gaze tracks *perceived* rather than true authenticity. | Whether the same holds for listening. |
| Temporal authenticity (Davodi et al., CVPR 2026) | Longer viewing improves AI-video detection and shifts confidence and decision criterion. | What changes *within* the evidence-gathering window. |
| AI-generated voice (Barrington, 2025) and modality-specific detection (Ivory, 2026) | Humans struggle with AI voices; detection ability differs across modalities. | Moment-to-moment auditory suspicion. |
| AI-generated music (Longardner et al., 2026; Chang & Jing, 2026; White et al., 2025) | Attribution is hard and varies with genre, generator and listener experience. | How attribution develops while listening. |
| Large-scale AI-music detection (Deezer/Ipsos, 2025) | 97% of 9,000 adults in 8 countries failed a three-track blind test. | Process, not just outcome. |
| Physiology and AI provenance (Sun et al., IJHCS 2026) | Physiology and gaze vary with AI/human source and labels during trust judgements. | Physiology during *active* detection; belief vs truth. |
| Machine detection of AI music | Acoustic/multimodal classifiers can detect AI music. | The human perceptual and decision process. |

**Gap.** Process-level measures exist for video and images, and physiology has been recorded during passive exposure to AI content, but no study had captured **time-stamped behaviour together with physiology while listeners actively judge whether music is AI-generated.**

**How this project addresses it**
1. **Modality:** music as the stimulus, with active judgement throughout.
2. **Process, not just outcome:** listeners mark each moment of suspicion ("sounds AI" / "sounds human") while the song plays, giving a time-stamped trace of belief.
3. **Synchronised physiology:** pupil size and heart rate recorded on the same clock as the behaviour, so responses can be locked to each judgement.
4. **Belief vs truth:** every response is analysed against both the listener's final belief and the song's true source.

---

## 3. Experiment protocol

### Design
Within-subject design. Every participant hears both conditions, so each person is their own control.

- **Independent variable:** true source of the song (AI vs human), crossed with genre.
- **Measured variables:** in-song judgement clicks (time and type), final judgement, confidence, pupil diameter, heart rate.
- **Control measures:** a rest period before every song (baseline for physiology); one constant dim-grey screen with a fixation cross (pupil size is dominated by light); all clips loudness-matched and equal length; randomised order.

### Participants
- **13 participants** (IDs P01–P04, P07–P15). P01–P03 formed the **pilot phase**; P04 and P07–P15 the **main phase**. P05 and P06 were start-up attempts in which no audio was played; they contain no data and were removed.
- Each participant completed **8 trials** → **104 song presentations, 290 in-song judgement clicks.**

### Stimuli
- **AI songs:** generated with Suno (1-minute tracks with vocals).
- **Human songs:** human-produced tracks in the same genres.
- **Genres:** hip hop, house, jazz, rock/metal.
- Every clip is the **first 60 s** of the song, **loudness-normalised** (EBU R128, −16 LUFS), with a 1 s fade-in and 1.5 s fade-out (`prepare_clips.py`). Length, loudness or abrupt edges therefore cannot reveal the source or drive arousal by themselves.
- Per participant: **2 genres × (2 AI + 2 human) = 8 clips**, shuffled. Genres and songs are rotated so each is heard about equally often across participants, and no one hears two versions of the same song.

### Trial structure (≈ 13 min per session)
```
10 s rest ─┬─> [ 20 s rest ─> 60 s song ─> final judgement (A/H) ─> confidence 1–5 ] × 8
           └── during each song: left click = "sounds AI", right click = "sounds human", any number of times
```
Listeners wore wired headphones and looked at a fixation cross on a constant grey screen. The session runs automatically once the participant presses SPACE.

### Apparatus and measurements
| Measurement | Device | Rate | Derived measures |
|---|---|---|---|
| Pulse (PPG) + wrist motion | Analog Devices MAXREFDES280 wrist band (MAX86171 PPG + accelerometer), Bluetooth LE | ~100 Hz | heart rate, beat intervals, motion |
| Pupil size, gaze, blinks, eye distance | Gazepoint GP3 HD eye tracker via Gazepoint Control (Open Gaze API) | ~61 Hz | pupil diameter (mm) per eye |
| Judgements and timing | `run_session.py` (Python/pygame), wired mouse + keyboard | event-based | click times and type, final answer, confidence, song onsets/offsets |

**Synchronisation:** all three streams are stamped with the same laptop clock (Unix milliseconds). The PPG software timestamps each sample with it, and the session script timestamps each gaze sample and event the same way. No manual alignment is needed, and the analysis rejects any PPG file whose time range does not overlap its session.

**Quality controls built into the session:** a 5 s eye-tracker check at the start, which also records each participant's reference eye distance; an automatic pause before a song if the eyes are lost or the head has moved more than 10 cm; per-song tracking quality written to the log; the cursor locked to the participant's screen so no click is lost; and a REDO option that archives a session instead of overwriting it.

### Ethical considerations
- Voluntary participation; the session can be stopped at any moment (ESC) without losing what was recorded.
- Non-invasive, commonly used sensors (wrist PPG band, remote eye tracker); short sessions at normal listening volume.
- Anonymised IDs only (P01, P02, …); no names are stored with the data.
- Raw recordings stay on the lab machine and are not published; this repository contains only aggregated, anonymised analysis tables and figures.

### Changes following the pilot (P01–P03)
| Pilot observation | Change for the main phase |
|---|---|
| Eye tracker calibrated to a different screen than the one participants watched; gaze fell outside the calibrated area and pupil data was noisy | Windows *Extend* mode; tracker placed under the participant's monitor and calibrated to it; the session asks which screen is the participant's |
| Participants leaned back after the start | Reference eye distance stored at the start; automatic pause and on-screen position guide if the head moves more than 10 cm |
| No in-session view of tracking quality | Per-song tracking report in the console; Gazepoint Control kept visible on the experimenter's screen |
| Long opening rest | Opening rest shortened to 10 s (each song keeps its own 20 s baseline) |
| Weak pulse signal in one pilot session | Band worn snug on the non-clicking wrist; signal checked before starting |

The pilot participants' behaviour and heart rate are kept in the analysis; their pupil data is not.

---

## 4. Data collection, preprocessing and methods

### Collected data (per participant, `data/<ID>/`)
| File | Contents |
|---|---|
| `events.csv` | session, rest and song start/end; every click (AI/HUMAN); final judgement; confidence; per-song tracking quality |
| `gaze.csv` | every eye-tracker sample: pupil diameter (mm) per eye, validity, blinks, eye distance, gaze point, laptop time |
| `clip_order.csv` | the 8 clips presented, in order |
| `ppg/` | wrist-band recording (`.ppg.csv` with both photodiodes and accelerometer at ~100 Hz) |

### Data quality
| | All 13 | Main phase (10) |
|---|---|---|
| Eye-tracker sampling | 60.9 Hz in every session | |
| Clean pupil samples | | 65–97% per participant (median 79%) |
| Left/right pupil agreement (1 s medians) | | r = 0.90–0.98 |
| Songs with good pulse signal | 75 of 104 | |
| PPG coverage | complete for every session, no dropped packets | |

### Preprocessing
**Pupil**
1. Keep samples where both eyes are valid and 1.5–9 mm.
2. Compute each participant's typical left–right difference, and remove samples where that difference jumps by more than 0.7 mm (tracking errors). A steady offset between the eyes is allowed.
3. Average the two eyes, apply a 0.25 s median filter, and fill gaps shorter than 0.5 s (blinks).

**Heart rate**
1. Band-pass both photodiode channels at 0.7–3.5 Hz, replace isolated spikes, normalise amplitude locally, and detect beats.
2. Heart rate = median of plausible beat intervals.
3. Pulse quality = share of beat intervals within 25% of the median. A song is used only if both the song and the 10 s before it have quality ≥ 0.8.

### Derived measures
- **Per song:** accuracy; number of AI and human clicks; time of first click; **pupil change** (song mean from 2 s after onset, minus the last 5 s of the preceding rest); **heart-rate change** (song vs the 10 s before it).
- **Per click:** pupil trace from −3 to +4 s around the click, baseline −3 to −2 s.

### Inclusion
| Analysis | Data used |
|---|---|
| Behaviour (H1, H2, H5) | all 13 participants, 104 songs, 290 clicks |
| Pupil (H3, H4) | main phase (10 participants), songs with ≥ 50% clean samples: 79 songs, 219 clicks |
| Heart rate (H4) | songs with good pulse quality: 75 songs, 13 participants |

### Statistical methods
- **H1:** binomial test against 50%; signal-detection sensitivity d'; mixed model of confidence on correctness.
- **H2:** each click (AI = 1 / human = 0) modelled on the final judgement and the true source with a **logistic GEE**, clustered by participant.
- **H3:** per-participant average pupil trace around clicks; one-sample t-tests per 1 s window; paired t-test and Wilcoxon test for AI vs human clicks.
- **H4:** **linear mixed models** (random intercept per participant) of song-level pupil and heart-rate change on judgement and true source.
- **H5:** linear mixed model of first-click time on true source.

### Exploratory analysis
- Click activity was stable across the session (Spearman r = 0.03 between trial position and clicks, p = 0.76): no sign of fatigue or learning.
- Accuracy by genre: hip hop 57%, jazz 57%, rock 46%, house 38%.
- Per-participant overviews (heart rate, pupil and clicks over the whole session) are in `analysis/overview_<ID>.png`.

![Example session](analysis/overview_P13.png)

---

## 5. Results, performance metrics and deployability

![Behaviour](analysis/results_behaviour.png)

### H1: listeners cannot tell AI from human music (supported)
- Accuracy **52/104 = 50%** (binomial p = 1.00).
- AI songs were called AI 50% of the time; human songs were called AI 50% of the time; **d' = 0.00**.
- Confidence did not separate right from wrong answers (3.21 vs 2.96, p = 0.16).
- Per-participant accuracy ranged from 25% to 88%, symmetric around 50%, as expected from guessing over 8 songs.

### H2: suspicion follows belief, not truth (supported)
| | share of clicks that said "AI" |
|---|---|
| songs finally **judged** AI | **81%** |
| songs finally **judged** human | **17%** |
| songs that **really were** AI | 52% |
| songs that **really were** human | 46% |

Logistic GEE over 290 clicks:
- Final judgement AI: **odds ratio 14.3** (95% CI 6.5–31.7, p < 0.0001).
- Song really AI: odds ratio 1.20 (95% CI 0.71–2.03, p = 0.50).

*(The figure averages per participant first: 82% / 18% / 48% / 47%.)*

![Physiology](analysis/results_physiology.png)

### H3: each judgement is marked by a pupil dilation (supported)
- The pupil widens by **+0.12 mm within 1 s** after a click (p = 0.014) and +0.11 mm at 1–2 s (p = 0.036), returning to baseline by about 3 s.
- There is no reliable change before the click (−1 to 0 s: +0.04 mm, p = 0.25).
- The response is the same for "AI" and "human" clicks (+0.085 vs +0.127 mm over 0.5–2.5 s, paired p = 0.24) and does not depend on the true source (p = 0.66). The pupil marks the act of judging, not its content.

### H4: arousal does not separate AI from human (not supported)
- **Pupil change per song:** no effect of judgement (p = 0.72) or true source (p = 0.48).
- **Heart-rate change per song:** no effect of judgement (p = 0.84) or true source (p = 0.14).
- Heart rate rose slightly during songs compared with the rest before them (+2.0 bpm, p = 0.088).

### H5: earlier flagging of AI songs (trend)
The first click came 3.4 s earlier on AI songs (20.4 vs 23.9 s into the clip, p = 0.11).

### Further observations
- The pupil was larger during songs that were later judged correctly (+0.09 mm, p = 0.08, trend).
- After "AI" clicks the pupil returned to baseline faster than after "human" clicks (2–4 s window, p = 0.04). This window was chosen after inspecting the curves, so it is a candidate effect for a confirmatory study rather than a result.

### Summary
| Hypothesis | Outcome | Key metric |
|---|---|---|
| H1 Near-chance discrimination | **Supported** | accuracy 50%, d' = 0.00 |
| H2 Suspicion follows belief | **Supported** | OR 14.3 (belief) vs 1.2 (truth) |
| H3 Pupil marks each judgement | **Supported** | +0.12 mm within 1 s, p = 0.014 |
| H4 Arousal differs AI vs human | Not supported | pupil p = 0.48, HR p = 0.14 |
| H5 AI flagged earlier | Trend | −3.4 s, p = 0.11 |

### Does the solution work? (performance of the measurement pipeline)
- **Synchronisation:** all streams share one clock; every PPG file was verified against its session.
- **Coverage:** 100% of sessions have complete event, gaze and PPG streams.
- **Signal quality (main phase):** 79% median clean pupil samples; left/right pupil agreement r ≥ 0.90; 72% of all songs with good pulse quality.
- **Sensitivity:** the pipeline resolves a 0.12 mm pupil response time-locked to single clicks, which demonstrates that it can capture the decision process during listening.

### Deployability and scaling
- **Runs on commodity hardware:** one Windows laptop, a consumer-grade PPG wrist band, a desktop eye tracker and wired headphones. All software is open source (Python).
- **Automated:** stimulus preparation (cutting, loudness matching, balanced assignment) and the session itself are fully scripted. A session needs one operator and about 15 minutes including setup. The analysis reproduces every number with two commands.
- **Scaling up:**
  - The design extends directly to more participants, genres, generators (e.g. Udio) and modalities (AI voice, speech).
  - Larger studies need a fixed lab position for the tracker and chair, consistent band fitting, and licensed stimulus sets.
  - Remote or online versions would need webcam-based pupil measurement, which is noisier, and cannot use the wrist PPG.
- **Challenges:**
  - Eye-tracker calibration and head position dominate data quality.
  - PPG is sensitive to band fit and hand movement.
  - AI generators improve quickly, so stimulus sets age.
  - Recognisable human songs must be avoided.

---

## 6. Impact

**Answer to the research question.** Suspicion while listening is driven by belief, not by the music. Listeners performed at chance, yet their in-the-moment "this sounds AI" reactions lined up almost perfectly with the conclusion they eventually reached and not at all with the true source. The body marks *when* a judgement is made (a pupil dilation within one second) but not *what* is judged: neither pupil size nor heart rate distinguished AI from human music.

**Broader implications**
- **For platforms and policy:** human listeners are not a reliable detector of AI music, so transparency has to come from provenance (labels, metadata, watermarking), not from audiences.
- **For AI-detection research:** human judgements reflect expectations rather than acoustic evidence, so they should not be used as ground truth for training or benchmarking detectors.
- **For HCI and trust:** belief-driven suspicion means framing, labels and expectations may shape how AI content is experienced more than its actual properties. This is a design lever as well as a risk.
- **For methodology:** time-locking judgement markers to pupil size is a sensitive, low-cost way to locate decision moments in continuous media.

**Limitations**
- Sample of 13 participants (10 with pupil data) and 8 clips each; effects on physiology smaller than those detected may exist.
- AI songs come from one generator (Suno); results may differ for other generators or genres (Punjabi was prepared but not included).
- The click task itself involves a decision and a movement. This is why "AI" and "human" clicks are compared with each other, not with silence.
- Song recognition was not systematically recorded.

**Future work**
- A larger confirmatory study testing the faster pupil recovery after "AI" judgements.
- Skin conductance alongside PPG and pupil, for a more direct measure of arousal.
- A ground-truth reveal after each song, to measure belief updating.
- Annotating candidate AI artefacts in each clip, to test whether suspicion clusters around them.
- Comparing generators and listener expertise (musicians vs casual listeners).
- Extending the paradigm to AI voices, speech and video.

---

## 7. Repository and reproduction

```
run_session.py     runs one participant: plays clips, records Gazepoint, logs clicks and answers
prepare_clips.py   scans songs_raw/AI|Human/<Genre>/, writes clips.csv, makes 60 s loudness-matched clips
sync_test.py       optional timing check between the PPG band and the laptop clock
analyze.py         raw data -> analysis/trials.csv, clicks.csv, quality.csv, overview plots
stats.py           group statistics and result figures (reads analysis/)
clips.csv          stimulus list (ID, label, genre, title, source, start)
analysis/          final analysis output: tables and figures
```
Raw recordings (`data/`) and audio (`songs_raw/`, `clips/`) are not included.

**Main columns of `analysis/trials.csv`:** `truth`, `judged`, `correct`, `confidence`, `clicks`, `ai_clicks`, `human_clicks`, `first_click_s`, `pupil_change_mm`, `pupil_clean`, `hr`, `hr_change`, `ppg_quality`, `pupil_ok`, `ppg_ok`.

**Setup (Windows, Anaconda)**
```
pip install -r requirements.txt
conda install -c conda-forge ffmpeg          # for prepare_clips.py
```

**Prepare stimuli:** place audio in `songs_raw/AI/<Genre>/` and `songs_raw/Human/<Genre>/`, then run `python prepare_clips.py`.

**Run a session**
1. PPG band on the non-clicking wrist; in the MAXREFDES280 software: Connect → Start → File Log ON.
2. Display set to *Extend*; eye tracker under the participant's monitor; in Gazepoint Control use *Select Screen* for that monitor and calibrate.
3. Run `python run_session.py`, enter the ID, choose the participant's screen, pass the eye check; the participant presses SPACE.
4. Afterwards, copy the PPG File Log output into `data/<ID>/ppg/`.

**Analyse (in this order)**
```
python analyze.py
python stats.py
```

### References
FakeET (eye movements and EEG in deepfake perception); Shi et al. (active AI detection and gaze); Davodi et al., CVPR 2026; Barrington, 2025, *Scientific Reports*; Ivory, 2026, *Scientific Reports*; Longardner et al., 2026; Chang & Jing, 2026; White et al., 2025; Cunningham; Aytaş; Sun et al., *IJHCS* 2026; Deezer/Ipsos AI-music survey, November 2025.