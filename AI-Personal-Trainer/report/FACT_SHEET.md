# Report fact sheet (every number comes from the result files)

How to use this: write the report **in your own words** from these notes. They are facts, not sentences to
paste. The course caps AI-generated text at 25%, and you must be able to explain every sentence.
Source files are in `results/` on GitHub; `report/facts.json` holds the same numbers in machine-readable form.

Title idea: *Does Temporal Modelling Help Tiny Models Judge Exercise Form? Squats and Lunges from Skeletons*
Theme fit: Tiny Deep Learning Models. Contribution = a tiny on-device form classifier (M2) and an honest
test of whether temporal modelling and INT8 compression pay off.

---

## Title block (page 1)
- Title · all members + student IDs · Group number · Supervisor: Dr Naila Marir, Effat College of Engineering
- GitHub: https://github.com/FaisalAlradaei/AI-Personal-Trainer
- Video: (YouTube unlisted link, test it in a private window)

## Abstract (150–250 words): must contain
- Problem: people train without supervision; apps count reps but do not judge form.
- Method: MediaPipe/Kinect skeleton → 24 skeleton-robust features × 60 frames per repetition → M0 frame-MLP,
  M1 LSTM, M2 = M1 + post-training dynamic INT8. UI-PRMD, 10 subjects, 400 reps, subject-grouped 5-fold CV × 3 seeds.
- Best result **with its cost**: M0 73.9 ± 9.5 macro-F1, 5,955 params, 0.027 MB, 0.10 ms/rep.
  M2 keeps M1's accuracy (68.6 vs 68.6) at 29% of the size (0.066 vs 0.230 MB) but is 9× slower on our CPU.
- Main finding: H1 rejected (LSTM 5.3 points worse than MLP, p = 0.003); H2 partly supported.
- Live webcam: exercise recognised for 43/44 reps; form verdict does not transfer (domain gap).

## 1 Introduction (1 page)
- Why tiny: runs on a laptop/phone CPU next to MediaPipe, no cloud, privacy (video never leaves the device).
- Research question: Can temporal deep learning improve exercise-form classification over a frame-based model,
  and can the improved model be compressed for CPU inference without losing quality?
- H1 (quality): M1 improves form macro-F1 over M0 by ≥ 5 points.
- H2 (cost): M2 is ≤ 50% of M1's size and faster on CPU, loses ≤ 1 F1 point vs M1, and still beats M0.
- 3 contributions (bullets):
  1. A tiny repetition-level form classifier with a full M0 → M1 → M2 comparison of quality AND cost.
  2. A skeleton-robust feature set that makes Kinect-trained models usable on MediaPipe input
     (exercise recognition on webcam: 0/16 → 43/44 reps).
  3. A measured, negative result: temporal order and INT8 do not help at this data scale, with ablations showing why.

## 2 Related Work (1 page, 6–10 papers, grouped by idea, end with the gap)
- **Rehabilitation / movement-quality datasets and models:** UI-PRMD `vakanski2018uiprmd`; KIMORE `capecci2019kimore`;
  deep spatio-temporal assessment on UI-PRMD/KIMORE `liao2020deep`.
- **Fitness feedback and action quality assessment:** AIFit `fieraru2021aifit` (3D pose, rep segmentation, feedback);
  multitask AQA `parmar2019what`.
- **Pose estimation on device:** BlazePose `bazarevsky2020blazepose`; MediaPipe framework `lugaresi2019mediapipe`.
- **Sequence models for time series:** LSTM `hochreiter1997lstm`; TCN `bai2018tcn`; TSC review `ismailfawaz2019tsc`.
- **Model compression:** integer quantization `jacob2018quantization`, `krishnamoorthi2018quantizing`; pruning +
  quantization `han2016deepcompression`.
- Gap: prior work scores movements with large models on depth sensors; few test whether a *tiny* temporal model
  beats a frame model and whether it survives the move to a monocular webcam, with cost reported.

## 3 Data (0.5–1 page) + Table 1 (`report/tables/table1_dataset.tex`)
- UI-PRMD, Univ. of Idaho, https://webpages.uidaho.edu/ui-prmd/ (PDDL licence). The site returned HTTP 403 to us
  (Dec 2026); files obtained from the Internet Archive copies of the official zips.
- Used: Kinect v2, 30 Hz, 22 joints; m01 deep squat + m03 inline lunge; 10 healthy subjects;
  10 correct + 10 incorrect reps each → 400 reps (100/100 per movement). Labels = dataset `_inc` files.
- No per-error labels in UI-PRMD; "incorrect" = subject-chosen deviations.
- Rep length: median 82 frames (squat), 79.5 (lunge); range 53–179.
- Kinect positions are parent-relative offsets in local frames; we rebuilt absolute positions with forward
  kinematics (angle order verified: feet drift 2.7 cm vs 6.3 cm for the next-best of 72 conventions).
- Split: 5 subject-grouped folds; test/val pairs [6,7], [1,8], [3,4], [5,10], [2,9]; train = remaining 6.
  No subject in two roles in a fold. Normalisation from training subjects only. `data/processed/splits.json`.
- Features (v2): per frame 12 measures + 12 velocities = 24 — knee angles L/R, hip angles L/R, trunk inclination,
  pelvis tilt, knee-to-midline drift L/R, stance gap, hip height, front-knee forward, ankle width
  (distances in torso lengths, body-aligned frame). Each rep resampled to 60 frames.
- Own data: 44 webcam reps of one team member (squats, a few lunges), saved as skeletons only — pilot, not training.

## 4 Methodology (2 pages) + Fig. 1 (`report/figures/fig1_architecture.pdf`)
- M0 (baseline): MLP 24→64→64, ReLU, dropout 0.4, two heads; trained per frame, rep score = mean of frame logits.
  5,955 params.
- M1 (strong reference / DL modification = temporal modelling): 2-layer LSTM, hidden 64, dropout 0.4, last hidden
  state → heads (exercise 2-way, form 1 logit). 56,515 params.
- M2 (ours / efficiency technique): M1 + post-training dynamic INT8 quantisation of LSTM and Linear layers
  (PyTorch `quantize_dynamic`). Same 56,515 params, int8 weights.
- Extra: tiny TCN, depthwise-separable dilated convs (16 channels): 2,051 params.
- Loss: cross-entropy (exercise) + binary cross-entropy (form). Adam, lr 1e-3, weight decay 1e-4, batch 32,
  ≤ 150 epochs, early stopping on validation macro-F1 (patience 20), gradient clipping 5.
- Model selection: grid hidden {32, 64} × dropout {0.2, 0.4} (TCN: channels {16, 32}), chosen by mean validation
  macro-F1 at seed 0; picked: M0/M1 hidden 64, dropout 0.4; TCN 16 ch, dropout 0.2. Test folds never used.
- Seeds 0, 1, 2 → 15 runs per model. Mean best epoch: M0 19.5, M1 31.1, TCN 19.9.
- Hardware (all v2 numbers): Windows 11 laptop, Intel CPU (Family 6 Model 183), Python 3.12, PyTorch 2.15 CPU,
  quantisation engine oneDNN. Latency: batch 1, 1 thread, interleaved round-robin timing, 2,000 calls, median.
- App: MediaPipe Pose Landmarker → knee-angle state machine (stand > 155°, start < 145°, bottom < 125°,
  partial reps not counted) → M2 → separate rule-based cues (thresholds from UI-PRMD clinical criteria).

## 5 Results & Discussion (2–3 pages)
Table 2 (`table2_main.tex`), Table 3 (`table3_ablation.tex`), Table 4 (`table4_iterations.tex`), Fig. 2 (curves +
confusion), Fig. 3 (quality vs latency), Fig. 4 (ablation), Fig. 5 (per subject).

| | M0 | M1 | M2 | TCN |
|---|---|---|---|---|
| Macro-F1 % | 73.9 ± 9.5 | 68.6 ± 8.1 | 68.6 ± 8.4 | 70.2 ± 10.9 |
| Accuracy % | 74.7 ± 9.4 | 69.8 ± 7.4 | 69.8 ± 7.7 | 71.2 ± 10.3 |
| Precision (macro) % | 78.4 | 73.2 | 73.2 | 73.7 |
| Exercise acc. % | 99.8 | 99.4 | 99.3 | 99.6 |
| Params | 5,955 | 56,515 | 56,515 | 2,051 |
| Size MB | 0.027 | 0.230 | 0.066 | 0.022 |
| Latency b=1 ms | 0.10 | 0.55 | 5.02 | 0.76 |
| ms/rep b=64 | 0.018 | 0.152 | 0.249 | 0.060 |

Paired tests (15 fold×seed pairs, Wilcoxon two-sided):
- M1 − M0: −5.3 points, M1 wins 2/15, p = 0.003 → **H1 rejected** (significant in the opposite direction).
- M2 − M1: −0.02 points, 10/15 identical, p = 0.69 → no accuracy cost from INT8.
- M2 − M0: −5.3 points, p = 0.007 → M2 does not beat M0.
- Shuffled frames − M1: **+4.0**, 12/15, p = 0.03 → temporal ORDER does not help here.
- M1 − no-velocity M1: +6.4, 9/15, p = 0.11 → velocities carry information (not significant).
- TCN − M1: +1.6, p = 0.45; TCN − M0: −3.7, p = 0.10.
- **H2 partly supported**: size 28.6% of M1 ✔, F1 drop 0.02 ✔, faster ✘ (9.1× slower at b=1, 1.6× slower at b=64),
  beats M0 ✘.

Why (discussion points):
- UI-PRMD errors are posture extremes visible in single frames (squat depth: correct 54° vs incorrect 77° knee;
  trunk lean 32° vs 43°), so per-frame evidence suffices; 240 training reps per fold are too few for a 56k-param
  LSTM — validation loss rises after ~10 epochs (Fig. 2).
- INT8 dynamic quantisation stores weights in int8 (size −71%) but quantises activations on the fly; for a
  model this small the overhead dominates on a laptop CPU. Engine matters: on Colab (fbgemm, v1) INT8 was 2.7×
  slower at b=1 but 24% faster per rep at b=64.
- Pruning (50% magnitude, unstructured) keeps dense tensors: no size or speed change, F1 −0.1.
- Error analysis (M2): accuracy squat correct 65.7%, squat incorrect 78.0%, lunge correct 63.3%, lunge incorrect
  72.3% → more false alarms on correct reps. Confusion (sum of 15 runs): true correct → 387 correct / 213 incorrect;
  true incorrect → 149 correct / 451 incorrect. Per subject: M1 ranges 45% (subject 5) to 96% (subject 10).
- Iteration v1 → v2 (Table 4): v1 with raw joint coordinates: M0 73.0, M1 71.3, M2 71.4. On webcam reps v1 called
  16/16 squats "lunge": hip coordinates (Kinect hip joints near the spine, MediaPipe at the pelvis) and arm
  coordinates (UI-PRMD has arms raised) were 4–5 SD outside training data. v2 fixed recognition (43/44 squats).
- Live webcam pilot (44 reps, one person): form P(incorrect) 0.93–0.96 for every rep → no transfer of the form
  verdict. Diagnostics: through the exact app code, held-out UI-PRMD reps reach 82% form accuracy (correct squats
  P ≈ 0.24, incorrect ≈ 0.75); INT8 = float to ±0.001; cutting reps like the live counter gives 80% → not a
  pipeline bug. Main shift: trunk inclination from a monocular camera (live median 56° vs 32° correct / 43°
  incorrect in UI-PRMD) and a clinical deep-squat standard.

## 6 Conclusion & Future Work (0.5 page)
- Main finding (2 lines): a 6k-parameter frame MLP beats a 56k-parameter LSTM on UI-PRMD form classification;
  INT8 cuts size by 71% at no accuracy cost but slows a tiny LSTM on a laptop CPU.
- Limitations: 10 healthy subjects; rehab protocol ≠ gym technique; binary labels, no per-error labels;
  Kinect → webcam domain gap; one-person pilot; push-ups not covered; cues are not medical advice.
- Next steps: collect labelled webcam reps for fine-tuning/calibration; per-error labels; static INT8 or
  quantisation-aware training; side-view camera protocol; more subjects.

## Individual Contributions (one line per member, must match GitHub commits)
- [Name 1]: …   [Name 2]: …   [Name 3]: …   ← each person commits their own parts.

## AI-Use Statement (must be honest and specific)
Template to adapt: "We used Claude (Anthropic) to help plan the project, write and debug code (data pipeline,
models, training, app), run analyses and draft this fact sheet, the figures and LaTeX tables. All report text was
written by the team; AI-generated text is below 25% and limited to [list, e.g. table captions]. Every number was
checked against the result files in the repository. Gemini was used for video scenes." Adjust to what you actually did.
