# AI Personal Trainer: Exercise Form Classification with a Tiny Temporal Model

CS4085 Deep Learning, Effat University, Fall 2026. Supervisor: Dr Naila Marir.
Team: Faisal Yahya, Nadine Elhaddad · Video demo: https://youtu.be/jmTf_IKQI0w

A webcam app that counts squats and inline lunges, classifies each repetition as correct or incorrect with
a small frame-level MLP (M0) trained on the UI-PRMD movement dataset, and gives rule-based technique cues.

```
Webcam / video → OpenCV → MediaPipe Pose (33 landmarks) → 12 shared joints → body-frame normalisation
→ repetition counter (knee-angle state machine) → 60-frame repetition → 24 domain-robust features → M0 (frame MLP; M1/M2 are compared offline)
→ correct / incorrect  +  rule-based cues (depth, trunk, knee alignment, balance) → Streamlit
```

## Research question and models

Can temporal modelling improve exercise-form classification over a frame-based model, and can the improved
model be compressed for CPU inference without losing that improvement?

| Model | Definition | Role |
| --- | --- | --- |
| M0 | Frame-level MLP, logits averaged over the repetition | Baseline: no temporal order |
| M1 | M0's task with a 2-layer LSTM over the 60-frame repetition | Deep-learning modification: temporal modelling |
| M2 | M1 + post-training dynamic INT8 quantisation (LSTM + Linear) | Efficiency technique |

Ablations: M1 with shuffled frame order · M1 without velocity features · INT8 on Linear layers only ·
50% magnitude pruning (± INT8). Extra: tiny depthwise-separable temporal CNN. Revision: the shuffle test without velocities, a small LSTM (about M0 size), and logistic regression / random forest baselines.

**H1:** M1 improves form macro-F1 over M0 by ≥ 5 points. **H2:** M2 is ≤ 50% of M1's size and faster on CPU,
loses ≤ 1 F1 point against M1, and still beats M0. Targets are exploratory.


## Results (v2 features, laptop CPU; same numbers as the paper and poster)

Subject-grouped 5-fold CV x 3 seeds (15 runs per model). Paired tests are two-sided Wilcoxon over the
10 test subjects (and over the 5 fold means), because the 15 runs reuse the same subjects.

| Model | Form macro-F1 (%) | Params | Size (MB) | Latency b=1 (ms) |
|---|---|---|---|---|
| M0 frame MLP (used in the app) | 73.9 ± 9.5 | 5,955 | 0.027 | 0.10 |
| M1 LSTM 2x64 | 68.6 ± 8.1 | 56,515 | 0.230 | 0.55 |
| M2 = M1 + dynamic INT8 | 68.6 ± 8.4 | 56,515 | 0.066 | 5.02 |
| Small LSTM 2x16 | 66.3 ± 8.2 | 4,915 | 0.024 | 0.26* |
| Logistic regression (96 summary stats) | 74.2 ± 15.2 | 97 | - | - |
| Random forest (96 summary stats) | 73.7 ± 8.5 | - | - | - |

*second timing session (M0/M1/M2 took 0.08/0.44/4.03 ms there).

- M1 vs M0: -5.8 points per subject, M1 better for 2 of 10 subjects (p = 0.02 over subjects, 0.06 over fold means).
- M2 vs M1: no difference found (p = 1.0); M2 is 71% smaller but 9x slower at batch 1.
- Shuffling frame order did not hurt M1, with or without velocity features (p = 0.16 and 0.20).
- Webcam pilot (one person, 44 unlabelled squats, median 15 frames vs about 80 in UI-PRMD): the form
  output is almost constant (M2 0.93-0.96, M0 0.48-0.59), so the form verdict does not transfer to webcam.

Reproduce: `python -m src.training.revision`, `python -m src.training.baselines`,
`python -m src.reporting.stats_per_subject` (outputs in `results/revision/`).

## Features (v2) and the first iteration (v1)

Per frame, 12 measures that mean the same in Kinect and MediaPipe skeletons, plus their frame-to-frame change
(24 features): left/right knee and hip angles, trunk inclination, pelvis tilt, left/right knee drift towards the
midline, front-back foot gap (stance), hip height above the ankles (depth), front knee ahead of its ankle, and
foot width. Distances are in torso lengths in a body-aligned frame, so camera angle, distance and units cancel.

Iteration 1 used 52 features (36 raw joint coordinates + angles + velocities). Live webcam tests showed its hip
and arm coordinates were 4–5 SD outside the training data (different hip-joint definitions; UI-PRMD's raised
arms), and every live squat was called a lunge. v2 replaced them. v1 results are kept in `results/v1_full52/`.

## Data and evaluation protocol

- UI-PRMD (Vakanski et al., 2018), Kinect v2 skeletons: m01 deep squat, m03 inline lunge; 10 healthy subjects;
  correct and incorrect repetitions (labels from the dataset). Download steps: [data/README.md](data/README.md).
- Subject-grouped 5-fold cross-validation (test 2 subjects, validation 2, train 6) × 3 seeds = 15 runs per model.
  Folds are saved in `data/processed/splits.json`. Test subjects are never used for training, early stopping
  or model selection. Normalisation statistics come from the training subjects of each fold.
- Hyper-parameters chosen by mean validation macro-F1 (seed 0), same grid size for every model.
- Latency: batch 1, one repetition, CPU, 1 thread, 50 warm-up + 2,000 timed runs (10 rounds x 200, interleaved across models), median and IQR.
- Cross-domain pilot on the team's own webcam clips: [data/annotation_protocol.md](data/annotation_protocol.md).

## Setup

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q          # 13 tests, no data needed
```

## Reproduce every table and figure

The easiest route is `notebooks/run_all_colab.ipynb` on Google Colab (CPU runtime, about 1 hour).
Locally, from the repo root:

| Step | Command | Output |
| --- | --- | --- |
| 1. Inspect data | `python -m src.data.inspect_uiprmd --root data/raw/UI-PRMD` | `results/tables/phase1_inspection_report.txt`, `results/figures/skeleton_storage_check.png` |
| 2. Preprocess | `python -m src.data.preprocessing --root data/raw/UI-PRMD` | `data/processed/` + `results/tables/table1_dataset_statistics.csv` |
| 3. Overfit check | `python -m tests.overfit_one_batch` | console |
| 4. Model selection | `python -m src.training.train select` | `results/experiment_logs/grid_search.csv`, `selected_configs.json` |
| 5. Experiments | `python -m src.training.train main` | `results/experiment_logs/runs.csv`, `predictions.csv`, `histories.json` |
| 6. Analysis | `python -m src.training.evaluate` | Tables 2–3 (`.csv` + `.tex`), figures, `results/summary.json` |
| 7. App model | `python -m src.training.train deploy` | `models/deploy/` |
| 8. Webcam pilot | `python -m src.training.evaluate_webcam` | `results/tables/webcam_pilot_*.csv/json` |

## Run the app

```
streamlit run app/streamlit_app.py
```

Needs `models/deploy/m0_state.pt` + `m0_config.json` (M0, created by `python -m src.training.revision`) or `m1_state.pt` + `deploy_config.json` (M1/M2, from step 7). The MediaPipe pose
model downloads automatically on first run. Pages: Home, Live workout (webcam or uploaded video), Workout summary,
Model comparison.

## Repository layout

```
src/data/        skeleton mapping, Kinect conversion, inspection, features, preprocessing
src/models/      mlp.py (M0), lstm.py (M1), compression.py (M2 + ablations), temporal_cnn.py (extra)
src/training/    train.py, evaluate.py, evaluate_webcam.py
src/application/ repetition_counter.py, feedback.py, session.py, live_prediction.py
src/pose/        pose_extractor.py (MediaPipe Tasks)
app/             streamlit_app.py
tests/           unit tests, overfit-one-batch test, synthetic-data generators (never used for results)
results/         tables, figures, experiment logs (committed)
```

## Limitations

- Trained on Kinect v2 depth skeletons of 10 healthy adults performing rehabilitation-style movements; the app
  runs on MediaPipe estimates from an RGB webcam. The two skeletons differ (depth sensing vs monocular estimate),
  which is the main threat to live accuracy. It is measured, not assumed, by the webcam pilot.
- "Incorrect" repetitions in UI-PRMD are self-chosen errors with no per-error labels, so the network only predicts
  correct/incorrect. Specific cues come from rules.
- Push-ups are not in UI-PRMD: they are counted with rules only and were not evaluated.
- The app gives coaching cues, not medical or injury-prevention advice.

## Hardware

Recorded automatically in `results/summary.json` (`hardware`).

## References

- A. Vakanski, H. Jun, D. Paul, R. Baker. A data set of human body movements for physical rehabilitation exercises. *Data* 3(1):2, 2018.
- Y. Liao, A. Vakanski, M. Xian. A deep learning framework for assessing physical rehabilitation exercises. *IEEE TNSRE* 28(2):468–477, 2020.
