# Iteration 1: full 52-feature set (archived, superseded by v2)

First complete run (9 Dec 2026, Google Colab CPU): 36 body-frame joint coordinates + 8 angles + 8 velocities.
Same data, folds, seeds, models and protocol as v2.

Why it was replaced: on live MediaPipe webcam reps (16 squats, `live_webcam_reps_faisal/`), the model
called every squat a "lunge". Feature analysis showed the hip coordinates (Kinect places hip joints near
the spine, MediaPipe at the outer pelvis) and the arm coordinates (UI-PRMD always has arms raised)
were 4–5 SD outside the training distribution. v2 keeps only skeleton-robust measures.
The decision was based on the live-data distribution, not on test-set scores; both runs are reported.
