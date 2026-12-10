# Annotation protocol: own webcam recordings (held-out, cross-domain test)

Purpose: measure how the UI-PRMD-trained model and the repetition counter behave on real
MediaPipe webcam input. These clips are **never** used for training, tuning or threshold choice.

## Setup
- Phone or laptop camera at hip height, 2–3 m away, whole body in frame, good lighting, plain background.
- Landscape, 30 FPS, at least 720p.
- Record each clip from the **side** (left side to camera). If time allows, repeat facing the camera.
- Participants: team members only, who consent to being recorded. No faces need to appear in the final video.

## One clip = one person × one exercise × one label
Each clip contains **5 repetitions of the same kind**, starting and ending standing, with a 1–2 s pause between reps.

| Clip label | How to perform it | Based on UI-PRMD criterion |
| --- | --- | --- |
| `correct` | Controlled rep, upright trunk, thighs at least parallel (squat) / back knee close to floor (lunge) | — |
| `incorrect-depth` | Stop well above parallel | "unable to squat past parallel" |
| `incorrect-trunk` | Lean the torso clearly forward | "trunk flexion > 30°" / "not upright" |
| `incorrect-knees` | Let the knees cave inward (record facing the camera) | "knee valgus collapse" |

Lunges = inline (static) lunge, as in UI-PRMD m03: step forward, lower, return.

## File naming
`<exercise>_<label>_<person>_<view>.mp4`, e.g. `squat_incorrect-depth_p2_side.mp4`.
Put clips in `data/webcam/` (git-ignored) and list them in `data/webcam/labels.csv`:

```
file,exercise,label,person,view,reps_performed
squat_correct_p1_side.mp4,squat,correct,p1,side,5
```

The person filming checks each clip immediately and re-records it if a rep did not match its label.
`reps_performed` is counted by the person filming (ground truth for the counter).

## What is reported
`python -m src.training.evaluate_webcam` gives: counter accuracy (detected vs performed reps), form
accuracy and macro-F1 of M2 on detected reps (each rep inherits its clip's label), and how often each
rule-based cue fired per clip label. Results are labelled as a small cross-domain pilot (3 people),
not a benchmark.
