# Data

Datasets are **not** stored in this repository. Download them yourself into `data/raw/`.

## UI-PRMD (primary dataset)

- Source: University of Idaho, official site: https://webpages.uidaho.edu/ui-prmd/
- Paper: Vakanski, Jun, Paul, Baker (2018). *A Data Set of Human Body Movements for Physical Rehabilitation Exercises*. Data 3(1):2. doi:10.3390/data3010002
- License: Open Data Commons Public Domain Dedication and License (PDDL) v1.0
- Download "Segmented Movements" and "Incorrect Segmented Movements" and keep only the `Kinect/` folders.
- Access note (Dec 2026): the official site returned HTTP 403 to us (also from Google Colab). We obtained
  both zips from the Internet Archive's copies of the official files (web.archive.org, URLs
  `webpages.uidaho.edu/ui-prmd/Segmented%20Movements.zip` and `.../Incorrect%20Segmented%20Movements.zip`).
  Verified contents: 4000 Kinect files (10 movements x 10 subjects x 10 reps x correct/incorrect x positions/angles).

### Verified file format
- 66 comma-separated columns = 22 joints x (x, y, z); Kinect 30 Hz; units cm.
- Positions: waist absolute; every other joint is a FIXED offset in its parent's local frame (rest skeleton).
- Angles: per-joint rotation in degrees, columns x, y, z, composed as R = Rz Rx Ry (verified by keeping
  the feet planted in squats; see results/tables/euler_convention_check_top8.csv).
- Absolute positions are rebuilt by forward kinematics (`src/data/kinect_kinematics.py`, mode "local").

Unzip so the layout looks like this (folder names may differ slightly; the scripts search by file name):

```
data/raw/UI-PRMD/
└── Kinect/
    ├── Positions/ ... m01_s01_e01_positions.txt, m01_s01_e01_positions_inc.txt, ...
    └── Angles/    ... m01_s01_e01_angles.txt,    m01_s01_e01_angles_inc.txt, ...
```

Then run the inspection:

```
python -m src.data.inspect_uiprmd --root data/raw/UI-PRMD
```

### What we use

| Movement | Code | Used |
| --- | --- | --- |
| Deep squat | m01 | Yes |
| Inline lunge | m03 | Yes |
| Side lunge | m04 | Optional |
| All others (m02, m05–m10) | | No |

Labels: correct / incorrect per repetition (the `_inc` suffix). UI-PRMD has **no** per-error labels and **no** push-ups.

## Own webcam recordings (held-out test only)

Recorded by the team with consent; used only to measure cross-domain performance, never for training or tuning.
Annotation protocol: `data/annotation_protocol.md` (to be written on Day 1).

## Processed data

`data/processed/` is produced by the preprocessing scripts and is git-ignored.
