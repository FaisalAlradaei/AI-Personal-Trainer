"""Phase 2: turn UI-PRMD Kinect episodes into model-ready repetitions + subject-grouped folds.

Usage:
    python -m src.data.preprocessing --root data/raw/UI-PRMD [--mode auto|raw|world|local]

Outputs:
    data/processed/uiprmd_T60.npz      X (N, 60, F) float32 (F = 24 for robust24, 52 for full52), y_form, y_ex, subject, movement, episode
    data/processed/meta.csv            one row per repetition (path, labels, frames)
    data/processed/splits.json         5 subject-grouped folds (train/val/test subjects)
    results/tables/table1_dataset_statistics.csv

Labels:
    y_form: 1 = incorrect (file has "_inc"), 0 = correct      <- from the dataset, not invented
    y_ex:   0 = deep squat (m01), 1 = inline lunge (m03)[, 2 = side lunge (m04) with --with-side-lunge]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import DEFAULT_FEATURE_SET, FEATURE_SETS, T_DEFAULT, rep_features_set
from .inspect_uiprmd import build_inventory, decide_storage_mode, load_joints
from .kinect_kinematics import relative_to_absolute
from .skeleton import KINECT_COMMON_IDX, MOVEMENTS

SPLIT_SEED = 42
MAX_NAN_FRACTION = 0.2
MIN_FRAMES = 10


def make_folds(subjects, n_folds=5, seed=SPLIT_SEED):
    """Subject-grouped folds. Fold k: test = group k, val = group k+1, train = the rest."""
    subs = np.array(sorted(set(int(s) for s in subjects)))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    groups = [sorted(g.tolist()) for g in np.array_split(subs, n_folds)]
    folds = []
    for k in range(n_folds):
        test, val = groups[k], groups[(k + 1) % n_folds]
        train = sorted(s for s in subs.tolist() if s not in test and s not in val)
        folds.append({"fold": k, "train": train, "val": val, "test": test})
    return folds


def check_folds(folds):
    for f in folds:
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        assert not (tr & va or tr & te or va & te), f"subject leakage in fold {f['fold']}"
    tests = [s for f in folds for s in f["test"]]
    assert len(tests) == len(set(tests)), "a subject is tested twice"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/processed"), type=Path)
    ap.add_argument("--tables", default=Path("results/tables"), type=Path)
    ap.add_argument("--mode", default="auto", choices=["auto", "raw", "world", "local"])
    ap.add_argument("--T", default=T_DEFAULT, type=int)
    ap.add_argument("--with-side-lunge", action="store_true")
    ap.add_argument("--features", default=DEFAULT_FEATURE_SET, choices=list(FEATURE_SETS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)

    movements = [1, 3] + ([4] if args.with_side_lunge else [])
    ex_index = {m: i for i, m in enumerate(movements)}
    inv = build_inventory(args.root)
    pos = inv.query("sensor == 'kinect' and kind == 'positions' and n_frames > 0")
    pos = pos[pos.movement.isin(movements)].sort_values(["movement", "subject", "label", "episode"])
    if pos.empty:
        raise SystemExit("No Kinect position files for the selected movements were found.")
    angles = inv.query("sensor == 'kinect' and kind == 'angles' and n_frames > 0")
    ang_lookup = {(r.movement, r.subject, r.episode, r.label): r.path for r in angles.itertuples()}

    mode = args.mode
    if mode == "auto":
        _, mode, verdict = decide_storage_mode(args.root, pos)
        print("Storage test:", verdict)
    print(f"Using conversion mode: {mode}")

    X, rows, skipped = [], [], []
    for r in pos.itertuples():
        P = load_joints(args.root, r.path)
        nan_frac = np.isnan(P).any(axis=(1, 2)).mean()
        if len(P) < MIN_FRAMES or nan_frac > MAX_NAN_FRACTION:
            skipped.append((r.path, f"frames={len(P)} nan_frac={nan_frac:.2f}"))
            continue
        if mode == "raw":
            A = P
        elif mode == "world":
            A = relative_to_absolute(P, mode="world")
        else:
            key = (r.movement, r.subject, r.episode, r.label)
            if key not in ang_lookup:
                skipped.append((r.path, "no angles file for local mode"))
                continue
            A = relative_to_absolute(P, load_joints(args.root, ang_lookup[key]), mode="local")
        X.append(rep_features_set(A[:, KINECT_COMMON_IDX], T=args.T, feature_set=args.features))
        rows.append(dict(path=r.path, movement=r.movement, movement_name=MOVEMENTS[r.movement],
                         subject=r.subject, episode=r.episode, label=r.label,
                         y_form=int(r.label == "incorrect"), y_ex=ex_index[r.movement],
                         n_frames=r.n_frames))
    X = np.stack(X).astype(np.float32)
    meta = pd.DataFrame(rows)
    assert np.isfinite(X).all(), "non-finite features after preprocessing"

    folds = make_folds(meta.subject)
    check_folds(folds)
    np.savez_compressed(args.out / f"uiprmd_T{args.T}.npz", X=X,
                        y_form=meta.y_form.values, y_ex=meta.y_ex.values,
                        subject=meta.subject.values, movement=meta.movement.values,
                        episode=meta.episode.values)
    meta.to_csv(args.out / "meta.csv", index=False)
    json.dump({"split_seed": SPLIT_SEED, "conversion_mode": mode, "T": args.T,
               "movements": movements, "feature_set": args.features,
               "feature_names": FEATURE_SETS[args.features]["names"],
               "ablation_subset": FEATURE_SETS[args.features]["subset"], "folds": folds},
              open(args.out / "splits.json", "w"), indent=2)
    pd.DataFrame(skipped, columns=["path", "reason"]).to_csv(args.out / "skipped.csv", index=False)

    t1 = (meta.groupby("movement_name")
          .agg(subjects=("subject", "nunique"), reps=("y_form", "size"),
               correct=("y_form", lambda s: int((s == 0).sum())),
               incorrect=("y_form", "sum"),
               median_frames=("n_frames", "median"), min_frames=("n_frames", "min"),
               max_frames=("n_frames", "max"))
          .reset_index())
    t1.to_csv(args.tables / "table1_dataset_statistics.csv", index=False)
    print(t1.to_string(index=False))
    print(f"\nX: {X.shape}  skipped: {len(skipped)}  folds: {[f['test'] for f in folds]}")


if __name__ == "__main__":
    main()
