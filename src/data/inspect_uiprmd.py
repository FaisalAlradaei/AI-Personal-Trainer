"""Phase 1: inspect the downloaded UI-PRMD files before any preprocessing.

Usage:
    python -m src.data.inspect_uiprmd --root data/raw/UI-PRMD

What it does:
  1. Finds every episode file and builds an inventory (movement, subject, episode,
     correct/incorrect, sensor, positions/angles, frames, columns, NaNs).
  2. Reports counts, missing episodes, rep lengths and class balance.
  3. Tests how the Kinect positions are stored (absolute? parent-relative? which frame?).
  4. Plots one squat frame of the common 12-joint skeleton for each conversion,
     so you can SEE which conversion gives a human shape.

Outputs go to results/tables/ and results/figures/. Nothing is modified in data/.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .kinect_kinematics import relative_to_absolute
from .skeleton import (COMMON_BONES, COMMON_NAMES, KINECT_COMMON_IDX, KINECT_PARENTS,
                       MOVEMENTS, MOVEMENTS_IN_SCOPE, N_KINECT)

NAME_RE = re.compile(r"m(\d{2})_s(\d{2})_e(\d{2})_(positions|angles)(_inc)?", re.IGNORECASE)


def build_inventory(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        m = NAME_RE.search(f.name)
        if not m:
            continue
        path_str = str(f).lower()
        sensor = "kinect" if "kinect" in path_str else "vicon" if "vicon" in path_str else "unknown"
        try:
            arr = np.loadtxt(f, delimiter=",", ndmin=2)
            n_frames, n_cols, n_nan, err = arr.shape[0], arr.shape[1], int(np.isnan(arr).sum()), ""
        except Exception as e:  # keep going, report the broken file
            n_frames = n_cols = n_nan = -1
            err = str(e)[:120]
        rows.append(dict(
            path=str(f.relative_to(root)), sensor=sensor, kind=m.group(4).lower(),
            movement=int(m.group(1)), subject=int(m.group(2)), episode=int(m.group(3)),
            label="incorrect" if m.group(5) else "correct",
            n_frames=n_frames, n_cols=n_cols, n_nan=n_nan, error=err,
        ))
    return pd.DataFrame(rows)


def missing_episodes(inv: pd.DataFrame, sensor="kinect", kind="positions") -> pd.DataFrame:
    have = set(inv.query("sensor == @sensor and kind == @kind")
               [["movement", "subject", "episode", "label"]].itertuples(index=False, name=None))
    miss = []
    for mv in sorted(inv.movement.unique()):  # only movements that were downloaded
        for s in range(1, 11):
            for e in range(1, 11):
                for lab in ("correct", "incorrect"):
                    if (mv, s, e, lab) not in have:
                        miss.append(dict(movement=mv, subject=s, episode=e, label=lab))
    return pd.DataFrame(miss, columns=["movement", "subject", "episode", "label"])


def load_joints(root: Path, rel_path: str) -> np.ndarray:
    arr = np.loadtxt(root / rel_path, delimiter=",", ndmin=2)
    assert arr.shape[1] == N_KINECT * 3, f"{rel_path}: {arr.shape[1]} columns, expected {N_KINECT * 3}"
    return arr.reshape(len(arr), N_KINECT, 3)


def _cv(x, axis=0):
    """coefficient of variation: std / mean (0 = perfectly constant)."""
    return np.std(x, axis=axis) / (np.mean(x, axis=axis) + 1e-9)


def storage_tests(P: np.ndarray) -> dict:
    """P: (T, 22, 3) raw Kinect positions of one episode.
    A bone length must stay constant over time. Whichever reading keeps it constant is right."""
    cv_if_absolute, cv_if_relative, dir_dev = [], [], []
    leg_joints = {15, 16, 19, 20}  # knees and ankles: their bones ROTATE a lot in squats/lunges
    for j, p in enumerate(KINECT_PARENTS):
        if p == -1:
            continue
        cv_if_absolute.append(np.median(_cv(np.linalg.norm(P[:, j] - P[:, p], axis=-1))))
        off = P[:, j]
        cv_if_relative.append(np.median(_cv(np.linalg.norm(off, axis=-1))))
        if j not in leg_joints:
            continue
        unit = off / (np.linalg.norm(off, axis=-1, keepdims=True) + 1e-9)
        mean_dir = unit.mean(0)
        mean_dir /= np.linalg.norm(mean_dir) + 1e-9
        dir_dev.append(np.percentile(np.degrees(np.arccos(np.clip(unit @ mean_dir, -1, 1))), 95))
    return dict(bone_cv_if_absolute=float(np.median(cv_if_absolute)),
                bone_cv_if_relative=float(np.median(cv_if_relative)),
                offset_direction_change_deg_p95=float(np.median(dir_dev)))


def decide_storage_mode(root: Path, scope: pd.DataFrame):
    """Run storage_tests on up to 20 correct in-scope episodes. Returns (medians, mode, verdict).
    mode: "raw" (already absolute), "world" or "local" (see kinect_kinematics)."""
    # correct reps have the full range of motion, so limb bones visibly rotate
    pool = scope[scope.label == "correct"] if (scope.label == "correct").any() else scope
    pool = pool.sample(min(20, len(pool)), random_state=0)
    med = pd.DataFrame([storage_tests(load_joints(root, p)) for p in pool.path]).median()
    if med.bone_cv_if_absolute < med.bone_cv_if_relative:
        return med, "raw", "Positions look ABSOLUTE already -> no conversion needed (mode='raw')."
    if med.offset_direction_change_deg_p95 < 10:
        return med, "local", ("Positions are parent-relative offsets in the PARENT'S LOCAL FRAME "
                              "(offset direction barely changes) -> mode='local' (needs angle files).")
    return med, "world", ("Positions are parent-relative offsets in the WORLD FRAME "
                          "(direction changes as limbs move) -> mode='world'.")


def plot_frame(ax_front, ax_side, J, title):
    """J: (12, 3) common joints. Kinect convention: Y up."""
    idx = {n: i for i, n in enumerate(COMMON_NAMES)}
    for ax, (a, b), name in ((ax_front, (0, 1), "front (x-y)"), (ax_side, (2, 1), "side (z-y)")):
        for u, v in COMMON_BONES:
            ax.plot(J[[idx[u], idx[v]], a], J[[idx[u], idx[v]], b], "-o", ms=3,
                    color="tab:blue" if u.startswith("l_") or v.startswith("l_") else "tab:orange")
        ax.set_aspect("equal")
        ax.set_title(f"{title}\n{name}", fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", default=Path("results"), type=Path)
    args = ap.parse_args()
    tables, figs = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    report = []

    inv = build_inventory(args.root)
    if inv.empty:
        raise SystemExit(f"No UI-PRMD episode files found under {args.root}. Check the path.")
    inv.to_csv(tables / "dataset_inventory.csv", index=False)
    report.append(f"Files found: {len(inv)}; unreadable: {(inv.n_frames < 0).sum()}")
    report.append(f"Column counts seen: {sorted(inv.n_cols.unique().tolist())} (Kinect expects 66)")
    report.append(f"Files with NaNs: {(inv.n_nan > 0).sum()}")

    counts = (inv.groupby(["sensor", "kind", "movement", "label"]).size()
              .unstack("label", fill_value=0).reset_index())
    counts["movement_name"] = counts.movement.map(MOVEMENTS)
    counts.to_csv(tables / "dataset_counts.csv", index=False)
    report.append("\nEpisodes per sensor/kind/movement:\n" + counts.to_string(index=False))

    kin = inv.query("sensor == 'kinect' and kind == 'positions' and n_frames > 0")
    miss = missing_episodes(inv)
    miss.to_csv(tables / "missing_kinect_episodes.csv", index=False)
    in_scope_miss = miss[miss.movement.isin(MOVEMENTS_IN_SCOPE)]
    report.append(f"\nMissing Kinect position episodes (downloaded movements): {len(miss)}; "
                  f"in scope (m01, m03): {len(in_scope_miss)}")

    scope = kin[kin.movement.isin(MOVEMENTS_IN_SCOPE)]
    if not scope.empty:
        length_stats = scope.groupby(["movement", "label"]).n_frames.describe()[["count", "min", "50%", "max"]]
        length_stats.to_csv(tables / "rep_length_stats.csv")
        report.append("\nRep length in frames (Kinect 30 Hz), in scope:\n" + length_stats.to_string())
        bal = scope.groupby(["movement", "label"]).size().unstack(fill_value=0)
        report.append("\nClass balance in scope:\n" + bal.to_string())
        per_subj = scope.groupby(["subject", "label"]).size().unstack(fill_value=0)
        per_subj.to_csv(tables / "episodes_per_subject.csv")
        report.append("\nEpisodes per subject, in scope:\n" + per_subj.to_string())

        med, mode, verdict = decide_storage_mode(args.root, scope)
        report.append("\nKinect position storage test (median over episodes):\n" + med.to_string())
        report.append("VERDICT: " + verdict + "  Confirm with the skeleton plot.")

        # --- skeleton plots of the deepest frame of one squat ---
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sq = scope[(scope.movement == 1) & (scope.label == "correct")]
        sample = (sq if not sq.empty else scope).iloc[0]
        P = load_joints(args.root, sample.path)
        candidates = {"raw (as stored)": P, "world-frame offsets": relative_to_absolute(P, mode="world")}
        ang_path = Path(sample.path.replace("Positions", "Angles").replace("positions", "angles"))
        if (args.root / ang_path).exists():
            A = load_joints(args.root, str(ang_path))
            candidates["local-frame offsets"] = relative_to_absolute(P, A, mode="local")
        fig, axes = plt.subplots(2, len(candidates), figsize=(4 * len(candidates), 8))
        axes = np.array(axes).reshape(2, -1)
        for k, (name, X) in enumerate(candidates.items()):
            C = X[:, KINECT_COMMON_IDX]
            frame = int(np.argmin(C[:, [6, 7], 1].mean(1)))  # lowest hips = bottom of squat
            plot_frame(axes[0, k], axes[1, k], C[frame], f"{name}, frame {frame}")
        fig.suptitle(f"{Path(sample.path).name}\nWhich version looks like a person at the bottom of a squat?", fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / "skeleton_storage_check.png", dpi=120)
        report.append(f"\nSkeleton plot: {figs / 'skeleton_storage_check.png'} "
                      f"(suggested mode: {mode})")

    text = "\n".join(report)
    (tables / "phase1_inspection_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
