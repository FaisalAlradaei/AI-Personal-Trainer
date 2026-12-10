"""Write SYNTHETIC files in the UI-PRMD Kinect format, only to test the pipeline code.

These are fake numbers. Never train on them, never report results from them.
Usage: python -m tests.make_dummy_uiprmd --out /tmp/dummy_uiprmd
"""
import argparse
from pathlib import Path

import numpy as np

from src.data.skeleton import KINECT_PARENTS, N_KINECT

# rough standing pose, absolute, mm, Y up
STAND = np.array([
    [0, 1000, 0], [0, 1100, 0], [0, 1300, 0], [0, 1450, 0], [0, 1550, 0], [0, 1650, 0],
    [-80, 1400, 0], [-180, 1400, 0], [-200, 1120, 0], [-210, 870, 0],
    [80, 1400, 0], [180, 1400, 0], [200, 1120, 0], [210, 870, 0],
    [-100, 950, 0], [-110, 520, 0], [-110, 90, 0], [-110, 20, 120],
    [100, 950, 0], [110, 520, 0], [110, 90, 0], [110, 20, 120],
], dtype=float)


def squat_episode(T, depth, rng):
    t = np.linspace(0, 1, T)
    s = depth * np.sin(np.pi * t)                       # 0 -> depth -> 0
    X = np.repeat(STAND[None], T, 0) + rng.normal(0, 3, (T, N_KINECT, 3))
    X[:, :15, 1] -= 400 * s[:, None]                    # upper body + hips go down
    X[:, [18], 1] -= 400 * s[:, None]
    X[:, [15, 19], 2] += 250 * s[:, None]               # knees forward
    return X


def to_world_offsets(X):
    out = X.copy()
    for j, p in enumerate(KINECT_PARENTS):
        if p != -1:
            out[:, j] = X[:, j] - X[:, p]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for folder, suffix, depth in (("Segmented Movements", "", 1.0), ("Incorrect Segmented Movements", "_inc", 0.4)):
        d = args.out / "Kinect" / "Positions" / folder
        d.mkdir(parents=True, exist_ok=True)
        for m in (1, 3):
            for s in range(1, 11):
                for e in range(1, 11):
                    if m == 3 and s == 3 and e == 10 and suffix:  # simulate one missing file
                        continue
                    X = squat_episode(int(rng.integers(60, 120)), depth, rng)
                    np.savetxt(d / f"m{m:02d}_s{s:02d}_e{e:02d}_positions{suffix}.txt",
                               to_world_offsets(X).reshape(len(X), -1), delimiter=",", fmt="%.4f")
    print(f"Synthetic UI-PRMD-format files written to {args.out}")


if __name__ == "__main__":
    main()
