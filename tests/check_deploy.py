"""Diagnostic: is the live app path correct?

Runs the DEPLOYED model through the exact code the app uses (LivePredictor.classify) on
1) UI-PRMD reps of the deploy model's validation subjects (never trained on), and
2) the live webcam reps saved in results/live_debug/.
Both the INT8 (M2, what the app runs) and float (M1) versions are checked.
If UI-PRMD correct and incorrect reps get clearly different P(incorrect), the live path is
sound and a constant live output is a domain gap. If not, the app path is broken.

Usage: python -m tests.check_deploy --root data/raw/UI-PRMD
Writes results/tables/deploy_check.txt
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from src.application.live_prediction import LivePredictor
from src.data.inspect_uiprmd import build_inventory, load_joints
from src.data.kinect_kinematics import relative_to_absolute
from src.data.skeleton import KINECT_COMMON_IDX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/UI-PRMD", type=Path)
    args = ap.parse_args()
    out = []
    say = lambda s="": (print(s), out.append(s))
    q, f = LivePredictor("models/deploy", quantize=True), LivePredictor("models/deploy", quantize=False)
    cfg = json.load(open("models/deploy/deploy_config.json"))
    val = cfg.get("val_subjects", [1, 8])
    say(f"deploy feature_set={q.feature_set}  n_features={cfg['n_features']}  val subjects={val}")

    inv = build_inventory(args.root)
    pos = inv.query("sensor == 'kinect' and kind == 'positions' and n_frames > 0")
    ang = {(r.movement, r.subject, r.episode, r.label): r.path
           for r in inv.query("sensor == 'kinect' and kind == 'angles'").itertuples()}
    pos = pos[pos.movement.isin([1, 3]) & pos.subject.isin(val)]
    res = []
    for r in pos.itertuples():
        P = relative_to_absolute(load_joints(args.root, r.path),
                                 load_joints(args.root, ang[(r.movement, r.subject, r.episode, r.label)]),
                                 mode="local")[:, KINECT_COMMON_IDX]
        for name, m in (("int8", q), ("float", f)):
            ex, p, _, _ = m.classify(P)
            res.append((name, r.movement, r.label, ex, p))
    say("\n1) UI-PRMD held-out reps through the app path (mean P(incorrect), [min..max], accuracy):")
    for name in ("int8", "float"):
        for mv in (1, 3):
            for lab in ("correct", "incorrect"):
                ps = np.array([p for n, m_, l, e, p in res if n == name and m_ == mv and l == lab])
                say(f"  {name:5s} m{mv:02d} {lab:9s} n={len(ps):2d}  P={ps.mean():.2f} [{ps.min():.2f}..{ps.max():.2f}]")
        ys = np.array([l == "incorrect" for n, m_, l, e, p in res if n == name])
        pr = np.array([p >= 0.5 for n, m_, l, e, p in res if n == name])
        exok = np.mean([(e == "squat") == (m_ == 1) for n, m_, l, e, p in res if n == name])
        say(f"  {name}: form accuracy {np.mean(ys == pr):.2f}, exercise accuracy {exok:.2f}")

    # 1b) the same held-out reps, CUT the way the live repetition counter cuts them
    from src.application.feedback import knee_angle
    from src.application.repetition_counter import LOWER_BODY, RepetitionCounter
    say("\n1b) Same reps cut like the live counter (start knee<145, end knee>155), and with standing frames added back:")
    cut = {"full": [], "counter_cut": [], "cut_plus_pad": []}
    for r in pos.itertuples():
        P = relative_to_absolute(load_joints(args.root, r.path),
                                 load_joints(args.root, ang[(r.movement, r.subject, r.episode, r.label)]),
                                 mode="local")[:, KINECT_COMMON_IDX]
        c = RepetitionCounter(LOWER_BODY)
        evs = [e for e in (c.update(knee_angle(P[i]), i) for i in range(len(P))) if e is not None and e.valid]
        if not evs:
            continue
        e = max(evs, key=lambda v: v.end - v.start)
        pad = 20  # ~0.7 s at 30 Hz
        for key, seg in (("full", P), ("counter_cut", P[e.start:e.end + 1]),
                         ("cut_plus_pad", P[max(0, e.start - pad):e.end + 1 + pad])):
            cut[key].append((r.movement, r.label, q.classify(seg)[1]))
    for key, rows in cut.items():
        parts = []
        for mv in (1, 3):
            for lab in ("correct", "incorrect"):
                ps = [p for m_, l, p in rows if m_ == mv and l == lab]
                parts.append(f"m{mv:02d} {lab[:3]} {np.mean(ps):.2f}" if ps else f"m{mv:02d} {lab[:3]} -")
        acc = np.mean([(p >= 0.5) == (l == "incorrect") for m_, l, p in rows]) if rows else float("nan")
        say(f"  {key:12s} n={len(rows):2d}  " + " | ".join(parts) + f" | acc {acc:.2f}")

    say("\n2) Live webcam reps (P(incorrect) int8 / float, exercise):")
    for fpath in sorted(glob.glob("results/live_debug/*/rep_*.npz")):
        z = np.load(fpath)
        e1, p1, _, _ = q.classify(z["joints"])
        e2, p2, _, _ = f.classify(z["joints"])
        say(f"  {Path(fpath).parent.name}/{Path(fpath).stem}: frames={len(z['joints']):3d}  "
            f"int8 {p1:.3f} {e1:5s} | float {p2:.3f} {e2}")
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/tables/deploy_check.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
