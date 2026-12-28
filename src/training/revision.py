"""Revision runs requested in the reviewer feedback (one command, about 30-60 min on a laptop CPU).

  .venv\\Scripts\\python -m src.training.revision --video "%USERPROFILE%\\Downloads\\squat_demo_720p.mp4"

(11) shuffle test with only the 12 non-velocity features (ordered vs shuffled)
(13) a small LSTM with about as many parameters as M0, selected on VALIDATION folds only,
     then 5 folds x 3 seeds, plus its INT8 version
(5)  deploy M0 for the app (same training split as the deployed M1: all subjects except the
     validation pair of fold 0, which is used only for early stopping)
(8)  latency of the full live pipeline: MediaPipe pose per frame, feature extraction per
     repetition, and each classifier per repetition (1 CPU thread)
     + M0 vs M2 outputs on the saved webcam repetitions (results/live_debug)

Everything is written to results/revision/. Nothing here touches the test subjects of a fold
during training, early stopping or model selection.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models import GRIDS
from src.models.compression import int8_dynamic
from src.training import train as T
from src.utils.metrics import interleaved_latency_ms, size_mb

OUT = Path("results/revision")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def cv_runs(D, name, cfg, seeds, args, with_int8=False):
    rows, preds = [], []
    for seed in seeds:
        for fold in D["folds"]:
            t0 = time.time()
            model, _, be, vf1, X, te = T.run_fold(name, cfg, D, fold, seed, "cpu",
                                                 max_epochs=args.epochs, patience=args.patience)
            variants = {name: model.cpu()}
            if with_int8:
                variants[name + "_int8"] = int8_dynamic(model.cpu())
            for vn, vm in variants.items():
                m, prob, _ = T.score(vm, X, D, te, seed)
                rows.append(dict(model=vn, fold=fold["fold"], seed=seed, best_epoch=be,
                                 val_macro_f1=vf1, params=n_params(model), **m))
                preds += [dict(model=vn, fold=fold["fold"], seed=seed, subject=int(D["subject"][i]),
                               y_form=int(D["y_form"][i]), prob_incorrect=float(p))
                          for i, p in zip(te, prob)]
            print(f"[{name}] fold{fold['fold']} seed{seed}: F1={rows[-len(variants)]['macro_f1']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return rows, preds


def select_small(D, args):
    rows = []
    for ci, cfg in enumerate(GRIDS["m1_small"]):
        for fold in D["folds"]:
            _, _, be, vf1, _, _ = T.run_fold("m1_small", cfg, D, fold, 0, "cpu",
                                            max_epochs=args.epochs, patience=args.patience)
            rows.append(dict(cfg=json.dumps(cfg), fold=fold["fold"], val_macro_f1=vf1))
            print(f"[select m1_small] cfg{ci} fold{fold['fold']} val F1={vf1:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "m1_small_grid.csv", index=False)
    return json.loads(df.groupby("cfg").val_macro_f1.mean().idxmax())


def deploy_m0(D, args):
    chosen = json.load(open(T.LOGS / "selected_configs.json"))
    fold = D["folds"][0]
    tr = np.where(~np.isin(D["subject"], fold["val"]))[0]
    va = np.where(np.isin(D["subject"], fold["val"]))[0]
    norm = T.Normalizer(D["X"][tr])
    X = norm(D["X"])
    model, _, be, vf1 = T.train_one("m0", chosen["m0"], X[tr], D["y_form"][tr], D["y_ex"][tr],
                                    X[va], D["y_form"][va], D["y_ex"][va], D["n_ex"], 0, "cpu",
                                    max_epochs=args.epochs, patience=args.patience)
    T.DEPLOY.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), T.DEPLOY / "m0_state.pt")
    old = json.load(open(T.DEPLOY / "deploy_config.json"))
    cfg = dict(old, model="m0", config=chosen["m0"], normalizer=norm.to_dict(), best_epoch=be,
               val_macro_f1=vf1, val_subjects=fold["val"],
               note="M0 deployed for the app (best CV macro-F1, fastest). Same split as the M1 deploy.")
    json.dump(cfg, open(T.DEPLOY / "m0_config.json", "w"), indent=2)
    print(f"M0 deploy saved (val F1 {vf1:.3f}).")


def pipeline_latency(video, max_frames=300):
    import cv2

    from src.application.live_prediction import LivePredictor
    from src.data.features import rep_features_set
    from src.data.skeleton import MEDIAPIPE_COMMON_IDX
    from src.data.features import mediapipe_world_to_yup
    from src.pose.pose_extractor import PoseExtractor
    torch.set_num_threads(1)
    out = {}
    if video and Path(video).exists():
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        pose = PoseExtractor()
        t_pose, joints, k = [], [], 0
        while k < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] > 1280:  # same size the app sees from a 720p webcam
                fr = cv2.resize(fr, (1280, int(fr.shape[0] * 1280 / fr.shape[1])))
            t0 = time.perf_counter()
            r = pose.process(fr, k * 1000 / fps)
            t_pose.append((time.perf_counter() - t0) * 1000)
            if r is not None:
                joints.append(mediapipe_world_to_yup(r["world"])[MEDIAPIPE_COMMON_IDX])
            k += 1
        pose.close()
        out["pose_ms_per_frame_median"] = float(np.median(t_pose[10:]))
        out["pose_frames_timed"] = len(t_pose) - 10
        out["max_fps_pose_only"] = float(1000 / np.median(t_pose[10:]))
        P = np.array(joints[:80]) if len(joints) >= 20 else None
    else:
        print("No --video given or file not found: skipping MediaPipe timing.")
        P = None
    if P is None:  # use a saved webcam repetition for the per-repetition parts
        f = sorted(glob.glob("results/live_debug/20261210_*/rep_*.npz"))
        P = np.load(f[0])["joints"] if f else None
    if P is not None:
        t = []
        for _ in range(200):
            t0 = time.perf_counter()
            rep_features_set(P, 60, "robust24")
            t.append((time.perf_counter() - t0) * 1000)
        out["features_ms_per_rep_median"] = float(np.median(t))
        for name in ("m0", "m2"):
            pred = LivePredictor("models/deploy", model=name)
            ms = [pred.classify(P)[3] for _ in range(300)]
            out[f"{name}_ms_per_rep_median"] = float(np.median(ms[20:]))
    return out


def webcam_outputs(patterns=("results/live_debug/20261209_*/rep_*.npz", "results/live_debug/20261210_*/rep_*.npz")):
    """The 44 saved webcam repetitions (9 and 10 Dec: one team member, squats, no form labels).
    The 11 Dec sessions are the stock demo video, so they are left out."""
    from src.application.live_prediction import LivePredictor
    files = sorted(f for p in patterns for f in glob.glob(p))
    if not files:
        return {}
    preds = {n: LivePredictor("models/deploy", model=n) for n in ("m0", "m2")}
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        row = dict(file=f, frames=int(z["joints"].shape[0]))
        for n, p in preds.items():
            ex, pi, _, _ = p.classify(z["joints"])
            row[f"{n}_exercise"], row[f"{n}_p_incorrect"] = ex, pi
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "webcam_m0_vs_m2.csv", index=False)
    return dict(n_reps=len(df), frames_median=float(df.frames.median()),
                **{f"{n}_p_incorrect_range": [float(df[f"{n}_p_incorrect"].min()),
                                              float(df[f"{n}_p_incorrect"].max())] for n in preds},
                **{f"{n}_squat_count": int((df[f"{n}_exercise"] == "squat").sum()) for n in preds})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/uiprmd_T60.npz")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--video", default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    D = T.load(args.data, args.splits)
    assert D["feature_set"] == "robust24", "run preprocessing with the robust24 features first"
    chosen = json.load(open(T.LOGS / "selected_configs.json"))
    summary = {}
    if not args.skip_training:
        # (11) shuffle test without velocities
        rows, preds = [], []
        for name in ("m1_subset", "m1_shuffled_static"):
            r, p = cv_runs(D, name, chosen["m1"], [0, 1, 2], args)
            rows += r
            preds += p
        # (13) small LSTM
        cfg_small = select_small(D, args)
        r, p = cv_runs(D, "m1_small", cfg_small, [0, 1, 2], args, with_int8=True)
        rows += r
        preds += p
        pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
        pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)
        summary["m1_small_config"] = cfg_small
        summary["macro_f1"] = pd.DataFrame(rows).groupby("model").macro_f1.agg(["mean", "std"]).mul(100).round(2).to_dict("index")
        summary["params"] = pd.DataFrame(rows).groupby("model").params.first().to_dict()
        # cost of the small LSTM vs M0 / M1 / M2 (interleaved, batch 1, 1 thread)
        from src.models import build_model
        nf, ne = D["X"].shape[-1], D["n_ex"]
        m0 = build_model("m0", nf, ne, **chosen["m0"]).eval()
        m1 = build_model("m1", nf, ne, **chosen["m1"]).eval()
        ms = build_model("m1_small", nf, ne, **cfg_small).eval()
        models = {"m0": (m0, nf), "m1": (m1, nf), "m2": (int8_dynamic(m1), nf),
                  "m1_small": (ms, nf), "m1_small_int8": (int8_dynamic(ms), nf)}
        lat = interleaved_latency_ms(models, D["T"])
        summary["latency_ms_b1"] = {k: round(v["median"], 3) for k, v in lat.items()}
        summary["size_mb"] = {k: round(size_mb(m), 4) for k, (m, _) in models.items()}
        deploy_m0(D, args)
    summary["pipeline"] = pipeline_latency(args.video)
    summary["webcam"] = webcam_outputs()
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("\nDone. Send results/revision/summary.json (and the csv files) back.")


if __name__ == "__main__":
    main()
