"""Cross-domain pilot: run the full app pipeline (MediaPipe -> counter -> M2 -> rules) on the team's
own labelled webcam clips (data/webcam/labels.csv, see data/annotation_protocol.md).

Usage: python -m src.training.evaluate_webcam [--dir data/webcam]
Writes results/tables/webcam_pilot_reps.csv, webcam_pilot_clips.csv, webcam_pilot_summary.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.application.live_prediction import LivePredictor
from src.application.session import WorkoutSession
from src.pose.pose_extractor import PoseExtractor, is_frontal
from src.utils.metrics import form_metrics


def run_clip(path, predictor):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    pose, session, i, frontal = PoseExtractor(), WorkoutSession(predictor=predictor), 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(frame, i * 1000 / fps)
        if res is None:
            session.process_frame(None, None)
        else:
            f = is_frontal(res["image"])
            frontal.append(f)
            session.process_frame(res["world"], res["visibility"], f)
        i += 1
    pose.close()
    cap.release()
    return session, i, float(np.mean(frontal)) if frontal else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/webcam", type=Path)
    ap.add_argument("--out", default="results/tables", type=Path)
    args = ap.parse_args()
    labels = pd.read_csv(args.dir / "labels.csv")
    predictor = LivePredictor("models/deploy", quantize=True)
    reps, clips = [], []
    for c in labels.itertuples():
        session, frames, frontal_share = run_clip(args.dir / c.file, predictor)
        y = 0 if c.label == "correct" else 1
        for r in session.reps:
            reps.append(dict(file=c.file, exercise_true=c.exercise, exercise_pred=r.exercise,
                             clip_label=c.label, y_form=y, p_incorrect=r.p_incorrect,
                             pred=int(r.label == "incorrect"), cues=";".join(x.code for x in r.cues)))
        clips.append(dict(file=c.file, label=c.label, frames=frames, frontal_share=frontal_share,
                          reps_performed=c.reps_performed, reps_detected=len(session.reps),
                          partial=session.partial_reps))
        print(f"{c.file}: performed {c.reps_performed}, detected {len(session.reps)}")
    R, C = pd.DataFrame(reps), pd.DataFrame(clips)
    args.out.mkdir(parents=True, exist_ok=True)
    R.to_csv(args.out / "webcam_pilot_reps.csv", index=False)
    C.to_csv(args.out / "webcam_pilot_clips.csv", index=False)
    summ = dict(clips=len(C), people=int(labels.person.nunique()),
                reps_performed=int(C.reps_performed.sum()), reps_detected=int(C.reps_detected.sum()),
                counter_exact_clip_share=float((C.reps_performed == C.reps_detected).mean()),
                counter_abs_error_mean=float((C.reps_performed - C.reps_detected).abs().mean()))
    if len(R):
        m = form_metrics(R.y_form, R.pred)
        summ.update(form_accuracy=m["accuracy"], form_macro_f1=m["macro_f1"], confusion=m["confusion"],
                    exercise_accuracy=float((R.exercise_true == R.exercise_pred).mean()),
                    cue_rate_by_label=R.assign(has=R.cues.str.len() > 0)
                    .groupby("clip_label").has.mean().to_dict())
    json.dump(summ, open(args.out / "webcam_pilot_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
