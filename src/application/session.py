"""One workout session: pose frames in -> reps, classification, feedback, statistics out.
Independent of Streamlit and of the camera, so it can be unit-tested."""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from src.data.features import mediapipe_world_to_yup
from src.data.skeleton import MEDIAPIPE_COMMON_IDX

from .feedback import elbow_angle, evaluate_pushup, evaluate_rep, knee_angle
from .repetition_counter import LOWER_BODY, PUSH_UP, RepetitionCounter

KEY_JOINTS = [11, 12, 23, 24, 25, 26, 27, 28]  # MediaPipe: shoulders, hips, knees, ankles
KEY_JOINTS_PUSHUP = [11, 12, 13, 14, 15, 16, 23, 24, 27, 28]
# Side-on view: the far side of the body is hidden, so MediaPipe gives it low visibility even though
# its 3D world estimate is still usable. For squats/lunges one fully visible side is enough.
SIDE_LEFT = [11, 23, 25, 27]   # left shoulder, hip, knee, ankle
SIDE_RIGHT = [12, 24, 26, 28]  # right shoulder, hip, knee, ankle


@dataclass
class RepRecord:
    number: int
    exercise: str
    label: str            # "correct" / "incorrect" / "not classified"
    p_incorrect: float
    cues: list
    source: str           # "model" or "rules"
    latency_ms: float = 0.0


@dataclass
class WorkoutSession:
    predictor: object = None          # LivePredictor or None
    mode: str = "auto"                # "auto" (squat/lunge via model) or "pushup" (rule-based)
    vis_threshold: float = 0.5
    lost_frames_reset: int = 10
    debug_dir: str = None             # if set, every counted rep is saved here as .npz for analysis
    reps: list = field(default_factory=list)
    partial_reps: int = 0
    frame_idx: int = 0
    _bad: int = 0

    def __post_init__(self):
        self.counter = RepetitionCounter(PUSH_UP if self.mode == "pushup" else LOWER_BODY)
        self.buffer = deque(maxlen=self.counter.cfg.max_frames + 20)  # (frame_idx, joints)

    def process_frame(self, world33, visibility33, frontal_view=True):
        """world33: (33, 3) MediaPipe world landmarks (or None); visibility33: (33,).
        Returns a status dict for the UI."""
        i = self.frame_idx
        self.frame_idx += 1
        if world33 is None or visibility33 is None or not self._pose_reliable(np.asarray(visibility33)):
            self._bad += 1
            if self._bad >= self.lost_frames_reset:
                self.counter.reset_tracking()
                self.buffer.clear()
            return dict(ok=False, phase=self.counter.phase, count=self.counter.count,
                        warning="Pose not detected reliably. Step back so your whole body is in view, "
                                "with good lighting.", new_rep=None)
        self._bad = 0
        P = mediapipe_world_to_yup(np.asarray(world33)[MEDIAPIPE_COMMON_IDX])
        self.buffer.append((i, P))
        angle = elbow_angle(P) if self.mode == "pushup" else knee_angle(P)
        ev = self.counter.update(angle, i)
        new_rep = None
        if ev is not None:
            if ev.valid:
                rep = np.stack([p for k, p in self.buffer if ev.start <= k <= ev.end])
                new_rep = self._finish_rep(rep, frontal_view)
            else:
                self.partial_reps += 1
        return dict(ok=True, phase=self.counter.phase, count=self.counter.count, angle=angle,
                    warning=None, new_rep=new_rep, partial=ev is not None and not ev.valid)

    def _pose_reliable(self, vis):
        if self.mode == "pushup":
            return np.min(vis[KEY_JOINTS_PUSHUP]) >= self.vis_threshold
        return (np.min(vis[KEY_JOINTS]) >= self.vis_threshold
                or np.min(vis[SIDE_LEFT]) >= self.vis_threshold
                or np.min(vis[SIDE_RIGHT]) >= self.vis_threshold)

    def _finish_rep(self, rep, frontal_view):
        n = len(self.reps) + 1
        if self.mode == "pushup":
            cues = evaluate_pushup(rep)
            rec = RepRecord(n, "push-up", "incorrect" if cues else "correct", float("nan"), cues, "rules")
        elif self.predictor is not None:
            ex, p, _, ms = self.predictor.classify(rep)
            label = "incorrect" if p >= self.predictor.threshold else "correct"
            rec = RepRecord(n, ex, label, p, evaluate_rep(ex, rep, frontal_view), "model", ms)
        else:
            rec = RepRecord(n, "unknown", "not classified", float("nan"), [], "none")
        self.reps.append(rec)
        if self.debug_dir:
            from pathlib import Path
            d = Path(self.debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f"rep_{n:03d}.npz", joints=rep, frontal_view=frontal_view, mode=self.mode,
                     exercise=rec.exercise, label=rec.label, p_incorrect=rec.p_incorrect,
                     cues=np.array([c.code for c in rec.cues]))
        return rec

    def summary(self):
        total = len(self.reps)
        correct = sum(r.label == "correct" for r in self.reps)
        incorrect = sum(r.label == "incorrect" for r in self.reps)
        cues = Counter(c.message for r in self.reps for c in r.cues)
        return dict(total=total, correct=correct, incorrect=incorrect,
                    form_pct=100.0 * correct / total if total else 0.0,
                    partial=self.partial_reps, by_exercise=dict(Counter(r.exercise for r in self.reps)),
                    cues=dict(cues.most_common()))
