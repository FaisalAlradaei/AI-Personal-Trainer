"""Rule-based technique feedback, SEPARATE from the neural network's correct/incorrect output.

The network answers "was this repetition performed correctly?" (learned from UI-PRMD labels).
These rules answer "what might have been off?", using joint angles. Thresholds are derived
from the UI-PRMD non-optimal criteria (Vakanski et al. 2018, Table 1) and set conservatively.
They are coaching cues, not medical or injury-risk assessments. Camera angle, body
proportions and individual mobility all affect the measurements.
"""
from dataclasses import dataclass

import numpy as np

from src.data.features import J, angle_features, body_frame

DISCLAIMER = ("Coaching cues only, not medical advice. Camera angle, body proportions and "
              "personal mobility can affect these measurements.")


@dataclass
class Cue:
    code: str
    message: str
    value: float


# thresholds (degrees, or fraction of torso length for knee_medial)
SQUAT = dict(depth_knee_max=100.0, trunk_max=45.0, knee_medial_max=0.10)
LUNGE = dict(depth_knee_max=110.0, trunk_max=30.0, knee_medial_max=0.10, pelvis_tilt_max=10.0)
PUSHUP = dict(body_line_min=160.0, elbow_bottom_max=100.0)


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def rep_measures(P):
    """P: (T, 12, 3) common joints, Y up. Returns per-frame measures used by the rules."""
    A = angle_features(body_frame(P))
    knee = np.minimum(A[:, 0], A[:, 1])
    front = np.where(A[:, 0] <= A[:, 1], 0, 1)          # bent-more leg = front leg (lunge)
    medial_front = np.where(front == 0, A[:, 6], A[:, 7])
    return dict(knee_min=float(knee.min()), trunk_max=float(A[:, 4].max()),
                pelvis_tilt_max=float(np.abs(A[:, 5]).max()),
                knee_medial_max=float(max(A[:, 6].max(), A[:, 7].max())),
                front_knee_medial_max=float(medial_front.max()))


def evaluate_rep(exercise, P, frontal_view=True):
    """Return the list of Cues for one completed repetition.
    Knee-alignment rules need a roughly FRONTAL camera; they are skipped in side view."""
    m = rep_measures(P)
    cues = []
    if exercise == "squat":
        if m["knee_min"] > SQUAT["depth_knee_max"]:
            cues.append(Cue("insufficient_depth", "Try reaching a deeper squat, if comfortable.", m["knee_min"]))
        if m["trunk_max"] > SQUAT["trunk_max"]:
            cues.append(Cue("trunk_forward", "Maintain a more upright, controlled torso.", m["trunk_max"]))
        if frontal_view and m["knee_medial_max"] > SQUAT["knee_medial_max"]:
            cues.append(Cue("knees_inward", "Keep your knees aligned with your feet.", m["knee_medial_max"]))
    elif exercise == "lunge":
        if m["knee_min"] > LUNGE["depth_knee_max"]:
            cues.append(Cue("insufficient_depth", "Increase your range of motion where comfortable.", m["knee_min"]))
        if m["trunk_max"] > LUNGE["trunk_max"]:
            cues.append(Cue("trunk_forward", "Keep your torso upright.", m["trunk_max"]))
        if frontal_view and m["front_knee_medial_max"] > LUNGE["knee_medial_max"]:
            cues.append(Cue("knee_misalignment", "Keep your front knee aligned with your foot.",
                            m["front_knee_medial_max"]))
        if m["pelvis_tilt_max"] > LUNGE["pelvis_tilt_max"]:
            cues.append(Cue("balance", "Maintain a stable stance with level hips.", m["pelvis_tilt_max"]))
    return cues


def evaluate_pushup(P):
    """Rule-based push-up cues (no trained model: UI-PRMD has no push-ups)."""
    g = lambda n: P[:, J[n]]
    mid = lambda a, b: (g(a) + g(b)) / 2
    body = _angle(mid("l_shoulder", "r_shoulder"), mid("l_hip", "r_hip"), mid("l_ankle", "r_ankle"))
    elbow = np.minimum(_angle(g("l_shoulder"), g("l_elbow"), g("l_wrist")),
                       _angle(g("r_shoulder"), g("r_elbow"), g("r_wrist")))
    cues = []
    if body.min() < PUSHUP["body_line_min"]:
        cues.append(Cue("hips_sagging", "Maintain a straight body line.", float(body.min())))
    if elbow.min() > PUSHUP["elbow_bottom_max"]:
        cues.append(Cue("incomplete_rom", "Lower your chest further.", float(elbow.min())))
    return cues


def elbow_angle(P_frame):
    g = lambda n: P_frame[J[n]][None]
    return float(min(_angle(g("l_shoulder"), g("l_elbow"), g("l_wrist"))[0],
                     _angle(g("r_shoulder"), g("r_elbow"), g("r_wrist"))[0]))


def knee_angle(P_frame):
    g = lambda n: P_frame[J[n]][None]
    return float(min(_angle(g("l_hip"), g("l_knee"), g("l_ankle"))[0],
                     _angle(g("r_hip"), g("r_knee"), g("r_ankle"))[0]))
