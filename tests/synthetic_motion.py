"""Synthetic joint trajectories with KNOWN angles, used only by the unit tests."""
import numpy as np

from src.data.skeleton import COMMON_NAMES, MEDIAPIPE_COMMON_IDX

L_SHANK, L_THIGH, L_TORSO = 0.45, 0.45, 0.5


def squat_frame(knee_deg, trunk_deg=10.0, valgus=0.0):
    """Common joints (12, 3) in metres, Y up, person facing +z."""
    a = np.radians((180 - knee_deg) / 2)
    J = {}
    for side, sx in (("l", -0.12), ("r", 0.12)):
        inward = -np.sign(sx) * valgus
        ankle = np.array([sx, 0.0, 0.0])
        knee = ankle + np.array([inward, L_SHANK * np.cos(a), L_SHANK * np.sin(a)])
        hip = np.array([sx, knee[1] + L_THIGH * np.cos(a), knee[2] - L_THIGH * np.sin(a)])
        J[f"{side}_ankle"], J[f"{side}_knee"], J[f"{side}_hip"] = ankle, knee, hip
    c = np.radians(trunk_deg)
    for side, sx in (("l", -0.18), ("r", 0.18)):
        hip = J[f"{side}_hip"]
        sh = np.array([sx, hip[1] + L_TORSO * np.cos(c), hip[2] + L_TORSO * np.sin(c)])
        J[f"{side}_shoulder"] = sh
        J[f"{side}_elbow"] = sh + np.array([0, -0.28, 0.05])
        J[f"{side}_wrist"] = sh + np.array([0, -0.5, 0.1])
    return np.stack([J[n] for n in COMMON_NAMES])


def squat_sequence(n_reps=3, min_knee=80.0, frames_per_rep=50, pause=15, trunk=10.0, valgus=0.0,
                   noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    knees = [175.0] * pause
    for _ in range(n_reps):
        t = np.linspace(0, 1, frames_per_rep)
        knees += list(175 - (175 - min_knee) * np.sin(np.pi * t))
        knees += [175.0] * pause
    knees = np.array(knees) + rng.normal(0, noise, len(knees))
    return np.stack([squat_frame(k, trunk, valgus) for k in knees])


def to_mediapipe(P_common_yup):
    """(T, 12, 3) Y-up -> MediaPipe-like world (T, 33, 3) with Y DOWN, and visibility (T, 33)."""
    T = len(P_common_yup)
    W = np.zeros((T, 33, 3))
    W[:, MEDIAPIPE_COMMON_IDX] = P_common_yup
    W[..., 1] *= -1
    return W, np.ones((T, 33))
