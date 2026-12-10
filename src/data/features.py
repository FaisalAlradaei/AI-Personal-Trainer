"""Feature extraction shared by training (UI-PRMD Kinect) and the live app (MediaPipe).

Two feature sets (choose with `feature_set=`):
  "robust24" (DEFAULT, v2): 12 skeleton-definition-robust measures + their velocities.
      Built after measuring live MediaPipe reps: raw hip coordinates (Kinect puts the hip
      joints near the spine, MediaPipe at the outer pelvis) and arm coordinates (UI-PRMD
      always has arms raised) were 4-5 SD outside the training data. Angles and body-
      proportion distances mean the same thing in both skeletons.
  "full52" (v1): the original 36 body-frame coordinates + 8 angles + 8 velocities.

Input everywhere: joints of the 12-joint common skeleton, shape (T, 12, 3), in a world frame
with Y pointing UP (gravity down). Units do not matter (mm or m): everything is scaled by
torso length. Joint order = skeleton.COMMON_NAMES.

Per-frame features (52):
  36  body-frame coordinates: centred on mid-hip, rotated so x = person's left->right hip
      direction (horizontal), y = up, divided by mean torso length.  -> camera-yaw invariant
   8  biomechanical angles/measures (see ANGLE_NAMES)
   8  their frame-to-frame change (velocity per 1/T of the repetition)
"""
import numpy as np

from .skeleton import COMMON_NAMES

T_DEFAULT = 60
J = {n: i for i, n in enumerate(COMMON_NAMES)}
ANGLE_NAMES = ["knee_l", "knee_r", "hip_l", "hip_r", "trunk_incl", "pelvis_tilt",
               "knee_medial_l", "knee_medial_r"]
COORD_NAMES = [f"{n}_{a}" for n in COMMON_NAMES for a in "xyz"]
FEATURE_NAMES = COORD_NAMES + ANGLE_NAMES + [f"d_{a}" for a in ANGLE_NAMES]
N_FEATURES = len(FEATURE_NAMES)  # 52
UP = np.array([0.0, 1.0, 0.0])


def interpolate_nans(X):
    """Linear interpolation over time of NaN frames. X: (T, ...)."""
    X = np.array(X, dtype=float)
    flat = X.reshape(len(X), -1)
    t = np.arange(len(X))
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if bad.all():
            col[:] = 0.0
        elif bad.any():
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
    return flat.reshape(X.shape)


def resample(X, T=T_DEFAULT):
    """Linearly time-normalise a sequence (T_in, ...) to T frames."""
    X = np.asarray(X, dtype=float)
    if len(X) == 1:
        return np.repeat(X, T, axis=0)
    src = np.linspace(0, 1, len(X))
    dst = np.linspace(0, 1, T)
    flat = X.reshape(len(X), -1)
    out = np.stack([np.interp(dst, src, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    return out.reshape((T,) + X.shape[1:])


def _angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c. a, b, c: (T, 3)."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def body_frame(P):
    """Centre on mid-hip, rotate to a body frame, scale by torso length. P: (T, 12, 3), Y up."""
    mid_hip = (P[:, J["l_hip"]] + P[:, J["r_hip"]]) / 2
    mid_sh = (P[:, J["l_shoulder"]] + P[:, J["r_shoulder"]]) / 2
    scale = np.linalg.norm(mid_sh - mid_hip, axis=-1).mean() + 1e-9
    hip_dir = (P[:, J["r_hip"]] - P[:, J["l_hip"]]).mean(0)   # mean heading over the rep
    x = hip_dir - hip_dir.dot(UP) * UP
    x = x / (np.linalg.norm(x) + 1e-9) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    z = np.cross(x, UP)
    R = np.stack([x, UP, z])                                    # rows = new axes
    return np.einsum("ij,tkj->tki", R, P - mid_hip[:, None]) / scale


def angle_features(B):
    """B: body-frame joints (T, 12, 3). Returns (T, 8) in ANGLE_NAMES order."""
    g = lambda n: B[:, J[n]]
    mid_hip = (g("l_hip") + g("r_hip")) / 2
    mid_sh = (g("l_shoulder") + g("r_shoulder")) / 2
    trunk = mid_sh - mid_hip
    trunk_incl = np.degrees(np.arccos(np.clip(trunk[:, 1] / (np.linalg.norm(trunk, axis=-1) + 1e-9), -1, 1)))
    hip_vec = g("r_hip") - g("l_hip")
    pelvis_tilt = np.degrees(np.arcsin(np.clip(hip_vec[:, 1] / (np.linalg.norm(hip_vec, axis=-1) + 1e-9), -1, 1)))
    # knee towards the midline (+ = inward / valgus-like), relative to the hip-ankle line
    med_l = g("l_knee")[:, 0] - (g("l_hip")[:, 0] + g("l_ankle")[:, 0]) / 2
    med_r = -(g("r_knee")[:, 0] - (g("r_hip")[:, 0] + g("r_ankle")[:, 0]) / 2)
    return np.stack([
        _angle(g("l_hip"), g("l_knee"), g("l_ankle")),
        _angle(g("r_hip"), g("r_knee"), g("r_ankle")),
        _angle(g("l_shoulder"), g("l_hip"), g("l_knee")),
        _angle(g("r_shoulder"), g("r_hip"), g("r_knee")),
        trunk_incl, pelvis_tilt, med_l, med_r,
    ], axis=1)


def rep_features(P, T=T_DEFAULT):
    """Full pipeline for ONE repetition. P: (T_in, 12, 3) common joints, Y up. Returns (T, 52)."""
    P = resample(interpolate_nans(P), T)
    B = body_frame(P)
    A = angle_features(B)
    dA = np.vstack([np.zeros((1, A.shape[1])), np.diff(A, axis=0)])
    return np.concatenate([B.reshape(T, -1), A, dA], axis=1).astype(np.float32)


ROBUST_NAMES = ANGLE_NAMES + ["stance_gap", "hip_height", "front_knee_fwd", "ankle_width"]
ROBUST_FEATURE_NAMES = ROBUST_NAMES + [f"d_{a}" for a in ROBUST_NAMES]
FULL52_FEATURE_NAMES = FEATURE_NAMES

FEATURE_SETS = {
    "robust24": dict(names=ROBUST_FEATURE_NAMES, subset=12, subset_label="M1, no velocities"),
    "full52": dict(names=FULL52_FEATURE_NAMES, subset=36, subset_label="M1, coordinates only"),
}
DEFAULT_FEATURE_SET = "robust24"


def robust_measures(B):
    """B: body-frame joints (T, 12, 3). 12 measures that do not depend on where each skeleton
    puts its hip joints or on arm posture. Distances are in torso lengths."""
    A = angle_features(B)
    g = lambda n: B[:, J[n]]
    mid_ank = (g("l_ankle") + g("r_ankle")) / 2
    mid_hip = (g("l_hip") + g("r_hip")) / 2
    stance = np.abs(g("l_ankle")[:, 2] - g("r_ankle")[:, 2])          # front-back foot gap (lunge)
    hip_height = mid_hip[:, 1] - mid_ank[:, 1]                         # depth
    front_left = A[:, 0] <= A[:, 1]                                    # bent-more knee = front leg
    knee_fwd = np.abs(np.where(front_left, g("l_knee")[:, 2] - g("l_ankle")[:, 2],
                               g("r_knee")[:, 2] - g("r_ankle")[:, 2]))
    ankle_w = np.abs(g("l_ankle")[:, 0] - g("r_ankle")[:, 0])          # side-to-side foot width
    return np.column_stack([A, stance, hip_height, knee_fwd, ankle_w])


def rep_features_set(P, T=T_DEFAULT, feature_set=DEFAULT_FEATURE_SET):
    """One repetition -> (T, n_features) for the chosen feature set."""
    if feature_set == "full52":
        return rep_features(P, T)
    if feature_set != "robust24":
        raise ValueError(feature_set)
    P = resample(interpolate_nans(P), T)
    M = robust_measures(body_frame(P))
    dM = np.vstack([np.zeros((1, M.shape[1])), np.diff(M, axis=0)])
    return np.concatenate([M, dM], axis=1).astype(np.float32)


def mediapipe_world_to_yup(world_xyz):
    """MediaPipe world landmarks have y pointing DOWN. Flip to Y up. (…, 3) -> (…, 3)."""
    out = np.array(world_xyz, dtype=float)
    out[..., 1] *= -1
    return out
