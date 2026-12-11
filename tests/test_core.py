"""Unit tests for everything that does not need PyTorch.  Run: python -m pytest tests -q"""
import numpy as np

from src.application.feedback import evaluate_rep, knee_angle
from src.application.repetition_counter import LOWER_BODY, RepetitionCounter
from src.application.session import WorkoutSession
from src.data.features import N_FEATURES, FEATURE_NAMES, rep_features
from src.data.preprocessing import check_folds, make_folds
from tests.synthetic_motion import squat_frame, squat_sequence, to_mediapipe


def count_reps(P):
    c = RepetitionCounter(LOWER_BODY)
    events = [c.update(knee_angle(p), i) for i, p in enumerate(P)]
    return c, [e for e in events if e]


# ---------------- features
def test_knee_angle_matches_construction():
    for k in (170, 120, 90):
        assert abs(knee_angle(squat_frame(k)) - k) < 0.5


def test_features_shape_and_invariance():
    P = squat_sequence(1, min_knee=85)
    f = rep_features(P)
    assert f.shape == (60, N_FEATURES) and np.isfinite(f).all()
    th = np.radians(40)  # rotate the whole person about the vertical axis + change units
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    f2 = rep_features((P @ R.T) * 1000 + np.array([300, 50, -900]))
    assert np.allclose(f, f2, atol=1e-3), "features must not depend on facing direction, units or position"


def test_angle_features_meaning():
    f = rep_features(squat_sequence(1, min_knee=85, trunk=20))
    i = FEATURE_NAMES.index
    assert abs(f[:, i("knee_l")].min() - 85) < 3
    assert abs(f[:, i("trunk_incl")].mean() - 20) < 1


# ---------------- splits
def test_folds_are_subject_independent():
    folds = make_folds(range(1, 11))
    check_folds(folds)
    assert sorted(s for f in folds for s in f["test"]) == list(range(1, 11))


# ---------------- repetition counter
def test_counts_full_reps():
    c, ev = count_reps(squat_sequence(3, min_knee=80))
    assert c.count == 3 and all(e.valid for e in ev)


def test_partial_reps_not_counted():
    P = np.concatenate([squat_sequence(2, min_knee=80), squat_sequence(1, min_knee=138)])
    c, ev = count_reps(P)
    assert c.count == 2 and c.partial == 1


def test_noise_does_not_double_count():
    c, _ = count_reps(squat_sequence(4, min_knee=85, noise=3.0, seed=1))
    assert c.count == 4


def test_standing_still_counts_nothing():
    c, _ = count_reps(np.stack([squat_frame(174 + np.sin(i)) for i in range(200)]))
    assert c.count == 0


# ---------------- feedback rules
def cue_codes(P, ex="squat", frontal=True):
    return {c.code for c in evaluate_rep(ex, P, frontal)}


def test_good_squat_has_no_cues():
    assert cue_codes(squat_sequence(1, min_knee=85, trunk=15)) == set()


def test_squat_cues_fire():
    assert "insufficient_depth" in cue_codes(squat_sequence(1, min_knee=118))
    assert "trunk_forward" in cue_codes(squat_sequence(1, min_knee=85, trunk=55))
    assert "knees_inward" in cue_codes(squat_sequence(1, min_knee=85, valgus=0.12))


def test_valgus_rule_skipped_in_side_view():
    assert "knees_inward" not in cue_codes(squat_sequence(1, min_knee=85, valgus=0.12), frontal=False)


# ---------------- session
class FakePredictor:
    threshold = 0.5

    def classify(self, rep):
        return "squat", 0.9 if knee_angle(rep[len(rep) // 2]) > 100 else 0.1, 1.0, 0.1


def test_session_end_to_end():
    P = np.concatenate([squat_sequence(2, min_knee=80), squat_sequence(1, min_knee=118)])
    W, V = to_mediapipe(P)
    s = WorkoutSession(predictor=FakePredictor())
    for w, v in zip(W, V):
        s.process_frame(w, v)
    summ = s.summary()
    assert summ["total"] == 3 and summ["correct"] == 2 and summ["incorrect"] == 1
    assert any("deeper" in m for m in summ["cues"])


def test_session_warns_when_pose_lost():
    W, V = to_mediapipe(squat_sequence(1))
    V[:, 25] = 0.1  # left knee not visible
    V[:, 28] = 0.1  # and right ankle not visible -> neither side complete
    st = WorkoutSession().process_frame(W[0], V[0])
    assert not st["ok"] and "Pose not detected" in st["warning"]


# ---------------- domain-robust feature set (v2)
from src.data.features import FEATURE_SETS, rep_features_set


def test_robust_features_shape_and_invariance():
    P = squat_sequence(1, min_knee=85)
    f = rep_features_set(P, feature_set="robust24")
    assert f.shape == (60, len(FEATURE_SETS["robust24"]["names"])) == (60, 24)
    th = np.radians(-65)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    f2 = rep_features_set((P @ R.T) * 1000 + np.array([300, 50, -900]), feature_set="robust24")
    assert np.allclose(f, f2, atol=1e-3)


def test_robust_features_ignore_arm_posture():
    """UI-PRMD has arms raised; people at home do not. The robust set must not care."""
    from src.data.skeleton import COMMON_NAMES
    P = squat_sequence(1, min_knee=85)
    up = P.copy()
    for side in ("l", "r"):
        sh = P[:, COMMON_NAMES.index(f"{side}_shoulder")]
        up[:, COMMON_NAMES.index(f"{side}_elbow")] = sh + np.array([0, 0.28, 0.02])
        up[:, COMMON_NAMES.index(f"{side}_wrist")] = sh + np.array([0, 0.55, 0.05])
    assert np.allclose(rep_features_set(P, feature_set="robust24"),
                       rep_features_set(up, feature_set="robust24"), atol=1e-6)
    assert not np.allclose(rep_features_set(P, feature_set="full52"),
                           rep_features_set(up, feature_set="full52"), atol=1e-3)


def test_robust_measures_separate_squat_and_lunge_stance():
    from src.data.skeleton import COMMON_NAMES
    P = squat_sequence(1, min_knee=85)
    lunge = P.copy()
    lunge[:, COMMON_NAMES.index("r_ankle"), 2] -= 0.5   # back foot behind
    i = FEATURE_SETS["robust24"]["names"].index("stance_gap")
    assert rep_features_set(lunge, feature_set="robust24")[:, i].mean() > \
        rep_features_set(P, feature_set="robust24")[:, i].mean() + 0.5


def test_side_view_one_visible_side_is_enough():
    import numpy as np
    from src.application.session import WorkoutSession
    s = WorkoutSession(predictor=None, mode="auto")
    vis = np.ones(33)
    vis[[12, 24, 26, 28]] = 0.1          # right side hidden (side-on camera)
    assert s._pose_reliable(vis)
    vis[25] = 0.1                        # now left knee hidden too -> reject
    assert not s._pose_reliable(vis)
    p = WorkoutSession(predictor=None, mode="pushup")
    v2 = np.ones(33); v2[12] = 0.1
    assert not p._pose_reliable(v2)      # push-up rule unchanged
