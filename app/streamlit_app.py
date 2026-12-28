"""AI Personal Trainer — Streamlit app.   Run from the repo root:  streamlit run app/streamlit_app.py

Pages: Home · Live workout (webcam or uploaded video) · Workout summary · Model comparison.
Form classification comes from the TRAINED model (models/deploy/), run as M0 (frame MLP): best CV macro-F1 and fastest.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.application.feedback import DISCLAIMER  # noqa: E402
from src.application.session import WorkoutSession  # noqa: E402

GOOD, BAD, NEUTRAL = "#0a8a3a", "#c62828", "#666666"
PAGES = ["Home", "Live workout", "Workout summary", "Model comparison"]

st.set_page_config(page_title="AI Personal Trainer", page_icon="🏋️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.badge {display:inline-block; padding:.35rem .8rem; border-radius:999px; color:white; font-weight:600;}
.cue {border-left:4px solid #f2a600; padding:.3rem .6rem; margin:.25rem 0; background:rgba(242,166,0,.08);}
.big {font-size:3rem; font-weight:700; line-height:1;}
.muted {color:#666; font-size:.85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    try:
        from src.application.live_prediction import LivePredictor
        return LivePredictor("models/deploy", model="m0"), None
    except Exception as e:  # model not trained / not downloaded yet
        return None, f"{type(e).__name__}: {e}"


def badge(text, color):
    return f'<span class="badge" style="background:{color}">{text}</span>'


def get_session(mode):
    s = st.session_state.get("session")
    if s is None or s.mode != mode:
        predictor, _ = load_predictor()
        debug = None
        if st.session_state.get("save_reps", True):
            debug = str(ROOT / "results" / "live_debug" / time.strftime("%Y%m%d_%H%M%S"))
        s = WorkoutSession(predictor=predictor, mode=mode, debug_dir=debug)
        st.session_state.session = s
    return s


# ------------------------------------------------------------------ pages

def page_home():
    st.title("AI Personal Trainer")
    st.subheader("Real-time squat and lunge form feedback from a webcam")
    st.write(
        "The app tracks 33 body landmarks with MediaPipe Pose, counts each repetition with a "
        "phase state machine, and classifies every completed squat or lunge as **correct** or "
        "**incorrect** using a small LSTM trained on the UI-PRMD movement dataset and compressed "
        "with INT8 quantisation. Separate angle-based rules suggest what to adjust.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Position the camera**  \nWhole body in view, 2–3 m away. Side-on for depth, "
                "facing the camera for knee alignment.")
    c2.markdown("**2. Exercise**  \nSquats or inline lunges. Return to standing between reps.")
    c3.markdown("**3. Review**  \nCheck the summary and per-rep feedback afterwards.")
    if st.button("Start workout", type="primary"):
        st.session_state.page = "Live workout"
        st.rerun()
    st.caption(DISCLAIMER + " Push-up support is rule-based only and was not evaluated.")


def render_status(status, session, ph_count, ph_last, ph_info):
    s = session.summary()
    good = badge(str(s["correct"]) + " correct", GOOD)
    bad = badge(str(s["incorrect"]) + " incorrect", BAD)
    ph_count.markdown(f'<div class="muted">Repetitions</div><div class="big">{s["total"]}</div>'
                      f'<div class="muted">{good} {bad} · partial (not counted): {s["partial"]}</div>',
                      unsafe_allow_html=True)
    if session.reps:
        r = session.reps[-1]
        color = GOOD if r.label == "correct" else BAD if r.label == "incorrect" else NEUTRAL
        p = "" if np.isnan(r.p_incorrect) else f" · P(incorrect) = {r.p_incorrect:.2f}"
        cues = "".join(f'<div class="cue">{c.message}</div>' for c in r.cues) or \
            '<div class="muted">No specific issue detected by the rules.</div>'
        ph_last.markdown(f'<div class="muted">Last repetition (#{r.number}) · {r.exercise} · '
                         f'{r.source}{p}</div>{badge(r.label.upper(), color)}{cues}',
                         unsafe_allow_html=True)
    if status is not None:
        if status.get("warning"):
            ph_info.warning(status["warning"])
        else:
            ph_info.markdown(f'<div class="muted">Phase: <b>{status["phase"]}</b> · knee/elbow angle '
                             f'{status.get("angle", 0):.0f}°</div>', unsafe_allow_html=True)


def run_capture(cap, session, frame_ph, ph_count, ph_last, ph_info, is_file, mirror):
    from src.pose.pose_extractor import PoseExtractor, draw_skeleton, is_frontal
    pose = PoseExtractor()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    t0, i = time.time(), 0
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            ts = i * 1000 / fps if is_file else (time.time() - t0) * 1000
            res = pose.process(frame, ts)
            if res is None:
                status = session.process_frame(None, None)
            else:
                draw_skeleton(frame, res["image"], res["visibility"])
                status = session.process_frame(res["world"], res["visibility"], is_frontal(res["image"]))
            if is_file or i % 2 == 0:  # refresh UI every other webcam frame to keep FPS up
                if mirror:  # mirror for display only; pose is estimated on the original frame
                    frame = cv2.flip(frame, 1)
                frame_ph.image(frame[:, :, ::-1], channels="RGB", use_container_width=True,
                              output_format="JPEG")
                render_status(status, session, ph_count, ph_last, ph_info)
            i += 1
    finally:
        pose.close()
        cap.release()


def page_live():
    st.title("Live workout")
    predictor, err = load_predictor()
    if predictor is None:
        st.error("Trained model not found in models/deploy/. Reps will be counted, but not classified. "
                 f"Run the training notebook first. ({err})")
    else:
        st.caption(f"Form model: {predictor.name} · exercises: {', '.join(predictor.exercises)}")
    c1, c2, c3 = st.columns([2, 2, 1])
    mode_label = c1.selectbox("Exercise mode", ["Squats & lunges (AI model)",
                                                "Push-ups (rule-based, not evaluated)"])
    mode = "pushup" if mode_label.startswith("Push") else "auto"
    source = c2.radio("Video source", ["Webcam", "Upload a video"], horizontal=True)
    st.sidebar.checkbox("Save each rep for analysis", value=True, key="save_reps",
                        help="Saves the skeleton of every counted rep to results/live_debug/ (no video).")
    if c3.button("Reset session"):
        st.session_state.session = None
    session = get_session(mode)

    left, right = st.columns([3, 2])
    frame_ph = left.empty()
    ph_count, ph_last, ph_info = right.empty(), right.empty(), right.empty()
    right.caption(DISCLAIMER)
    render_status(None, session, ph_count, ph_last, ph_info)

    if source == "Webcam":
        cam = st.sidebar.number_input("Camera index", 0, 5, 0)
        run = st.toggle("Camera on", value=False)
        if run:
            cap = cv2.VideoCapture(int(cam))
            if not cap.isOpened():
                st.error("Could not open the webcam. Check camera permissions, or use 'Upload a video'.")
                return
            run_capture(cap, session, frame_ph, ph_count, ph_last, ph_info, is_file=False, mirror=True)
    else:
        up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "m4v"])
        if up is not None and st.button("Analyse video", type="primary"):
            tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
            tmp.write_bytes(up.getbuffer())
            st.session_state.session = None
            session = get_session(mode)
            run_capture(cv2.VideoCapture(str(tmp)), session, frame_ph, ph_count, ph_last, ph_info,
                        is_file=True, mirror=False)
            st.success("Video analysed. Open 'Workout summary' for the full breakdown.")


def page_summary():
    st.title("Workout summary")
    session = st.session_state.get("session")
    if session is None or not session.reps:
        st.info("No repetitions recorded yet. Start a workout first.")
        return
    s = session.summary()
    c = st.columns(5)
    c[0].metric("Total reps", s["total"])
    c[1].metric("Correct", s["correct"])
    c[2].metric("Incorrect", s["incorrect"])
    c[3].metric("Form score", f"{s['form_pct']:.0f}%")
    c[4].metric("Partial (not counted)", s["partial"])
    df = pd.DataFrame([dict(rep=r.number, exercise=r.exercise, result=r.label,
                            p_incorrect=None if np.isnan(r.p_incorrect) else round(r.p_incorrect, 2),
                            feedback="; ".join(c.message for c in r.cues) or "-", source=r.source)
                       for r in session.reps])
    st.subheader("Repetitions")
    st.dataframe(df, use_container_width=True, hide_index=True)
    if s["cues"]:
        st.subheader("Detected technique issues (rule-based)")
        st.bar_chart(pd.Series(s["cues"], name="reps"), horizontal=True)
    st.subheader("Session summary")
    by_ex = ", ".join(f"{v} {k}" for k, v in s["by_exercise"].items())
    top = next(iter(s["cues"]), None)
    st.write(f"You completed **{s['total']}** repetitions ({by_ex}). **{s['correct']}** were classified "
             f"as correct ({s['form_pct']:.0f}%)." + (f" The most frequent cue was: *{top}*" if top else ""))
    st.download_button("Download CSV", df.to_csv(index=False), "workout_summary.csv", "text/csv")
    st.caption(DISCLAIMER)


def page_models():
    st.title("Model comparison")
    path = ROOT / "results" / "summary.json"
    if not path.exists():
        st.info("Results pending: run the experiments (notebooks/run_all_colab.ipynb) and copy the "
                "results/ folder here.")
        return
    S = json.load(open(path))
    t2 = pd.DataFrame(S["table2"]).T
    t2.index = ["M0 · MLP (frame)", "M1 · LSTM", "M2 · LSTM + INT8"][:len(t2)]
    st.subheader("M0 → M1 → M2 (5 subject-grouped folds × 3 seeds, test sets)")
    st.dataframe(t2, use_container_width=True)
    h = S["hypotheses"]
    c1, c2 = st.columns(2)
    for col, k in ((c1, "H1"), (c2, "H2")):
        ok = h[k]["supported"]
        col.markdown(f"**{k}** {badge('SUPPORTED' if ok else 'NOT SUPPORTED', GOOD if ok else BAD)}",
                     unsafe_allow_html=True)
        col.caption(h[k]["claim"])
    figs = ROOT / "results" / "figures"
    a, b = st.columns(2)
    for col, name, cap in ((a, "fig_f1_vs_latency.png", "Quality vs CPU latency"),
                           (b, "fig_ablation.png", "Ablations")):
        if (figs / name).exists():
            col.image(str(figs / name), caption=cap, use_container_width=True)
    c, d = st.columns(2)
    for col, name, cap in ((c, "fig_confusion_m2.png", "M2 confusion matrix"),
                           (d, "fig_per_subject.png", "Per-subject macro-F1")):
        if (figs / name).exists():
            col.image(str(figs / name), caption=cap, use_container_width=True)
    with st.expander("Measurement hardware"):
        st.json(S["hardware"])


# ------------------------------------------------------------------ navigation
if "page" not in st.session_state:
    st.session_state.page = "Home"
page = st.sidebar.radio("Navigate", PAGES, index=PAGES.index(st.session_state.page))
st.session_state.page = page
{"Home": page_home, "Live workout": page_live, "Workout summary": page_summary,
 "Model comparison": page_models}[page]()
