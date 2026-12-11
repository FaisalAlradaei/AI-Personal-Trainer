"""Fill the course A1 poster template (CS4085_Research_Poster_Template_A1.pptx) with this project.

Usage:
  python -m src.reporting.build_poster --template CS4085_Research_Poster_Template_A1.pptx \
         --assets report/figures --out report/poster.pptx [--names "A, B, C"] [--group 3] [--video URL]
Then export to PDF (PowerPoint: File -> Export -> PDF, or LibreOffice).
Every number below comes from report/facts.json (built by make_report_assets from results/).
"""
import argparse
import copy
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu


def shape(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(name)


def set_text(sh, paragraphs):
    """paragraphs: list of paragraphs; each is a str or a list of run strings. Each new run copies the
    formatting of the template run in the same position (so bold labels stay bold)."""
    tf = sh.text_frame
    ps = tf.paragraphs
    for i, para in enumerate(paragraphs):
        runs_txt = [para] if isinstance(para, str) else para
        if i < len(ps):
            p = ps[i]
        else:
            new = copy.deepcopy(ps[-1]._p)
            ps[-1]._p.addnext(new)
            p = tf.paragraphs[i]
        runs = p.runs
        for j, t in enumerate(runs_txt):
            if j < len(runs):
                runs[j].text = t
            else:
                r = copy.deepcopy(runs[-1]._r)
                runs[-1]._r.addnext(r)
                p.runs[j].text = t
        for r in list(p.runs)[len(runs_txt):]:
            r._r.getparent().remove(r._r)
        ps = tf.paragraphs
    for p in list(tf.paragraphs)[len(paragraphs):]:
        p._p.getparent().remove(p._p)


def place_picture(slide, area, path, pad=0.03):
    """Fit an image inside `area` (a shape) keeping its aspect ratio, centred."""
    from PIL import Image
    w, h = Image.open(path).size
    aw, ah = area.width * (1 - 2 * pad), area.height * (1 - 2 * pad)
    s = min(aw / w, ah / h)
    pw, ph = int(w * s), int(h * s)
    left = area.left + (area.width - pw) // 2
    top = area.top + (area.height - ph) // 2
    return slide.shapes.add_picture(str(path), Emu(left), Emu(top), Emu(pw), Emu(ph))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--assets", default="report/figures")
    ap.add_argument("--out", default="report/poster.pptx")
    ap.add_argument("--names", default="Faisal Alradaei, [Student 2], [Student 3]")
    ap.add_argument("--group", default="[X]")
    ap.add_argument("--video", default="")
    a = ap.parse_args()
    A = Path(a.assets)
    prs = Presentation(a.template)
    s = prs.slides[0]
    T = lambda n, p: set_text(shape(s, n), p)

    # ---- header and title
    T("Text 4", ["AI Trainer"])
    T("Poster title", [["AI Personal Trainer: ", "Tiny Models for Squat and Lunge Form Feedback"]])
    T("Text 7", [f"{a.names} · Group {a.group}"])
    T("Text 8", ["Supervised by Dr Naila Marir · Effat College of Engineering"])
    place_picture(s, shape(s, "Shape 9"), A / "qr_github.png", pad=0.0)
    T("Text 10", [""])
    if a.video and (A / "qr_video.png").exists():
        place_picture(s, shape(s, "Shape 12"), A / "qr_video.png", pad=0.0)
        T("Text 13", [""])
    else:
        T("Text 13", ["video QR"])

    # ---- introduction
    T("Text 17", [["Apps count reps ", "but rarely judge form", "."],
                  ["Tiny on-device form models ", "are rarely tested for quality and cost", "."]])
    place_picture(s, shape(s, "Shape 18"), A / "poster_intro_squats.png")
    T("Text 19", [""])
    T("Text 20", ["Fig. 1 · Correct vs incorrect UI-PRMD squat at its lowest point"])
    T("Text 22", [["Research question: ", "Can temporal modelling improve squat and lunge form classification, "
                   "and can INT8 keep the model tiny and fast on a CPU?"]])

    # ---- methodology
    for n, t in (("Text 27", "UI-PRMD"), ("Text 30", "24 features"), ("Text 33", "M0 · M1 · M2"),
                 ("Text 36", "F1 · MB · ms"), ("Text 39", "Live app")):
        T(n, [t])
    T("Text 42", ["M0 · Baseline", "Frame MLP · 6k params"])
    T("Text 44", ["M1 · Reference", "2-layer LSTM · 57k params"])
    T("Text 46", ["M2 · Ours", "M1 + INT8 · 0.07 MB"])
    place_picture(s, shape(s, "Shape 47"), A / "poster_architecture.png")
    T("Text 48", [""])
    T("Text 49", ["Fig. 2 · Live pipeline: MediaPipe → rep counter → 60 × 24 features → LSTM (INT8)"])
    T("Text 50", ["400 reps · 10 subjects · squat + inline lunge · correct / incorrect · 5 subject-grouped folds × 3 seeds "
                  "· Adam 1e-3, early stopping · Intel laptop CPU · mean ± std over 15 runs"])

    # ---- results
    T("Text 53", [["Main result: ", "the frame MLP (M0) reaches 73.9 macro-F1; the LSTM (M1) is 5.3 points lower."],
                  ["Cost: ", "INT8 makes M2 71% smaller than M1 at equal F1, but 9× slower per rep on CPU."]])
    f1 = {"M0": 73.9, "M1": 68.6, "M2": 68.6}
    for val_box, bar_bg, bar, key in (("Text 58", "Shape 59", "Shape 60", "M0"), ("Text 62", "Shape 63", "Shape 64", "M1"),
                                      ("Text 66", "Shape 67", "Shape 68", "M2")):
        T(val_box, [f"{f1[key]:.1f}"])
        shape(s, bar).width = Emu(int(shape(s, bar_bg).width * f1[key] / 100))
    T("Text 57", ["M0 · MLP"])
    T("Text 61", ["M1 · LSTM"])
    T("Text 65", ["M2 · INT8"])
    T("Text 69", ["Held-out subjects; mean of 15 runs (macro-F1 %)."])
    T("Text 75", ["LSTM beats MLP by 5", "Not supported (−5.3)"])
    T("Text 78", ["INT8: smaller, faster", "Partly (size yes, speed no)"])
    T("Text 80", ["Ablation: shuffled frames +4.0 · no velocities −6.4"])
    T("Text 83", ["M2 vs M1"])
    T("Text 84", ["0.23 → 0.07"])
    T("Text 85", ["model size (MB), same F1"])
    T("Text 87", ["56.5k", "params"])
    T("Text 89", ["5.0 ms", "M2 latency"])
    place_picture(s, shape(s, "Shape 90"), A / "poster_results_strip.png", pad=0.02)
    T("Text 91", [""])
    T("Text 92", ["Fig. 4 · Loss curves (fold 0), quality vs CPU latency, ablations, M2 confusion (15 runs)"])

    # ---- innovation
    T("Text 96", ["Tiny rep classifier", "60-frame reps, 24 features, 0.07 MB INT8"])
    T("Text 98", ["Leak-free protocol", "subject-grouped 5-fold CV × 3 seeds, paired tests"])
    T("Text 100", ["Robust features", "webcam recognition 0/16 → 43/44"])
    T("Text 102", ["Usable app", "live rep counting, rule cues, video upload"])
    place_picture(s, shape(s, "Shape 103"), A / "poster_demo.png")
    T("Text 104", [""])
    T("Text 105", ["Fig. 3 · Live app: MediaPipe skeleton overlay and rep counting (face blurred)"])

    # ---- conclusion and future work
    T("Text 108", [["Main message: ", "a 6k-param MLP beat a 57k-param LSTM."]])
    T("Text 110", ["H1 · Not supported", "Frame order adds nothing at this data scale."])
    T("Text 112", ["H2 · Partly supported", "Smaller, same F1, but slower on a laptop CPU."])
    T("Text 114", ["Key strength", "Exercise recognition ≥ 99%; tiny, private, on-device."])
    T("Text 116", ["Limitation", "Form verdict does not yet transfer from Kinect to webcam."])
    T("Text 118", ["CORE TAKEAWAY", "On small skeleton data, a tiny frame model can beat an LSTM."])
    T("Text 122", ["Calibrate on webcam data", "label MediaPipe reps from more people and fine-tune."])
    T("Text 124", ["Faster INT8 and side view", "static or quantisation-aware INT8; side-view camera protocol."])
    T("Text 127", ["[1] Vakanski et al. (2018). UI-PRMD data set. Data 3(1).",
                   "[2] Bazarevsky et al. (2020). BlazePose. CVPR Workshops.",
                   "[3] Hochreiter & Schmidhuber (1997). LSTM. Neural Computation.",
                   "[4] Jacob et al. (2018). Integer-arithmetic-only inference. CVPR."])
    T("Text 129", [f"CS 4085 Deep Learning · Final Project Poster · Group {a.group}"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    prs.save(a.out)
    print("poster saved to", a.out)


if __name__ == "__main__":
    main()
