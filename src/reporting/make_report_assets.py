"""Build every table and figure used in the report and poster FROM THE RESULT FILES.

Usage:  python -m src.reporting.make_report_assets
Reads   results/experiment_logs/{runs,predictions}.csv, histories.json, results/tables/costs.csv,
        results/tables/table1_dataset_statistics.csv, results/summary.json,
        results/v1_full52/summary.json, results/tables/deploy_check.txt (optional)
Writes  report/tables/*.tex, report/figures/*.pdf|png, report/facts.json
No PyTorch needed. Every number in report/ is traceable to these files.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

R = Path("results")
OUT = Path("report")
COL = {"m0": "#257de0", "m1": "#f47230", "m2_int8": "#00b894", "tcn": "#f2a600", "other": "#9c9c9c"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"m0": "M0 · MLP (frame)", "m1": "M1 · LSTM", "m2_int8": "M2 · LSTM + INT8",
        "tcn": "Tiny TCN (extra)", "m1_shuffled": "M1, frames shuffled", "m1_subset": "M1, no velocities",
        "m2_int8_linear_only": "M2, INT8 on Linear only", "m1_prune50": "M1 + 50% pruning",
        "m1_prune50_int8": "M1 + 50% pruning + INT8"}


def pm(s, d=1):
    return f"{100 * s.mean():.{d}f} $\\pm$ {100 * s.std(ddof=1):.{d}f}"


def paired(runs, a, b):
    p = runs.pivot_table(index=["fold", "seed"], columns="model", values="macro_f1")
    d = p[a] - p[b]
    two = 1.0 if np.allclose(d, 0) else float(wilcoxon(p[a], p[b]).pvalue)
    return dict(diff_points=float(100 * d.mean()), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                n=int(len(d)), p_two_sided=two)


def tex_table(path, header, rows, caption, label, align, star=False):
    env = "table*" if star else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + \
            [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def draw_architecture(plt, FancyBboxPatch, figsize, name):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    boxes = [(1, "Webcam\nframe", "#eef3fb"), (13.5, "MediaPipe\nPose (33)", "#eef3fb"),
             (26, "12 joints\nbody frame", "#eef3fb"), (38.5, "Rep\ncounter", "#eef3fb"),
             (51, "60 × 24\nfeatures", "#fff4ec"), (63.5, "LSTM 2×64\nINT8", "#e6f7f2"),
             (76, "Exercise +\nform heads", "#e6f7f2"), (88.5, "Verdict\n+ rule cues", "#f3f3f3")]
    fs = 6.6 * figsize[0] / 7.2 if figsize[0] > 8 else 6.6
    for x, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 9), 10.5, 13, boxstyle="round,pad=0.4,rounding_size=1.2", fc=c, ec=INK2, lw=0.8))
        ax.text(x + 5.25, 15.5, t, ha="center", va="center", fontsize=fs, color=INK)
    for x, _, _ in boxes[:-1]:
        ax.annotate("", (x + 12.9, 15.5), (x + 11.1, 15.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    ax.text(57, 4.3, "trained on UI-PRMD Kinect skeletons (M1), then quantised to INT8 (M2)",
            ha="left", va="center", fontsize=fs * 0.95, color=INK2)
    ax.annotate("", (51, 7.4), (88, 7.4), arrowprops=dict(arrowstyle="-", color=COL["m2_int8"], lw=1.4))
    ax.text(26, 27, "live app path (per repetition)", ha="center", fontsize=fs * 0.95, color=INK2)
    save(fig, name)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "font.family": "DejaVu Sans"})
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(R / "experiment_logs/runs.csv")
    preds = pd.read_csv(R / "experiment_logs/predictions.csv")
    hists = json.load(open(R / "experiment_logs/histories.json"))
    cost = pd.read_csv(R / "tables/costs.csv", index_col=0)
    t1 = pd.read_csv(R / "tables/table1_dataset_statistics.csv")
    summ = json.load(open(R / "summary.json"))
    v1 = json.load(open(R / "v1_full52/summary.json")) if (R / "v1_full52/summary.json").exists() else None
    g = runs.groupby("model")
    facts = dict(feature_set=summ.get("feature_set"), hardware=summ["hardware"],
                 selected_configs=summ["selected_configs"], runs_per_model=g.size().to_dict())

    # ---------------- Table 1: dataset
    rows = [[r.movement_name.replace("_", " "), str(r.subjects), str(r.reps), str(r.correct), str(r.incorrect),
             f"{r.median_frames:.0f} ({r.min_frames}--{r.max_frames})"] for r in t1.itertuples()]
    rows.append(["Total", "10", str(t1.reps.sum()), str(t1.correct.sum()), str(t1.incorrect.sum()), "--"])
    tex_table(OUT / "tables/table1_dataset.tex",
              ["Movement", "Subjects", "Reps", "Correct", "Incorrect", "Frames, median (range)"], rows,
              "UI-PRMD Kinect~v2 data used (30\\,Hz). Labels come from the dataset (\\texttt{\\_inc} files). "
              "Split: 5 subject-grouped folds (2 test, 2 validation, 6 training subjects).", "tab:data", "lrrrrr")
    facts["dataset"] = t1.to_dict(orient="records")

    # ---------------- Table 2: M0 / M1 / M2 quality + cost
    def qc(m):
        s = g.get_group(m)
        c = cost.loc[m]
        return [NAME[m].replace("·", "--"), pm(s.accuracy), pm(s.macro_f1), f"{int(c.params):,}",
                f"{c.size_mb:.3f}", f"{c.latency_ms_median:.2f}", f"{c.batch64_ms_per_rep:.3f}"]
    tex_table(OUT / "tables/table2_main.tex",
              ["Model", "Acc. (\\%)", "Macro-F1 (\\%)", "Params", "Size (MB)", "Lat. b=1 (ms)", "ms/rep b=64"],
              [qc(m) for m in ("m0", "m1", "m2_int8")],
              "Form classification on held-out subjects (mean $\\pm$ std over 5 subject-grouped folds $\\times$ 3 "
              "seeds = 15 runs) and cost of classifying one 60-frame repetition on a laptop CPU (1 thread, "
              "median of 2{,}000 interleaved calls). Exercise recognition: 99.3--99.8\\% for all three.",
              "tab:main", "lrrrrrr", star=True)
    facts["table2"] = {m: dict(acc=[float(100 * g.get_group(m).accuracy.mean()), float(100 * g.get_group(m).accuracy.std())],
                               macro_f1=[float(100 * g.get_group(m).macro_f1.mean()), float(100 * g.get_group(m).macro_f1.std())],
                               precision=float(100 * g.get_group(m).precision.mean()),
                               recall=float(100 * g.get_group(m).recall.mean()),
                               exercise_acc=float(100 * g.get_group(m).exercise_acc.mean()),
                               **{k: float(v) for k, v in cost.loc[m].items()})
                       for m in ("m0", "m1", "m2_int8", "tcn")}

    # ---------------- Table 3: ablation
    base = g.get_group("m1").macro_f1.mean()
    abl = ["m1", "m1_shuffled", "m1_subset", "m2_int8", "m2_int8_linear_only", "m1_prune50", "m1_prune50_int8", "tcn"]
    rows = []
    for m in abl:
        s = g.get_group(m).macro_f1
        c = cost.loc[m]
        d = "--" if m == "m1" else f"{100 * (s.mean() - base):+.1f}"
        rows.append([NAME[m], pm(s), d, f"{c.size_mb:.3f}", f"{c.latency_ms_median:.2f}"])
    tex_table(OUT / "tables/table3_ablation.tex",
              ["Variant", "Macro-F1 (\\%)", "$\\Delta$ vs M1", "Size (MB)", "Lat. (ms)"], rows,
              "Ablations (15 runs each): temporal order, velocity features, and where the efficiency technique "
              "is applied. Unstructured pruning keeps dense tensors, so it changes neither size nor latency.",
              "tab:ablation", "lrrrr")
    tests = {f"{a}_vs_{b}": paired(runs, a, b) for a, b in
             [("m1", "m0"), ("m2_int8", "m1"), ("m2_int8", "m0"), ("m1_shuffled", "m1"), ("m1", "m1_subset"),
              ("tcn", "m1"), ("tcn", "m0")]}
    facts["paired_tests"] = tests
    facts["hypotheses"] = summ["hypotheses"]
    facts["best_epoch_mean"] = {m: float(g.get_group(m).best_epoch.mean()) for m in ("m0", "m1", "tcn")}

    # ---------------- Table 4: iteration v1 -> v2 and the cross-domain pilot
    if v1:
        rows = []
        for m in ("m0", "m1", "m2_int8"):
            a, b = v1["table2"][m]["macro_f1"], f"{100 * g.get_group(m).macro_f1.mean():.1f} $\\pm$ {100 * g.get_group(m).macro_f1.std():.1f}"
            rows.append([NAME[m], a.replace("±", "$\\pm$"), b])
        tex_table(OUT / "tables/table4_iterations.tex", ["Model", "v1: 52 features", "v2: 24 robust features"], rows,
                  "Macro-F1 (\\%) of the two feature sets on UI-PRMD (same folds and seeds). v1 used raw joint "
                  "coordinates; v2 replaced them after live webcam tests (Section~5).", "tab:iter", "lrr")
        facts["v1_macro_f1"] = {m: v1["table2"][m]["macro_f1"] for m in ("m0", "m1", "m2_int8")}

    # ---------------- figures
    # Fig 1: M2 architecture / pipeline (report size + wide poster size)
    draw_architecture(plt, FancyBboxPatch, (7.2, 2.3), "fig1_architecture")
    draw_architecture(plt, FancyBboxPatch, (12.0, 2.0), "poster_architecture")

    # Fig 2: training curves (fold 0, seed 0) + confusion of M2
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for ax, m in zip(axes[:2], ("m0", "m1")):
        h = pd.DataFrame(hists[f"{m}_f0_s0"])
        ax.plot(h.epoch, h.train_loss, color=COL[m], lw=1.8, label="train")
        ax.plot(h.epoch, h.val_loss, color=COL[m], lw=1.8, ls="--", label="validation")
        ax.set_title(NAME[m], fontsize=8.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(frameon=False, fontsize=7)
        style(ax)
    cm = np.zeros((2, 2), int)
    for c in runs[runs.model == "m2_int8"].confusion:
        cm += np.array(json.loads(c))
    ax = axes[2]
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["correct", "incorrect"], fontsize=7)
    ax.set_yticks([0, 1], ["correct", "incorrect"], fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("M2 confusion (15 runs)", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig2_curves_confusion")
    plt.close(fig)
    facts["m2_confusion_sum"] = cm.tolist()

    # Fig 3: quality vs cost (labels placed by hand to avoid overlap)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    offs = {"m0": (7, 4), "m1": (-6, -15), "m2_int8": (-22, 9), "tcn": (6, 8)}
    for m in ("m0", "m1", "m2_int8", "tcn"):
        f = g.get_group(m).macro_f1
        x = cost.loc[m, "latency_ms_median"]
        ax.errorbar(x, 100 * f.mean(), yerr=100 * f.std(ddof=1), fmt="o", ms=7, color=COL[m], capsize=3, lw=1.6,
                    mec="white", mew=1.5)
        ax.annotate(NAME[m].split(" · ")[0] if m != "tcn" else "TCN", (x, 100 * f.mean()), xytext=offs[m],
                    textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("CPU latency per repetition (ms, log scale)")
    ax.set_ylabel("form macro-F1 (%)")
    style(ax)
    fig.tight_layout()
    save(fig, "fig3_quality_vs_latency")
    plt.close(fig)

    # Fig 4: ablation bars
    order = ["m1", "m1_shuffled", "m1_subset", "m2_int8", "m1_prune50", "m1_prune50_int8"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [100 * g.get_group(m).macro_f1.mean() for m in order],
            xerr=[100 * g.get_group(m).macro_f1.std() for m in order],
            color=[COL.get(m, COL["other"]) for m in order], height=0.6, capsize=2.5,
            error_kw=dict(ecolor=INK2, lw=0.9))
    ax.set_yticks(y, [NAME[m] for m in order], fontsize=7.5)
    ax.set_xlabel("form macro-F1 (%)")
    ax.set_xlim(40, 90)
    style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig4_ablation")
    plt.close(fig)

    # Fig 5: per-subject macro-F1 (error analysis)
    ps = (preds[preds.model.isin(["m0", "m1", "m2_int8"])]
          .assign(pred=lambda d: (d.prob_incorrect > 0.5).astype(int))
          .groupby(["model", "subject"])[["y_form", "pred"]]
          .apply(lambda d: f1_score(d.y_form, d.pred, average="macro", zero_division=0)).unstack("model"))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for k, m in enumerate(("m0", "m1", "m2_int8")):
        ax.plot(ps.index + (k - 1) * 0.17, 100 * ps[m], "o", ms=5.5, color=COL[m], mec="white", mew=1,
                label=NAME[m].split(" · ")[0])
    ax.set_xticks(ps.index)
    ax.set_xlabel("test subject")
    ax.set_ylabel("form macro-F1 (%)")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax)
    fig.tight_layout()
    save(fig, "fig5_per_subject")
    plt.close(fig)
    facts["per_subject_f1"] = {m: {int(k): round(float(v) * 100, 1) for k, v in ps[m].items()} for m in ps}

    # Poster results strip: val curves, quality vs latency, ablation, confusion
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1.25, 0.75]))
    ax = axes[0]
    for m in ("m0", "m1"):
        h = pd.DataFrame(hists[f"{m}_f0_s0"])
        ax.plot(h.epoch, h.train_loss, color=COL[m], lw=1.6)
        ax.plot(h.epoch, h.val_loss, color=COL[m], lw=1.6, ls="--")
    ax.set_title("Loss, fold 0 (solid train, dashed val)", fontsize=8)
    ax.text(0.97, 0.9, "M0", color=COL["m0"], transform=ax.transAxes, ha="right", fontsize=8)
    ax.text(0.97, 0.78, "M1", color=COL["m1"], transform=ax.transAxes, ha="right", fontsize=8)
    ax.set_xlabel("epoch", fontsize=8)
    style(ax)
    ax = axes[1]
    for m in ("m0", "m1", "m2_int8", "tcn"):
        f = g.get_group(m).macro_f1
        x = cost.loc[m, "latency_ms_median"]
        ax.errorbar(x, 100 * f.mean(), yerr=100 * f.std(ddof=1), fmt="o", ms=5, color=COL[m], capsize=2, lw=1.2)
        ax.annotate({"m0": "M0", "m1": "M1", "m2_int8": "M2", "tcn": "TCN"}[m], (x, 100 * f.mean()),
                    xytext=(-15, 3) if m == "m1" else (5, 3), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("CPU ms per rep (log)", fontsize=8)
    ax.set_title("Macro-F1 (%) vs latency", fontsize=8)
    style(ax)
    ax = axes[2]
    order2 = ["m1", "m1_shuffled", "m1_subset", "m2_int8"]
    yy = np.arange(len(order2))[::-1]
    ax.barh(yy, [100 * g.get_group(m).macro_f1.mean() for m in order2], color=[COL.get(m, COL["other"]) for m in order2],
            height=0.6)
    for yv, m in zip(yy, order2):
        ax.text(100 * g.get_group(m).macro_f1.mean() + 0.6, yv, f"{100 * g.get_group(m).macro_f1.mean():.1f}",
                va="center", fontsize=7.5)
    ax.set_yticks(yy, ["M1 LSTM", "frames shuffled", "no velocities", "M2 (INT8)"], fontsize=7.5)
    ax.set_xlim(50, 80)
    ax.set_title("Ablation: macro-F1 (%)", fontsize=8)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax = axes[3]
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["ok", "bad"], fontsize=7.5)
    ax.set_yticks([0, 1], ["ok", "bad"], fontsize=7.5)
    ax.set_title("M2 confusion (true × pred)", fontsize=8)
    fig.tight_layout()
    save(fig, "poster_results_strip")
    plt.close(fig)

    # error analysis by movement and label (M2)
    m2 = preds[preds.model == "m2_int8"].assign(ok=lambda d: ((d.prob_incorrect > 0.5).astype(int) == d.y_form))
    facts["m2_accuracy_by_movement_label"] = {f"m{mv:02d}_{'incorrect' if y else 'correct'}": round(100 * v, 1)
                                              for (mv, y), v in m2.groupby(["movement", "y_form"]).ok.mean().items()}
    dc = R / "tables/deploy_check.txt"
    if dc.exists():
        facts["deploy_check"] = dc.read_text()
    json.dump(facts, open(OUT / "facts.json", "w"), indent=2, default=float)
    print("report assets written to", OUT.resolve())


if __name__ == "__main__":
    main()
