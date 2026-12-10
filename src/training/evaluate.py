"""Turn the logged runs into the report's tables, figures and hypothesis verdicts.

Usage (after `train select` and `train main`):
    python -m src.training.evaluate

Reads  results/experiment_logs/{runs.csv, predictions.csv, histories.json, selected_configs.json}
       models/cv/*_f0_s0.pt  (for size / latency of the trained fold-0, seed-0 models)
Writes results/tables/*.csv + *.tex, results/figures/*.png, results/summary.json
Every number in the report must come from these files.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from src.models import build_model
from src.models.compression import VARIANTS
from src.utils.metrics import analytic_macs, count_params, cpu_latency_ms, hardware_info, size_mb

LABEL = {"m0": "M0 MLP (frame)", "m1": "M1 LSTM", "m2_int8": "M2 LSTM + INT8",
         "tcn": "Tiny TCN (extra)", "m1_shuffled": "M1, frame order shuffled",
         "m1_coords": "M1, coordinates only", "m1_subset": "M1, feature subset",
         "m2_int8_linear_only": "M2, INT8 on Linear only",
         "m1_prune50": "M1 + 50% pruning", "m1_prune50_int8": "M1 + 50% pruning + INT8"}
COLOR = {"m0": "#257de0", "m1": "#f47230", "m2_int8": "#00b894", "tcn": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
QUALITY = ["accuracy", "precision", "recall", "macro_f1", "exercise_acc"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def mean_std(s):
    return f"{100 * s.mean():.1f} ± {100 * s.std(ddof=1):.1f}"


# ------------------------------------------------------------------ cost

def measure_costs(chosen, T, n_ex, ckpt_dir, runs_models, latency_runs, n_feat=52, subset=36):
    """Size, parameters and MACs per model, and CPU latency measured INTERLEAVED (round-robin)
    so that every model sees the same machine conditions. Batch 1 = one live repetition;
    batch 64 = throughput when many repetitions are scored at once (reported as ms per rep)."""
    from src.utils.metrics import interleaved_latency_ms
    base, nets, rows = {}, {}, {}
    for name in ("m0", "m1", "tcn", "m1_subset", "m1_coords"):
        if name not in runs_models:
            continue
        cfg = chosen["m1"] if name.startswith("m1") else chosen[name]
        F = subset if name in ("m1_subset", "m1_coords") else n_feat
        m = build_model(name, F, n_ex, **cfg)
        ck = ckpt_dir / f"{name}_f0_s0.pt"
        if ck.exists():
            m.load_state_dict(torch.load(ck, map_location="cpu"))
        m.eval()
        base[name] = m
        nets[name] = (m, F)
        rows[name] = dict(params=count_params(m), size_mb=size_mb(m), macs=analytic_macs(m, T))
    if "m1" in base:
        for v, fn in VARIANTS.items():
            q = fn(base["m1"])
            nets[v] = (q, n_feat)
            rows[v] = dict(params=rows["m1"]["params"], size_mb=size_mb(q), macs=rows["m1"]["macs"])
    rounds = max(2, latency_runs // 100)
    lat1 = interleaved_latency_ms(nets, T, rounds=rounds, runs_per_round=100, batch=1)
    lat64 = interleaved_latency_ms(nets, T, rounds=max(2, rounds // 2), runs_per_round=10, batch=64)
    for k in nets:
        rows[k].update(latency_ms_median=lat1[k]["median"], latency_ms_iqr=lat1[k]["iqr"],
                       batch64_ms_per_rep=lat64[k]["median"] / 64)
    if "m1" in rows:
        rows["m1_shuffled"] = rows["m1"]  # identical network at inference
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ hypotheses

def paired(runs, a, b):
    p = runs.pivot_table(index=["fold", "seed"], columns="model", values="macro_f1")
    return p[a].values, p[b].values


def test_greater(x, y):
    d = x - y
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(x, y, alternative="greater").pvalue)


def hypotheses(runs, cost):
    out = {}
    m1, m0 = paired(runs, "m1", "m0")
    d1 = 100 * (m1 - m0).mean()
    p1 = test_greater(m1, m0)
    out["H1"] = dict(claim="M1 (LSTM) improves form macro-F1 over M0 (MLP) by >= 5 points",
                     mean_gain_points=d1, wilcoxon_p_one_sided=p1, n_pairs=len(m1),
                     supported=bool(d1 >= 5 and p1 < 0.05))
    m2, m1b = paired(runs, "m2_int8", "m1")
    _, m0b = paired(runs, "m2_int8", "m0")
    drop = 100 * (m1b - m2).mean()
    p_m2_m0 = test_greater(m2, m0b)
    size_ratio = cost.loc["m2_int8", "size_mb"] / cost.loc["m1", "size_mb"]
    lat_m1, lat_m2 = cost.loc["m1", "latency_ms_median"], cost.loc["m2_int8", "latency_ms_median"]
    conds = dict(size_at_most_50pct=bool(size_ratio <= 0.5), faster_than_m1=bool(lat_m2 < lat_m1),
                 f1_drop_at_most_1pt=bool(drop <= 1.0), still_better_than_m0=bool(p_m2_m0 < 0.05))
    out["H2"] = dict(claim="M2 (M1 + INT8) is <= 50% of M1's size and faster on CPU, loses <= 1 F1 "
                           "point vs M1, and still beats M0",
                     size_ratio=size_ratio, latency_m1_ms=lat_m1, latency_m2_ms=lat_m2,
                     latency_change_pct=100 * (lat_m2 - lat_m1) / lat_m1, f1_drop_points=drop,
                     wilcoxon_p_m2_gt_m0=p_m2_m0, conditions=conds, supported=all(conds.values()))
    return out


# ------------------------------------------------------------------ tables

def quality_table(runs, models):
    g = runs[runs.model.isin(models)].groupby("model")
    t = pd.DataFrame({k: g[k].apply(mean_std) for k in QUALITY}).loc[[m for m in models if m in g.groups]]
    t["runs"] = g.size()
    return t


def to_latex(df, path, caption, label):
    cols = "l" + "r" * len(df.columns)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             "Model & " + " & ".join(c.replace("_", r"\_").replace("%", r"\%") for c in df.columns) + r" \\",
             r"\midrule"]
    for idx, row in df.iterrows():
        cells = [str(v).replace("±", r"$\pm$").replace("%", r"\%") for v in row.values]
        lines.append(LABEL.get(idx, idx).replace("%", r"\%") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table*}"]
    Path(path).write_text("\n".join(lines))


# ------------------------------------------------------------------ figures

def figures(runs, preds, hists, cost, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK})

    # Fig: training curves (fold 0, seed 0)
    names = [n for n in ("m0", "m1", "tcn") if f"{n}_f0_s0" in hists]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.6), sharey=False)
    for ax, n in zip(np.atleast_1d(axes), names):
        h = pd.DataFrame(hists[f"{n}_f0_s0"])
        ax.plot(h.epoch, h.train_loss, color=COLOR[n], lw=2, label="train")
        ax.plot(h.epoch, h.val_loss, color=COLOR[n], lw=2, ls="--", label="validation")
        ax.set_title(LABEL[n], fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(frameon=False, fontsize=7)
        style(ax)
    fig.tight_layout()
    fig.savefig(figs / "fig_training_curves.png", dpi=200)
    plt.close(fig)

    # Fig: confusion matrix of M2 summed over all runs
    cm = np.zeros((2, 2), int)
    for c in runs[runs.model == "m2_int8"].confusion:
        cm += np.array(json.loads(c) if isinstance(c, str) else c)
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=11)
    ax.set_xticks([0, 1], ["correct", "incorrect"])
    ax.set_yticks([0, 1], ["correct", "incorrect"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("M2, all test folds × seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig_confusion_m2.png", dpi=200)
    plt.close(fig)

    # Fig: macro-F1 vs latency (quality-cost trade-off)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for n in ("m0", "m1", "m2_int8", "tcn"):
        if n not in cost.index or n not in set(runs.model):
            continue
        f = runs[runs.model == n].macro_f1
        x = cost.loc[n, "latency_ms_median"]
        ax.errorbar(x, 100 * f.mean(), yerr=100 * f.std(ddof=1), fmt="o", ms=8, color=COLOR[n],
                    capsize=3, lw=2, mec="white", mew=2)
        ax.annotate(LABEL[n], (x, 100 * f.mean()), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.margins(x=0.3, y=0.15)
    ax.set_xlabel("CPU latency per repetition, batch 1 (ms, median)")
    ax.set_ylabel("form macro-F1 (%)")
    style(ax)
    fig.tight_layout()
    fig.savefig(figs / "fig_f1_vs_latency.png", dpi=200)
    plt.close(fig)

    # Fig: ablation
    abl = [n for n in ("m1", "m1_shuffled", "m1_subset", "m1_coords", "m2_int8", "m2_int8_linear_only",
                       "m1_prune50", "m1_prune50_int8") if n in set(runs.model)]
    g = runs.groupby("model").macro_f1
    fig, ax = plt.subplots(figsize=(4.8, 0.42 * len(abl) + 0.8))
    y = np.arange(len(abl))[::-1]
    ax.barh(y, [100 * g.mean()[n] for n in abl], xerr=[100 * g.std(ddof=1)[n] for n in abl],
            color=[COLOR.get(n, "#9c9c9c") for n in abl], height=0.6, capsize=3,
            error_kw=dict(ecolor=INK2, lw=1))
    ax.set_yticks(y, [LABEL[n] for n in abl], fontsize=8)
    ax.set_xlabel("form macro-F1 (%), mean ± std over runs")
    style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(figs / "fig_ablation.png", dpi=200)
    plt.close(fig)

    # Fig: per-subject macro-F1 (error analysis)
    from sklearn.metrics import f1_score
    ps = (preds[preds.model.isin(["m0", "m1", "m2_int8"])]
          .assign(pred=lambda d: (d.prob_incorrect > 0.5).astype(int))
          .groupby(["model", "subject"])
          .apply(lambda d: f1_score(d.y_form, d.pred, average="macro", zero_division=0))
          .unstack("model"))
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for k, n in enumerate(("m0", "m1", "m2_int8")):
        if n in ps:
            ax.plot(ps.index + (k - 1) * 0.15, 100 * ps[n], "o", ms=7, color=COLOR[n],
                    mec="white", mew=1.5, label=LABEL[n])
    ax.set_xticks(ps.index)
    ax.set_xlabel("test subject")
    ax.set_ylabel("form macro-F1 (%)")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(figs / "fig_per_subject.png", dpi=200)
    plt.close(fig)
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/experiment_logs", type=Path)
    ap.add_argument("--ckpt", default="models/cv", type=Path)
    ap.add_argument("--splits", default="data/processed/splits.json", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--latency-runs", default=2000, type=int)
    args = ap.parse_args()
    tables, figs = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(args.logs / "runs.csv")
    preds = pd.read_csv(args.logs / "predictions.csv")
    hists = json.load(open(args.logs / "histories.json"))
    chosen = json.load(open(args.logs / "selected_configs.json"))
    splits = json.load(open(args.splits))
    T, n_ex = splits["T"], len(splits["movements"])
    n_feat, subset = len(splits["feature_names"]), splits.get("ablation_subset", 36)
    from src.data.features import FEATURE_SETS
    LABEL["m1_subset"] = FEATURE_SETS.get(splits.get("feature_set", "full52"), {}).get(
        "subset_label", "M1, feature subset")

    cost = measure_costs(chosen, T, n_ex, args.ckpt, set(runs.model), args.latency_runs, n_feat, subset)
    cost.to_csv(tables / "costs.csv")

    def cost_cols(models):
        c = cost.loc[[m for m in models if m in cost.index]]
        return pd.DataFrame({"params": c.params.astype(int).map("{:,}".format),
                             "size (MB)": c.size_mb.map("{:.3f}".format),
                             "MACs (M)": (c.macs / 1e6).map("{:.2f}".format),
                             "latency ms (IQR)": [f"{a:.2f} ({b:.2f})" for a, b in
                                                  zip(c.latency_ms_median, c.latency_ms_iqr)],
                             "ms/rep @ batch 64": c.batch64_ms_per_rep.map("{:.3f}".format)})

    main_models = ["m0", "m1", "m2_int8"]
    t2 = quality_table(runs, main_models).join(cost_cols(main_models))
    t2.to_csv(tables / "table2_main_comparison.csv")
    to_latex(t2.drop(columns="runs"), tables / "table2_main_comparison.tex",
             "Form classification (mean $\\pm$ std over 5 subject-grouped folds $\\times$ 3 seeds, %) "
             "and cost per repetition (batch 1, CPU, 1 thread).", "tab:main")
    abl_models = ["m1", "m1_shuffled", "m1_subset", "m1_coords", "m2_int8", "m2_int8_linear_only",
                  "m1_prune50", "m1_prune50_int8", "tcn"]
    t3 = quality_table(runs, abl_models)[["macro_f1", "accuracy"]].join(cost_cols(abl_models))
    t3.to_csv(tables / "table3_ablation.csv")
    to_latex(t3, tables / "table3_ablation.tex",
             "Ablations: temporal order, feature set, and efficiency technique.", "tab:ablation")

    hyp = hypotheses(runs, cost)
    ps = figures(runs, preds, hists, cost, figs)
    ps.to_csv(tables / "per_subject_f1.csv")

    m2p = preds[preds.model == "m2_int8"].groupby(["subject", "movement", "episode", "y_form"]) \
        .prob_incorrect.mean().reset_index()
    m2p["error"] = (m2p.prob_incorrect - m2p.y_form).abs()
    m2p.sort_values("error", ascending=False).head(20).to_csv(tables / "m2_worst_reps.csv", index=False)
    per_mv = (preds[preds.model.isin(main_models)]
              .assign(correct=lambda d: ((d.prob_incorrect > 0.5).astype(int) == d.y_form))
              .groupby(["model", "movement", "y_form"]).correct.mean().unstack(["movement", "y_form"]))
    per_mv.to_csv(tables / "accuracy_by_movement_and_label.csv")

    summary = dict(hardware=hardware_info(), feature_set=splits.get("feature_set", "full52"),
                   n_features=n_feat, selected_configs=chosen, hypotheses=hyp,
                   table2=json.loads(t2.to_json(orient="index")),
                   table3=json.loads(t3.to_json(orient="index")),
                   costs=json.loads(cost.to_json(orient="index")))
    json.dump(summary, open(args.out / "summary.json", "w"), indent=2, default=float)
    print(t2.to_string())
    print(t3.to_string())
    print(json.dumps(hyp, indent=2, default=float))


if __name__ == "__main__":
    main()
