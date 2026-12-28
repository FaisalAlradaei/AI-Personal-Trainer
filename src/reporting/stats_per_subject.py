"""Run: python -m src.reporting.stats_per_subject
Paired comparisons at the level of test subjects (10) and fold means (5), two-sided Wilcoxon.
The 15 runs per model reuse the same 10 subjects, so they are not independent."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

P = [pd.read_csv("results/experiment_logs/predictions.csv"),
     pd.read_csv("results/revision/predictions.csv")]
b = pd.read_csv("results/revision/baselines_predictions.csv").rename(columns={"y": "y_form"})
P = pd.concat(P)
P["pred"] = (P.prob_incorrect >= 0.5).astype(int)
P = pd.concat([P, b])
S = P.groupby(["model", "subject"])[["y_form", "pred"]].apply(
    lambda g: f1_score(g.y_form, g.pred, average="macro")).unstack() * 100
R = pd.concat([pd.read_csv("results/experiment_logs/runs.csv"), pd.read_csv("results/revision/runs.csv"),
               pd.read_csv("results/revision/baselines_runs.csv")])
F = R.groupby(["model", "fold"]).macro_f1.mean().unstack() * 100


def w(d):
    d = d[np.abs(d) > 1e-9]
    return float(wilcoxon(d).pvalue) if len(d) else 1.0


pairs = [("m1", "m0"), ("m2_int8", "m1"), ("m2_int8", "m0"), ("m1_shuffled", "m1"), ("m1", "m1_subset"),
         ("m1_shuffled_static", "m1_subset"), ("m1_small", "m0"), ("m1_small", "m1"), ("m1_small_int8", "m1_small"),
         ("tcn", "m0"), ("logreg", "m0"), ("rf", "m0")]
out = {}
for a, c in pairs:
    d, df = S.loc[a] - S.loc[c], F.loc[a] - F.loc[c]
    out[f"{a} vs {c}"] = dict(delta_subject=round(d.mean(), 2), wins=int((d > 1e-9).sum()), ties=int((d.abs() <= 1e-9).sum()),
                              p_subject=round(w(d), 3), p_fold=round(w(df), 3))
pd.DataFrame(out).T.to_csv("results/revision/paired_tests.csv")
S.round(2).to_csv("results/revision/per_subject_f1.csv")
print(pd.DataFrame(out).T)
