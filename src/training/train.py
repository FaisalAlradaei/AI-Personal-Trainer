"""Train and test M0 / M1 / M2 (+ ablations) with subject-grouped 5-fold CV x 3 seeds.

Stages (run in this order; each writes to results/experiment_logs/):
  python -m src.training.train select   # grid search on VALIDATION folds only, seed 0
  python -m src.training.train main     # 5 folds x 3 seeds for every model, test once per run
  python -m src.training.train deploy   # final M1 for the app (no test claim), M2 built at load

The test subjects of a fold are never used for training, early stopping or model selection.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.models import GRIDS, build_model
from src.models.compression import VARIANTS, sparsity
from src.utils.metrics import form_metrics

LOGS = Path("results/experiment_logs")
CKPT = Path("models/cv")
DEPLOY = Path("models/deploy")


# ------------------------------------------------------------------ data

def load(npz_path, splits_path):
    d = np.load(npz_path)
    splits = json.load(open(splits_path))
    return dict(X=d["X"].astype(np.float32), y_form=d["y_form"].astype(np.int64),
                y_ex=d["y_ex"].astype(np.int64), subject=d["subject"], movement=d["movement"],
                episode=d["episode"], folds=splits["folds"], n_ex=len(splits["movements"]),
                T=splits["T"], feature_set=splits.get("feature_set", "full52"),
                feature_names=splits["feature_names"], subset=splits.get("ablation_subset", 36))


def fold_indices(subject, fold):
    pick = lambda subs: np.where(np.isin(subject, subs))[0]
    tr, va, te = pick(fold["train"]), pick(fold["val"]), pick(fold["test"])
    assert not (set(subject[tr]) & set(subject[te])), "leakage"
    return tr, va, te


class Normalizer:
    """z-score per feature; statistics from TRAINING repetitions only."""

    def __init__(self, X_train):
        flat = X_train.reshape(-1, X_train.shape[-1])
        self.mean = flat.mean(0)
        self.std = np.maximum(flat.std(0), 1e-6)

    def __call__(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist())


def select_features(X, model_name, subset):
    """Feature ablation: keep only the first `subset` features (robust24: the 12 static measures,
    i.e. no velocities; full52: the 36 coordinates)."""
    return X[..., :subset] if model_name in ("m1_subset", "m1_coords", "m1_shuffled_static") else X


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ train / predict

@torch.no_grad()
def predict(model, X, device="cpu", batch=256, seed=0):
    model.eval()
    torch.manual_seed(seed)  # only matters for the time-shuffle ablation
    probs, ex = [], []
    for i in range(0, len(X), batch):
        e, f = model(torch.from_numpy(X[i:i + batch]).to(device))
        probs.append(torch.sigmoid(f).cpu().numpy())
        ex.append(e.argmax(1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(ex)


def train_one(name, cfg, Xtr, yf_tr, ye_tr, Xva, yf_va, ye_va, n_ex, seed, device,
              max_epochs=150, patience=20, lr=1e-3, batch=32):
    set_seed(seed)
    model = build_model(name, Xtr.shape[-1], n_ex, **cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos, neg = yf_tr.sum(), len(yf_tr) - yf_tr.sum()
    ratio = neg / max(pos, 1)
    pos_weight = torch.tensor(float(ratio) if not 0.67 <= ratio <= 1.5 else 1.0,
                              dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce = nn.CrossEntropyLoss()
    Xtr_t, Xva_t = torch.from_numpy(Xtr).to(device), torch.from_numpy(Xva).to(device)
    yf_t, ye_t = torch.from_numpy(yf_tr).float().to(device), torch.from_numpy(ye_tr).to(device)
    yfv_t, yev_t = torch.from_numpy(yf_va).float().to(device), torch.from_numpy(ye_va).to(device)
    gen = torch.Generator().manual_seed(seed)

    hist, best, best_key, wait = [], None, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch].to(device)
            xb, fb, eb = Xtr_t[idx], yf_t[idx], ye_t[idx]
            if getattr(model, "frame_level", False):          # M0: every frame is a sample
                B, T, F = xb.shape
                e, f = model.frame_forward(xb.reshape(B * T, F))
                loss = ce(e, eb.repeat_interleave(T)) + bce(f, fb.repeat_interleave(T))
            else:
                e, f = model(xb)
                loss = ce(e, eb) + bce(f, fb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        # validation at the repetition level (same unit for every model)
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed)
            e, f = model(Xva_t)
            val_loss = (ce(e, yev_t) + bce(f, yfv_t)).item()
            val_pred = (torch.sigmoid(f) > 0.5).long().cpu().numpy()
        val_f1 = form_metrics(yf_va, val_pred)["macro_f1"]
        hist.append(dict(epoch=epoch, train_loss=tot / n, val_loss=val_loss, val_f1=val_f1))
        key = (val_f1, -val_loss)
        if best_key is None or key > best_key:
            best_key, best, wait = key, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best)
    best_epoch = max(hist, key=lambda h: (h["val_f1"], -h["val_loss"]))["epoch"]
    return model, hist, best_epoch, best_key[0]


def run_fold(name, cfg, D, fold, seed, device, **kw):
    tr, va, te = fold_indices(D["subject"], fold)
    norm = Normalizer(D["X"][tr])
    X = select_features(norm(D["X"]), name, D["subset"])
    model, hist, best_epoch, val_f1 = train_one(
        name, cfg, X[tr], D["y_form"][tr], D["y_ex"][tr], X[va], D["y_form"][va], D["y_ex"][va],
        D["n_ex"], seed, device, **kw)
    return model, hist, best_epoch, val_f1, X, te


def score(model, X, D, te, seed, device="cpu"):
    prob, ex = predict(model, X[te], device, seed=seed)
    m = form_metrics(D["y_form"][te], (prob > 0.5).astype(int))
    m["exercise_acc"] = float((ex == D["y_ex"][te]).mean())
    return m, prob, ex


# ------------------------------------------------------------------ stages

def stage_select(D, args, device):
    rows = []
    for name in args.models:
        for ci, cfg in enumerate(GRIDS[name]):
            for fold in D["folds"]:
                _, _, be, vf1, _, _ = run_fold(name, cfg, D, fold, 0, device,
                                               max_epochs=args.epochs, patience=args.patience)
                rows.append(dict(model=name, cfg_id=ci, cfg=json.dumps(cfg), fold=fold["fold"],
                                 val_macro_f1=vf1, best_epoch=be))
                print(f"[select] {name} cfg{ci} fold{fold['fold']} val F1={vf1:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(LOGS / "grid_search.csv", index=False)
    chosen = {}
    for name, g in df.groupby("model"):
        best = g.groupby("cfg").val_macro_f1.mean().idxmax()
        chosen[name] = json.loads(best)
    json.dump(chosen, open(LOGS / "selected_configs.json", "w"), indent=2)
    print("Selected (by mean validation macro-F1, seed 0):", chosen)


def stage_main(D, args, device):
    chosen = json.load(open(LOGS / "selected_configs.json"))
    cfg_for = lambda n: chosen["m1"] if n.startswith("m1") else chosen[n]
    runs, preds, hists = [], [], {}
    CKPT.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for seed in args.seeds:
            for fold in D["folds"]:
                t0 = time.time()
                model, hist, be, vf1, X, te = run_fold(name, cfg_for(name), D, fold, seed, device,
                                                       max_epochs=args.epochs, patience=args.patience)
                hists[f"{name}_f{fold['fold']}_s{seed}"] = hist
                torch.save(model.state_dict(), CKPT / f"{name}_f{fold['fold']}_s{seed}.pt")
                model = model.cpu()
                variants = {name: model}
                if name == "m1":
                    variants.update({v: fn(model) for v, fn in VARIANTS.items()})
                for vname, vm in variants.items():
                    m, prob, ex = score(vm, X, D, te, seed)
                    runs.append(dict(model=vname, fold=fold["fold"], seed=seed, best_epoch=be,
                                     val_macro_f1=vf1, sparsity=sparsity(vm) if "prune" in vname else 0.0,
                                     test_subjects=json.dumps(fold["test"]), **m))
                    preds += [dict(model=vname, fold=fold["fold"], seed=seed, idx=int(i),
                                   subject=int(D["subject"][i]), movement=int(D["movement"][i]),
                                   episode=int(D["episode"][i]), y_form=int(D["y_form"][i]),
                                   prob_incorrect=float(p), y_ex=int(D["y_ex"][i]), ex_pred=int(e))
                              for i, p, e in zip(te, prob, ex)]
                print(f"[main] {name} fold{fold['fold']} seed{seed}: test F1="
                      f"{runs[-len(variants)]['macro_f1']:.3f} ({time.time() - t0:.0f}s)")
                pd.DataFrame(runs).to_csv(LOGS / "runs.csv", index=False)  # saved as we go
    pd.DataFrame(preds).to_csv(LOGS / "predictions.csv", index=False)
    json.dump(hists, open(LOGS / "histories.json", "w"))


def stage_deploy(D, args, device):
    """Final model for the app: M1 with the selected config, trained on every subject except
    the validation pair of fold 0 (used for early stopping). It has NO test score of its own;
    the reported numbers are the cross-validated ones."""
    chosen = json.load(open(LOGS / "selected_configs.json"))
    fold = D["folds"][0]
    va_subs = fold["val"]
    tr = np.where(~np.isin(D["subject"], va_subs))[0]
    va = np.where(np.isin(D["subject"], va_subs))[0]
    norm = Normalizer(D["X"][tr])
    X = norm(D["X"])
    model, hist, be, vf1 = train_one("m1", chosen["m1"], X[tr], D["y_form"][tr], D["y_ex"][tr],
                                     X[va], D["y_form"][va], D["y_ex"][va], D["n_ex"], 0, device,
                                     max_epochs=args.epochs, patience=args.patience)
    DEPLOY.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), DEPLOY / "m1_state.pt")
    splits = json.load(open(args.splits))
    names = {1: "squat", 3: "lunge", 4: "side_lunge"}
    json.dump(dict(model="m1", config=chosen["m1"], n_features=X.shape[-1], n_exercises=D["n_ex"],
                   T=D["T"], exercises=[names[m] for m in splits["movements"]],
                   feature_set=D["feature_set"], feature_names=D["feature_names"], normalizer=norm.to_dict(), threshold=0.5,
                   best_epoch=be, val_macro_f1=vf1, val_subjects=va_subs,
                   note="Deployed as M2 = INT8 dynamic quantisation applied at load time."),
              open(DEPLOY / "deploy_config.json", "w"), indent=2)
    print(f"Deploy model saved (val F1 {vf1:.3f} on subjects {va_subs}, epoch {be}).")


def main():
    global LOGS, CKPT, DEPLOY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "main", "deploy"])
    ap.add_argument("--data", default="data/processed/uiprmd_T60.npz")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--logs", default=str(LOGS))
    args = ap.parse_args()
    default_logs = LOGS
    LOGS = Path(args.logs)
    # smoke tests write elsewhere; compare resolved paths (Windows writes "\\", not "/")
    if LOGS.resolve() != Path(default_logs).resolve():
        CKPT, DEPLOY = LOGS / "cv_ckpt", LOGS / "deploy"
    LOGS.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    D = load(args.data, args.splits)
    if args.stage == "select":
        args.models = args.models or ["m0", "m1", "tcn"]
        stage_select(D, args, device)
    elif args.stage == "main":
        args.models = args.models or ["m0", "m1", "tcn", "m1_shuffled", "m1_subset"]
        stage_main(D, args, device)
    else:
        stage_deploy(D, args, device)


if __name__ == "__main__":
    main()
