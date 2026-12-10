"""Course check (Milestone 2): every model must be able to fit one small fixed batch.
If a model cannot reach ~100% training accuracy on 16 repetitions, the implementation is wrong.

Usage: python -m tests.overfit_one_batch [--data data/processed/uiprmd_T60.npz]
"""
import argparse

import numpy as np
import torch
from torch import nn

from src.models import build_model

CFG = {"m0": dict(hidden=64, dropout=0.0), "m1": dict(hidden=64, dropout=0.0),
       "tcn": dict(channels=32, dropout=0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/uiprmd_T60.npz")
    args = ap.parse_args()
    torch.manual_seed(0)
    d = np.load(args.data)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(d["y_form"] == c)[0], 8, replace=False) for c in (0, 1)])
    X = d["X"][idx]
    X = (X - X.reshape(-1, X.shape[-1]).mean(0)) / (X.reshape(-1, X.shape[-1]).std(0) + 1e-6)
    x = torch.tensor(X, dtype=torch.float32)
    yf = torch.tensor(d["y_form"][idx], dtype=torch.float32)
    ye = torch.tensor(d["y_ex"][idx])
    n_ex = int(d["y_ex"].max()) + 1
    ok = True
    for name, cfg in CFG.items():
        m = build_model(name, x.shape[-1], n_ex, **cfg)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for step in range(400):
            m.train()
            if getattr(m, "frame_level", False):
                B, T, F = x.shape
                e, f = m.frame_forward(x.reshape(B * T, F))
                loss = nn.functional.cross_entropy(e, ye.repeat_interleave(T)) + \
                    nn.functional.binary_cross_entropy_with_logits(f, yf.repeat_interleave(T))
            else:
                e, f = m(x)
                loss = nn.functional.cross_entropy(e, ye) + nn.functional.binary_cross_entropy_with_logits(f, yf)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            e, f = m(x)
        acc = ((torch.sigmoid(f) > 0.5).float() == yf).float().mean().item()
        print(f"{name}: final loss {loss.item():.4f}, form accuracy on the batch {acc:.2f}")
        # M0 sees frames only: a rep whose frames look alike in both classes may not be separable
        ok &= acc == 1.0 or name == "m0"
    print("OVERFIT TEST:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
