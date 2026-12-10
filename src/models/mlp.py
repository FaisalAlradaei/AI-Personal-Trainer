"""M0: frame-level MLP baseline. It sees ONE frame at a time and never models temporal order.

Rep-level prediction = mean of the per-frame logits over the repetition, so M0 is scored on
exactly the same unit (one repetition) as M1 and M2.
"""
import torch
from torch import nn


class FrameMLP(nn.Module):
    frame_level = True  # trained on individual frames (each frame inherits its rep's labels)

    def __init__(self, n_features=52, hidden=64, dropout=0.3, n_exercises=2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.ex_head = nn.Linear(hidden, n_exercises)
        self.form_head = nn.Linear(hidden, 1)

    def frame_forward(self, x):
        """x: (N, F) -> exercise logits (N, n_ex), form logit (N,)"""
        h = self.body(x)
        return self.ex_head(h), self.form_head(h).squeeze(-1)

    def forward(self, x):
        """x: (B, T, F) -> rep-level logits (mean over frames)."""
        B, T, F = x.shape
        ex, form = self.frame_forward(x.reshape(B * T, F))
        return ex.reshape(B, T, -1).mean(1), form.reshape(B, T).mean(1)
