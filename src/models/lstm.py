"""M1: M0's frame encoder idea replaced by an LSTM over the repetition (temporal modelling).

The deep-learning modification under test is *temporal modelling*: the LSTM reads the 60 frames
in order and classifies from its final hidden state. Ablation `shuffle_time=True` destroys the
frame order at train and test time, to check whether ORDER (not just more parameters) helps.
"""
import torch
from torch import nn


class LSTMClassifier(nn.Module):
    frame_level = False

    def __init__(self, n_features=52, hidden=64, layers=2, dropout=0.3, n_exercises=2,
                 shuffle_time=False):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.ex_head = nn.Linear(hidden, n_exercises)
        self.form_head = nn.Linear(hidden, 1)
        self.shuffle_time = shuffle_time

    def forward(self, x):
        """x: (B, T, F) -> exercise logits (B, n_ex), form logit (B,)"""
        if self.shuffle_time:
            x = x[:, torch.randperm(x.shape[1], device=x.device)]
        _, (h, _) = self.lstm(x)
        z = self.drop(h[-1])
        return self.ex_head(z), self.form_head(z).squeeze(-1)
