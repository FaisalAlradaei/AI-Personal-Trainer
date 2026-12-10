"""Additional experiment (not the required M2): tiny temporal CNN with depthwise-separable,
dilated 1D convolutions. Reported as an extra row so the LSTM-based M0 -> M1 -> M2 chain stays
the main comparison required by the course.
"""
from torch import nn


class DSBlock(nn.Module):
    def __init__(self, ch, kernel=5, dilation=1, dropout=0.2):
        super().__init__()
        pad = (kernel - 1) // 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation, groups=ch),  # depthwise
            nn.Conv1d(ch, ch, 1),                                                # pointwise
            nn.BatchNorm1d(ch), nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class TinyTCN(nn.Module):
    frame_level = False

    def __init__(self, n_features=52, channels=32, kernel=5, dilations=(1, 2, 4, 8),
                 dropout=0.2, n_exercises=2):
        super().__init__()
        self.inp = nn.Conv1d(n_features, channels, 1)
        self.blocks = nn.Sequential(*[DSBlock(channels, kernel, d, dropout) for d in dilations])
        self.ex_head = nn.Linear(channels, n_exercises)
        self.form_head = nn.Linear(channels, 1)

    def forward(self, x):
        """x: (B, T, F) -> exercise logits, form logit"""
        h = self.blocks(self.inp(x.transpose(1, 2))).mean(-1)
        return self.ex_head(h), self.form_head(h).squeeze(-1)
