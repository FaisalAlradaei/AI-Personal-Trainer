"""Model registry. Every model maps (B, T, F) -> (exercise logits, form logit)."""
from .lstm import LSTMClassifier
from .mlp import FrameMLP
from .temporal_cnn import TinyTCN

# hyper-parameter grids searched on VALIDATION folds only (same size for every model)
GRIDS = {
    "m0": [dict(hidden=h, dropout=d) for h in (32, 64) for d in (0.2, 0.4)],
    "m1": [dict(hidden=h, dropout=d) for h in (32, 64) for d in (0.2, 0.4)],
    "tcn": [dict(channels=c, dropout=d) for c in (16, 32) for d in (0.2, 0.4)],
}


def build_model(name, n_features, n_exercises, **cfg):
    if name == "m0":
        return FrameMLP(n_features, n_exercises=n_exercises, **cfg)
    if name in ("m1", "m1_subset", "m1_coords"):
        return LSTMClassifier(n_features, n_exercises=n_exercises, **cfg)
    if name == "m1_shuffled":
        return LSTMClassifier(n_features, n_exercises=n_exercises, shuffle_time=True, **cfg)
    if name == "tcn":
        return TinyTCN(n_features, n_exercises=n_exercises, **cfg)
    raise ValueError(name)
