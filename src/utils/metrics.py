"""Quality and cost metrics, measured the same way for every model."""
import io
import platform
import time

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def form_metrics(y_true, y_pred):
    """Binary form classification (1 = incorrect). Precision/recall are macro over both classes."""
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall=recall_score(y_true, y_pred, average="macro", zero_division=0),
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    )


# ---------------- cost ----------------

def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def size_mb(model):
    import torch
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def analytic_macs(model, T):
    """Multiply-accumulates for ONE repetition (B=1, T frames). Computed from the float model."""
    from src.models.lstm import LSTMClassifier
    from src.models.mlp import FrameMLP
    from src.models.temporal_cnn import TinyTCN
    if isinstance(model, FrameMLP):
        lin = [m for m in model.modules() if m.__class__.__name__ == "Linear"]
        return int(T * sum(m.in_features * m.out_features for m in lin))
    if isinstance(model, LSTMClassifier):
        h, F, L = model.lstm.hidden_size, model.lstm.input_size, model.lstm.num_layers
        rec = sum(4 * ((F if l == 0 else h) * h + h * h) for l in range(L))
        heads = h * (model.ex_head.out_features + 1)
        return int(T * rec + heads)
    if isinstance(model, TinyTCN):
        C = model.inp.out_channels
        F = model.inp.in_channels
        k = model.blocks[0].net[0].kernel_size[0]
        n_blocks = len(model.blocks)
        heads = C * (model.ex_head.out_features + 1)
        return int(T * (F * C + n_blocks * (C * k + C * C)) + heads)
    raise TypeError(type(model))


def cpu_latency_ms(model, T, F, warmup=50, runs=1000, threads=1):
    """Median and IQR latency (ms) for ONE repetition (batch 1) on CPU, fixed thread count."""
    import torch
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    x = torch.randn(1, T, F)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    q1, med, q3 = np.percentile(times, [25, 50, 75])
    return dict(latency_ms_median=float(med), latency_ms_iqr=float(q3 - q1))


def interleaved_latency_ms(models, T, rounds=10, runs_per_round=200, warmup=50, threads=1, batch=1):
    """Fairer CPU timing for several models: time them in ROUND-ROBIN order over many rounds, so
    background load and CPU frequency changes hit every model equally (timing models one after
    another made two identical networks differ by 45% in our first run).
    models: {name: (model, n_features)}. Returns {name: dict(median, iqr)} in ms per call."""
    import torch
    torch.set_num_threads(threads)
    times = {k: [] for k in models}
    with torch.inference_mode():
        xs = {k: torch.randn(batch, T, F) for k, (_, F) in models.items()}
        for k, (m, _) in models.items():
            m.eval()
            for _ in range(warmup):
                m(xs[k])
        for _ in range(rounds):
            for k, (m, _) in models.items():
                for _ in range(runs_per_round):
                    t0 = time.perf_counter()
                    m(xs[k])
                    times[k].append((time.perf_counter() - t0) * 1000)
    out = {}
    for k, t in times.items():
        q1, med, q3 = np.percentile(t, [25, 50, 75])
        out[k] = dict(median=float(med), iqr=float(q3 - q1))
    return out


def hardware_info():
    import torch
    return dict(platform=platform.platform(), processor=platform.processor() or platform.machine(),
                python=platform.python_version(), torch=torch.__version__,
                quant_engine=torch.backends.quantized.engine, latency_threads=1)
