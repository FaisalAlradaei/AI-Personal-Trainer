"""M2 = M1 + efficiency technique.

Main technique: post-training dynamic INT8 quantisation (PyTorch `quantize_dynamic`) of the
LSTM and Linear layers. Weights are stored as int8; activations are quantised on the fly.
Runs on CPU only (that is where the app runs).

Ablation variants:
  - INT8 on Linear layers only (shows where the saving comes from)
  - magnitude pruning (zeroing the smallest weights) with and without INT8
Note: unstructured pruning keeps dense tensors, so on its own it does NOT shrink the saved
file or speed up inference; we report that honestly rather than assume a gain.
"""
import copy

import torch
from torch import nn

try:  # torch >= 1.13
    from torch.ao.quantization import quantize_dynamic
except ImportError:  # older torch, or a future torch that removed torch.ao.quantization
    try:
        from torch.quantization import quantize_dynamic
    except ImportError:
        quantize_dynamic = None


def _select_engine():
    """fbgemm on x86 (Colab, most laptops), qnnpack on ARM (Apple Silicon)."""
    sup = torch.backends.quantized.supported_engines
    if torch.backends.quantized.engine not in sup or torch.backends.quantized.engine == "none":
        torch.backends.quantized.engine = "qnnpack" if "qnnpack" in sup else sup[0]


def int8_dynamic(model, layers=(nn.LSTM, nn.Linear)):
    if quantize_dynamic is None:
        raise RuntimeError("This PyTorch build has no eager-mode dynamic quantisation. "
                           "Install a version that has it, e.g. pip install torch==2.8.0")
    _select_engine()
    m = copy.deepcopy(model).cpu().eval()
    return quantize_dynamic(m, set(layers), dtype=torch.qint8)


@torch.no_grad()
def magnitude_prune(model, amount=0.5):
    """Zero the `amount` fraction of smallest-|w| entries in every weight matrix (per tensor)."""
    m = copy.deepcopy(model).cpu().eval()
    for name, p in m.named_parameters():
        if "weight" in name and p.dim() >= 2:
            k = int(amount * p.numel())
            if k > 0:
                thresh = p.abs().flatten().kthvalue(k).values
                p[p.abs() <= thresh] = 0.0
    return m


def sparsity(model):
    total = zeros = 0
    for name, p in model.named_parameters():
        if "weight" in name and p.dim() >= 2:
            total += p.numel()
            zeros += int((p == 0).sum())
    return zeros / max(total, 1)


VARIANTS = {
    "m2_int8": lambda m1: int8_dynamic(m1),
    "m2_int8_linear_only": lambda m1: int8_dynamic(m1, layers=(nn.Linear,)),
    "m1_prune50": lambda m1: magnitude_prune(m1, 0.5),
    "m1_prune50_int8": lambda m1: int8_dynamic(magnitude_prune(m1, 0.5)),
}
