"""Load the TRAINED model for the app. No hard-coded predictions anywhere.

Default: M0 (frame-level MLP). In cross-validation M0 had the best form macro-F1 (73.9 vs 68.6)
and is about 50x faster than M2 at batch 1 (0.10 vs 5.02 ms), so it is the better model to deploy.
model="m2" loads the deployed M1 weights with INT8 dynamic quantisation applied at load time
(the same `int8_dynamic` function used in the experiments); model="m1" loads the float LSTM.
"""
import json
import time
from pathlib import Path

import numpy as np

from src.data.features import rep_features_set


class LivePredictor:
    def __init__(self, deploy_dir="models/deploy", model="m0", quantize=None):
        import torch

        from src.models.compression import int8_dynamic
        from src.models.lstm import LSTMClassifier
        from src.models.mlp import FrameMLP
        deploy_dir = Path(deploy_dir)
        if quantize is not None:  # backwards compatible: quantize=True/False meant M2/M1
            model = "m2" if quantize else "m1"
        if model == "m0" and not (deploy_dir / "m0_config.json").exists():
            model = "m2"  # M0 deploy files not trained yet: fall back to the old M2 app
        if model == "m0":
            self.cfg = json.load(open(deploy_dir / "m0_config.json"))
            net = FrameMLP(self.cfg["n_features"], n_exercises=self.cfg["n_exercises"], **self.cfg["config"])
            net.load_state_dict(torch.load(deploy_dir / "m0_state.pt", map_location="cpu"))
            net.eval()
            self.model, self.name = net, "M0 (frame MLP)"
        else:
            self.cfg = json.load(open(deploy_dir / "deploy_config.json"))
            net = LSTMClassifier(self.cfg["n_features"], n_exercises=self.cfg["n_exercises"],
                                 **self.cfg["config"])
            net.load_state_dict(torch.load(deploy_dir / "m1_state.pt", map_location="cpu"))
            net.eval()
            self.model = int8_dynamic(net) if model == "m2" else net
            self.name = "M2 (LSTM + INT8)" if model == "m2" else "M1 (LSTM)"
        self.mean = np.array(self.cfg["normalizer"]["mean"], dtype=np.float32)
        self.std = np.array(self.cfg["normalizer"]["std"], dtype=np.float32)
        self.T = self.cfg["T"]
        self.feature_set = self.cfg.get("feature_set", "full52")  # v1 deploy files had no key
        self.exercises = self.cfg["exercises"]
        self.threshold = self.cfg.get("threshold", 0.5)
        self._torch = torch
        torch.set_num_threads(1)

    def classify(self, P_rep):
        """P_rep: (frames, 12, 3) common joints, Y up -> (exercise, p_incorrect, ex_conf, ms)."""
        torch = self._torch
        x = (rep_features_set(P_rep, self.T, self.feature_set) - self.mean) / self.std
        t0 = time.perf_counter()
        with torch.inference_mode():
            e, f = self.model(torch.from_numpy(x[None].astype(np.float32)))
        ms = (time.perf_counter() - t0) * 1000
        ex_p = torch.softmax(e, -1)[0].numpy()
        return self.exercises[int(ex_p.argmax())], float(torch.sigmoid(f)[0]), float(ex_p.max()), ms
