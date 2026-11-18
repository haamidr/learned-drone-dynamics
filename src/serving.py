"""Model backends for the API: onnxruntime (the Docker image, no torch) or torch (development).

Both load a model folder and offer the same small interface on numpy arrays, so the API does
not care which one runs. torch is imported only by TorchBackend.

    MODEL_BACKEND=auto    onnx if the folder has an ONNX export and onnxruntime is installed,
                          else torch (default)
    MODEL_BACKEND=onnx    always onnxruntime (fails if the folder has no export)
    MODEL_BACKEND=torch   always torch
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


class OnnxBackend:
    kind = "onnx"

    def __init__(self, folder):
        import onnxruntime as ort
        folder = Path(folder)
        self.info = json.loads((folder / "onnx.json").read_text())
        sha = hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()
        if sha != self.info["model_pt_sha256"]:
            raise RuntimeError(f"{folder}/model.onnx was exported from a different model.pt; "
                               f"run: python -m src.onnx_export {folder}")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        session = lambda f: ort.InferenceSession(str(folder / f), opts,
                                                 providers=["CPUExecutionProvider"])
        self.step_session = session("model.onnx")
        self.context_session = session("context.onnx") if self.info["history_len"] else None
        dc = self.info["default_context"]
        self.default_context = None if dc is None else np.asarray([dc], dtype=np.float32)

    def context(self, hist_states, hist_thrusts):
        return self.context_session.run(None, {"hist_states": hist_states,
                                               "hist_thrusts": hist_thrusts})[0]

    def step(self, state, thrusts, context=None):
        feed = {"state": state, "thrusts": thrusts}
        if "context" in self.info["inputs"]:
            feed["context"] = context
        out = self.step_session.run(None, feed)
        return out[0][0], (float(out[1][0]) if self.info["ensemble"] else None)


class TorchBackend:
    kind = "torch"

    def __init__(self, folder):
        import torch

        from src.model import build_model, load_weights
        from src.onnx_export import serving_info
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text())
        self.torch = torch
        self.model = load_weights(build_model(cfg), folder / "model.pt").eval()
        self.info = serving_info(self.model)
        dc = self.info["default_context"]
        self.default_context = None if dc is None else np.asarray([dc], dtype=np.float32)

    def context(self, hist_states, hist_thrusts):
        with self.torch.no_grad():
            return self.model.make_context(self.torch.from_numpy(hist_states),
                                           self.torch.from_numpy(hist_thrusts)).numpy()

    def step(self, state, thrusts, context=None):
        t = self.torch
        args = (t.from_numpy(state), t.from_numpy(thrusts),
                None if context is None else t.from_numpy(np.ascontiguousarray(context)))
        with t.no_grad():
            if self.info["ensemble"]:
                mean, unc = self.model.predict_with_uncertainty(*args)
                return mean[0].numpy(), float(unc[0])
            return self.model(*args)[0].numpy(), None


def load_backend(folder, kind=None):
    kind = kind or os.environ.get("MODEL_BACKEND", "auto")
    if kind not in ("auto", "onnx", "torch"):
        raise ValueError(f"MODEL_BACKEND must be auto, onnx or torch, not {kind!r}")
    if kind == "auto":
        try:
            import onnxruntime  # noqa: F401
            has_ort = True
        except ImportError:
            has_ort = False
        kind = "onnx" if has_ort and onnx_is_current(folder) else "torch"
    return OnnxBackend(folder) if kind == "onnx" else TorchBackend(folder)


def onnx_is_current(folder):
    """The folder has an ONNX export of the model.pt it holds now."""
    folder = Path(folder)
    try:
        info = json.loads((folder / "onnx.json").read_text())
        sha = hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()
    except (OSError, ValueError):
        return False
    return info.get("model_pt_sha256") == sha
