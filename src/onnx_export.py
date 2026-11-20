"""Export a model folder to ONNX, so the API can serve it with onnxruntime instead of torch.

    python -m src.onnx_export models/current      # add ONNX files to an existing folder

Every model folder written by src.drift.promote or src.export_model gets these next to
model.pt; this command is only for folders written before that:

- model.onnx: one step, (state (B, 6), thrusts (B, 2)[, context (B, C)]) -> next_state (B, 6)
  [, uncertainty (B,) for ensembles]. C is the wind (2) for wind-input models, the latent
  for history models (all members' latents for an ensemble).
- context.onnx (history models): (hist_states (B, K+1, 6), hist_thrusts (B, K, 2)) -> context
- onnx.json: what the API needs besides the graphs (history length, default context, delta
  std for monitoring, ensemble or not, wind checks) and the sha256 of the model.pt it was
  exported from, so a stale export is refused rather than served.

Uses torch's TorchScript-based exporter (dynamo=False): it handles these small graphs
exactly (max difference to torch ~1e-7); the newer dynamo exporter produced nothing here.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import torch

from src.model import build_model, load_weights

OPSET = 17


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serving_info(model):
    """Facts about a model that serving needs, as plain Python values (shared by both backends)."""
    info = {"history_len": model.history_len, "context_dim": model.context_dim,
            "ensemble": hasattr(model, "predict_with_uncertainty"),
            "needs_wind": bool(model.context_dim and not model.history_len),
            "default_context": model.default_context.tolist() if model.history_len else None,
            "fixed_wind": {}}
    norm = getattr(model, "out_norm", None)
    info["delta_std"] = norm.std.tolist() if norm is not None else [1.0] * _system(model).state_dim
    if info["needs_wind"]:
        # wind components that never varied in training (e.g. wz with --wind-max 1.0 0.0):
        # their normalizer std is clamped to ~0, so any other value is amplified ~1e6 times
        mean, std = model.in_norm.mean[-2:].tolist(), model.in_norm.std[-2:].tolist()
        info["fixed_wind"] = {str(i): mean[i] for i in range(2) if std[i] <= 1e-5}
    return info


def _system(model):
    """The model's System (planar or 3D); an ensemble's is its members'."""
    from src.model import get_system
    inner = model.members[0] if hasattr(model, "members") else model
    return getattr(inner, "system", get_system())


class _Step(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model, self.ensemble = model, hasattr(model, "predict_with_uncertainty")

    def forward(self, state, thrusts, context=None):
        if self.ensemble:
            return self.model.predict_with_uncertainty(state, thrusts, context)
        return self.model(state, thrusts, context)


class _Context(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hist_states, hist_thrusts):
        return self.model.make_context(hist_states, hist_thrusts)


def _export(module, args, path, inputs, outputs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the TorchScript exporter is deprecated, and says so
        torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs,
                          dynamic_axes={n: {0: "batch"} for n in inputs + outputs},
                          opset_version=OPSET, dynamo=False)


@torch.no_grad()
def write_onnx(model, folder):
    """Write model.onnx (+ context.onnx) and onnx.json into `folder`, next to its model.pt."""
    folder = Path(folder)
    model = model.eval()
    info = serving_info(model)
    C, K = info["context_dim"], info["history_len"]
    sys_ = _system(model)
    nx, nu = sys_.state_dim, sys_.input_dim
    u0 = 2.45 if sys_.name == "planar" else 0.07  # any thrust; roughly hover (trace input only)
    args, inputs = [torch.zeros(1, nx), torch.full((1, nu), u0)], ["state", "thrusts"]
    if C:
        args.append(torch.zeros(1, C))
        inputs.append("context")
    outputs = ["next_state", "uncertainty"] if info["ensemble"] else ["next_state"]
    _export(_Step(model), tuple(args), folder / "model.onnx", inputs, outputs)
    if K:
        _export(_Context(model), (torch.zeros(1, K + 1, nx), torch.full((1, K, nu), u0)),
                folder / "context.onnx", ["hist_states", "hist_thrusts"], ["context"])
    info.update(format=1, opset=OPSET, inputs=inputs, outputs=outputs,
                model_pt_sha256=file_sha256(folder / "model.pt"))
    (folder / "onnx.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir", nargs="+")
    args = p.parse_args()
    for d in map(Path, args.model_dir):
        cfg = json.loads((d / "config.json").read_text())
        model = load_weights(build_model(cfg), d / "model.pt").eval()
        info = write_onnx(model, d)
        files = ["model.onnx"] + (["context.onnx"] if info["history_len"] else [])
        print(f"{d}: wrote {', '.join(files)}, onnx.json")


if __name__ == "__main__":
    main()
