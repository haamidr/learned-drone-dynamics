"""Shared evaluation: one-step error, open-loop rollouts, plots, MLflow logging."""
import matplotlib

matplotlib.use("Agg")  # no display needed; figures go straight to MLflow
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch

from src.controller import fly
from src.simulator import DT, STATE_NAMES

HORIZONS = (20, 50, 100)
WIND_SWEEP = (0.25, 0.5, 1.0)  # horizontal wind forces (N) every model is also tested at


@torch.no_grad()
def one_step_mse(model, X, U, Y, W=None):
    return torch.mean((model(X, U, W) - Y) ** 2).item()


@torch.no_grad()
def rollout(model, n_rollouts=50, horizon=100, seed=123, wind=(0.0, 0.0)):
    """Open-loop multi-step prediction.

    The true drone flies under `hover_controller` in a constant `wind`; the recorded thrusts
    are replayed to the model, which only ever sees its own predictions after the first step.
    Models with a wind input (context_dim > 0) are told the true wind.
    Returns true and predicted states, both shaped (n_rollouts, horizon + 1, 6).
    """
    rng = np.random.default_rng(seed)
    true = np.zeros((n_rollouts, horizon + 1, 6))
    pred = np.zeros_like(true)
    context = torch.tensor([wind], dtype=torch.float32)
    for r in range(n_rollouts):
        x0 = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
        states, thrusts = fly(x0, horizon, rng, wind=wind)
        true[r] = states
        x = torch.tensor(x0, dtype=torch.float32)[None]
        pred[r, 0] = x0
        for k, u in enumerate(torch.tensor(thrusts, dtype=torch.float32)):
            x = model(x, u[None], context)
            pred[r, k + 1] = x[0].numpy()
    return true, pred


def plot_rollouts(true, pred, n_show=4, plot_steps=50):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in range(n_show):
        c = f"C{r}"
        ax1.plot(true[r, : plot_steps + 1, 0], true[r, : plot_steps + 1, 1], c=c, lw=2)
        ax1.plot(pred[r, : plot_steps + 1, 0], pred[r, : plot_steps + 1, 1], c=c, ls="--")
        ax1.plot(*true[r, 0, :2], "ko", ms=4)
    ax1.set(xlabel="x (m)", ylabel="z (m)",
            title=f"First {plot_steps * DT:.1f} s: true (solid) vs predicted (dashed)")
    ax1.axis("equal")

    t = np.arange(true.shape[1]) * DT
    err = np.linalg.norm(pred[:, :, :2] - true[:, :, :2], axis=-1)
    ax2.semilogy(t[1:], err.mean(0)[1:], label="mean")
    ax2.fill_between(t[1:], np.percentile(err, 10, 0)[1:], np.percentile(err, 90, 0)[1:],
                     alpha=0.3, label="10-90 percentile")
    ax2.set(xlabel="time (s)", ylabel="position error (m)", title="Rollout position error")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


def rollout_metrics(true, pred, prefix=""):
    abs_err = np.abs(pred - true)  # (N, H+1, 6)
    pos_err = np.linalg.norm(pred[:, :, :2] - true[:, :, :2], axis=-1).mean(0)
    metrics = {}
    for h in HORIZONS:
        metrics[f"{prefix}rollout_pos_err_{h}"] = float(pos_err[h])
        for i, name in enumerate(STATE_NAMES):
            metrics[f"{prefix}rollout_err_{name}_{h}"] = float(abs_err[:, h, i].mean())
    return pos_err, metrics


def log_evaluation(model, X_val, U_val, Y_val, W_val=None, winds=WIND_SWEEP):
    """Compute and log all evaluation metrics and plots to the active MLflow run.

    Rollouts are run without wind (unprefixed metrics, rollouts.png) and at every
    horizontal wind force in `winds` (metrics prefixed e.g. wind0.5_, rollouts_wind0.5.png).
    """
    model.eval()
    val_mse = one_step_mse(model, X_val, U_val, Y_val, W_val)
    mlflow.log_metric("final_val_one_step_mse", val_mse)
    results = {"val_one_step_mse": val_mse}

    for wx in (0.0, *winds):
        prefix = f"wind{wx:g}_" if wx else ""
        true, pred = rollout(model, wind=(wx, 0.0))
        pos_err, metrics = rollout_metrics(true, pred, prefix)
        mlflow.log_metrics(metrics)
        if not wx:
            for k in range(1, len(pos_err)):
                mlflow.log_metric("rollout_pos_err_curve", float(pos_err[k]), step=k)
        fig = plot_rollouts(true, pred)
        mlflow.log_figure(fig, f"rollouts{'_' + prefix.rstrip('_') if prefix else ''}.png")
        plt.close(fig)
        print(f"wind {wx:4.2f} N: rollout pos err " + "  ".join(
            f"{h * DT:.1f}s {pos_err[h]:.4f} m" for h in HORIZONS))
        results.update({f"{prefix}pos_err_{h}": float(pos_err[h]) for h in HORIZONS})
    return results
