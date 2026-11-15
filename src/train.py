"""Train the dynamics MLP, evaluate one-step and rollout error, log everything to MLflow."""
import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.generate_data import HOVER, THRUST_HIGH, THRUST_LOW
from src.model import DynamicsMLP
from src.simulator import step


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(path, val_frac, seed):
    d = np.load(path)
    X, U, Y = (torch.tensor(d[k], dtype=torch.float32) for k in ("states", "thrusts", "next_states"))
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    n_val = int(len(X) * val_frac)
    val, train = perm[:n_val], perm[n_val:]
    return (X[train], U[train], Y[train]), (X[val], U[val], Y[val])


@torch.no_grad()
def one_step_mse(model, X, U, Y):
    return torch.mean((model(X, U) - Y) ** 2).item()


def hover_controller(x, rng, noise=0.05):
    """Simple PD controller that keeps the true drone near level hover, plus thrust noise.

    It only exists so long test trajectories stay inside the training distribution;
    without it the open-loop drone tips over within ~50 steps.
    """
    _, _, vx, vz, phi, omega = x
    phi_ref = np.clip(0.1 * vx, -0.3, 0.3)  # lean against horizontal drift
    total = 2 * HOVER - 0.5 * vz
    diff = -0.5 * (phi - phi_ref) - 0.25 * omega  # u_right - u_left
    u = np.array([total - diff, total + diff]) / 2 + rng.normal(0.0, noise, size=2)
    return np.clip(u, THRUST_LOW, THRUST_HIGH)


@torch.no_grad()
def rollout_error(model, n_rollouts=50, horizon=100, seed=123):
    """Open-loop multi-step prediction error.

    The true drone flies under `hover_controller`; the recorded thrusts are replayed to the
    model, which only ever sees its own predictions after the first step.
    Returns an array of mean position error (m) at each step 1..horizon.
    """
    rng = np.random.default_rng(seed)
    errs = np.zeros((n_rollouts, horizon))
    for r in range(n_rollouts):
        x_true = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
        x_pred = torch.tensor(x_true, dtype=torch.float32)
        for k in range(horizon):
            u = hover_controller(x_true, rng)
            x_true = step(x_true, u)
            x_pred = model(x_pred[None], torch.tensor(u, dtype=torch.float32)[None])[0]
            errs[r, k] = np.linalg.norm(x_pred[:2].numpy() - x_true[:2])
    return errs.mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data", default="data/nominal.npz")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    set_seed(cfg["seed"])

    (Xtr, Utr, Ytr), (Xva, Uva, Yva) = load_data(args.data, cfg["val_frac"], cfg["seed"])
    model = DynamicsMLP(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"])
    model.fit_normalizers(Xtr, Utr, Ytr)
    target = model.out_norm.normalize(Ytr - Xtr)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    # decay the learning rate smoothly to ~0 so late epochs fine-tune instead of bouncing
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = torch.nn.MSELoss()

    mlflow.set_experiment("learned-drone-dynamics")
    with mlflow.start_run():
        mlflow.log_params(cfg)
        mlflow.log_param("data", args.data)

        for epoch in range(cfg["epochs"]):
            model.train()
            perm = torch.randperm(len(Xtr))
            total = 0.0
            for i in range(0, len(Xtr), cfg["batch_size"]):
                idx = perm[i : i + cfg["batch_size"]]
                loss = loss_fn(model.forward_normalized(Xtr[idx], Utr[idx]), target[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)

            lr = sched.get_last_lr()[0]
            sched.step()

            model.eval()
            train_loss = total / len(Xtr)
            val_mse = one_step_mse(model, Xva, Uva, Yva)
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_one_step_mse": val_mse, "lr": lr}, step=epoch
            )
            print(f"epoch {epoch:3d}  lr {lr:.2e}  train_loss {train_loss:.3e}  val_one_step_mse {val_mse:.3e}")

        curve = rollout_error(model)
        # full error-vs-step curve (view as a line chart in MLflow) ...
        for k, e in enumerate(curve, start=1):
            mlflow.log_metric("rollout_pos_err_curve", float(e), step=k)
        # ... plus summary numbers at 1 s, 2.5 s and 5 s
        for h in (20, 50, 100):
            mlflow.log_metric(f"rollout_pos_err_{h}", float(curve[h - 1]))
            print(f"rollout position error after {h:3d} steps ({h * 0.05:.2f} s): {curve[h - 1]:.4f} m")

        # save weights (incl. normalization stats) + config; to load, build DynamicsMLP with the
        # same hidden_size/num_layers, then call load_state_dict
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(model.state_dict(), path)
            mlflow.log_artifact(str(path), artifact_path="model")
        mlflow.log_dict(cfg, "model/config.json")


if __name__ == "__main__":
    main()
