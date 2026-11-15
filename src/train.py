"""Train the dynamics MLP, evaluate one-step and rollout error, log everything to MLflow."""
import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.generate_data import HOVER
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


@torch.no_grad()
def rollout_error(model, n_rollouts=50, horizon=20, seed=123):
    """Feed the model its own predictions for `horizon` steps and compare to the simulator.

    Returns the mean position error (m) at the final step and averaged over the horizon.
    """
    rng = np.random.default_rng(seed)
    final_errs, mean_errs = [], []
    for _ in range(n_rollouts):
        x_true = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
        x_pred = torch.tensor(x_true, dtype=torch.float32)
        errs = []
        for _ in range(horizon):
            u = HOVER + rng.normal(0.0, 0.05, size=2)  # small random perturbations around hover
            x_true = step(x_true, u)
            x_pred = model(x_pred[None], torch.tensor(u, dtype=torch.float32)[None])[0]
            errs.append(np.linalg.norm(x_pred[:2].numpy() - x_true[:2]))
        final_errs.append(errs[-1])
        mean_errs.append(np.mean(errs))
    return float(np.mean(final_errs)), float(np.mean(mean_errs))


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

            model.eval()
            train_loss = total / len(Xtr)
            val_mse = one_step_mse(model, Xva, Uva, Yva)
            mlflow.log_metrics({"train_loss": train_loss, "val_one_step_mse": val_mse}, step=epoch)
            print(f"epoch {epoch:3d}  train_loss {train_loss:.3e}  val_one_step_mse {val_mse:.3e}")

        final_err, mean_err = rollout_error(model)
        mlflow.log_metrics({"rollout_final_pos_err": final_err, "rollout_mean_pos_err": mean_err})
        print(f"rollout position error: final {final_err:.4f} m, mean {mean_err:.4f} m")

        # save weights (incl. normalization stats) + config; to load, build DynamicsMLP with the
        # same hidden_size/num_layers, then call load_state_dict
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(model.state_dict(), path)
            mlflow.log_artifact(str(path), artifact_path="model")
        mlflow.log_dict(cfg, "model/config.json")


if __name__ == "__main__":
    main()
