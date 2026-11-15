"""Train the dynamics MLP, evaluate one-step and rollout error, log everything to MLflow."""
import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.evaluate import log_evaluation, one_step_mse
from src.model import DynamicsMLP

EXPERIMENT = "learned-drone-dynamics"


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


def save_model(model, cfg):
    """Save weights (incl. normalization stats) + config to the active run.

    To load: build DynamicsMLP with the same hidden_size/num_layers, then load_state_dict.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pt"
        torch.save(model.state_dict(), path)
        mlflow.log_artifact(str(path), artifact_path="model")
    mlflow.log_dict(cfg, "model/config.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data", default="data/nominal.npz")
    parser.add_argument("--run-name", default=None, help="label shown in the MLflow UI")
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

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(cfg)
        mlflow.log_params({"data": args.data, "model": "mlp"})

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

        log_evaluation(model, Xva, Uva, Yva)
        save_model(model, cfg)


if __name__ == "__main__":
    main()
