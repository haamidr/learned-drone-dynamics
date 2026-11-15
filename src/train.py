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


def _split(n, val_frac, seed):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = int(n * val_frac)
    return perm[n_val:], perm[:n_val]


def load_data(path, val_frac, seed, use_trajectories=True):
    """Returns (train, val, traj_train).

    train/val are (states, thrusts, next_states) one-step tensors. Uniform samples are split
    by sample; trajectories are split by whole trajectory so no flight is in both sets.
    train includes the transitions of the training trajectories; val contains only uniform
    samples so its MSE stays comparable across runs. traj_train is (states, thrusts) with
    shapes (N, T+1, 6) and (N, T, 2), or None.
    """
    d = np.load(path)
    t = lambda k: torch.tensor(d[k], dtype=torch.float32)
    X, U, Y = t("states"), t("thrusts"), t("next_states")
    tr, va = _split(len(X), val_frac, seed)
    train, val = (X[tr], U[tr], Y[tr]), (X[va], U[va], Y[va])

    if not use_trajectories or "traj_states" not in d:
        return train, val, None

    S, A = t("traj_states"), t("traj_thrusts")
    traj_tr, _ = _split(len(S), val_frac, seed)
    S_tr, A_tr = S[traj_tr], A[traj_tr]
    flat = lambda z: z.reshape(-1, z.shape[-1])
    train = (
        torch.cat([train[0], flat(S_tr[:, :-1])]),
        torch.cat([train[1], flat(A_tr)]),
        torch.cat([train[2], flat(S_tr[:, 1:])]),
    )
    return train, val, (S_tr, A_tr)


def multistep_loss(model, S, A, horizon, batch_size):
    """Roll the model forward `horizon` steps on random trajectory windows.

    The model sees only its own predictions after the first step, exactly as in evaluation.
    Errors are divided by the per-dimension std of one-step deltas so all states count
    equally, then averaged over the horizon.
    """
    n, T = A.shape[:2]
    i = torch.randint(n, (batch_size, 1))
    t0 = torch.randint(T - horizon + 1, (batch_size, 1))
    steps = t0 + torch.arange(horizon + 1)
    states = S[i, steps]                # (B, H+1, 6)
    thrusts = A[i, steps[:, :horizon]]  # (B, H, 2)

    x, loss = states[:, 0], 0.0
    for k in range(horizon):
        x = model(x, thrusts[:, k])
        loss = loss + torch.mean(((x - states[:, k + 1]) / model.out_norm.std) ** 2)
    return loss / horizon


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

    (Xtr, Utr, Ytr), (Xva, Uva, Yva), traj = load_data(
        args.data, cfg["val_frac"], cfg["seed"], cfg["use_trajectories"]
    )
    use_multistep = cfg["multistep_weight"] > 0
    if use_multistep and traj is None:
        raise ValueError("multistep_weight > 0 needs trajectory data (use_trajectories: true)")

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
        mlflow.log_params({"data": args.data, "model": "mlp", "n_train": len(Xtr)})

        for epoch in range(cfg["epochs"]):
            model.train()
            perm = torch.randperm(len(Xtr))
            tot_one, tot_multi, n_batches = 0.0, 0.0, 0
            for i in range(0, len(Xtr), cfg["batch_size"]):
                idx = perm[i : i + cfg["batch_size"]]
                loss_one = loss_fn(model.forward_normalized(Xtr[idx], Utr[idx]), target[idx])
                loss = loss_one
                if use_multistep:
                    loss_multi = multistep_loss(model, *traj, cfg["multistep_horizon"], cfg["batch_size"])
                    loss = loss + cfg["multistep_weight"] * loss_multi
                    tot_multi += loss_multi.item()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot_one += loss_one.item()
                n_batches += 1

            lr = sched.get_last_lr()[0]
            sched.step()

            model.eval()
            metrics = {
                "train_loss": tot_one / n_batches,
                "val_one_step_mse": one_step_mse(model, Xva, Uva, Yva),
                "lr": lr,
            }
            if use_multistep:
                metrics["train_multistep_loss"] = tot_multi / n_batches
            mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch:3d}  " + "  ".join(f"{k} {v:.3e}" for k, v in metrics.items()))

        log_evaluation(model, Xva, Uva, Yva)
        save_model(model, cfg)


if __name__ == "__main__":
    main()
