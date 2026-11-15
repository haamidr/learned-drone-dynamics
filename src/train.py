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

    train/val are (states, thrusts, next_states, wind) one-step tensors. Uniform samples are
    split by sample; trajectories are split by whole trajectory so no flight is in both sets.
    train includes the transitions of the training trajectories. val contains only uniform
    samples so its MSE stays comparable across runs, unless the file has no uniform samples,
    in which case it uses the held-out trajectories. traj_train is (states, thrusts, wind)
    shaped (N, T+1, 6), (N, T, 2), (N, 2), or None.
    """
    d = np.load(path)
    t = lambda k: torch.tensor(d[k], dtype=torch.float32)
    X, U, Y = t("states"), t("thrusts"), t("next_states")
    W = t("wind") if "wind" in d else torch.zeros(len(X), 2)
    tr, va = _split(len(X), val_frac, seed)
    train, val = (X[tr], U[tr], Y[tr], W[tr]), (X[va], U[va], Y[va], W[va])

    if not use_trajectories or "traj_states" not in d:
        return train, val, None

    S, A = t("traj_states"), t("traj_thrusts")
    Wt = t("traj_wind") if "traj_wind" in d else torch.zeros(len(S), 2)
    traj_tr, traj_va = _split(len(S), val_frac, seed)

    def transitions(idx):
        T = A.shape[1]
        flat = lambda z: z.reshape(-1, z.shape[-1])
        return (flat(S[idx, :-1]), flat(A[idx]), flat(S[idx, 1:]),
                Wt[idx].repeat_interleave(T, dim=0))

    train = tuple(torch.cat(pair) for pair in zip(train, transitions(traj_tr)))
    if len(val[0]) == 0:
        val = transitions(traj_va)
    return train, val, (S[traj_tr], A[traj_tr], Wt[traj_tr])


def multistep_loss(model, S, A, Wt, horizon, batch_size):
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
    wind = Wt[i[:, 0]]                  # (B, 2)

    x, loss = states[:, 0], 0.0
    for k in range(horizon):
        x = model(x, thrusts[:, k], wind)
        loss = loss + torch.mean(((x - states[:, k + 1]) / model.out_norm.std) ** 2)
    return loss / horizon


def build_model(cfg):
    return DynamicsMLP(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                       context_dim=2 if cfg.get("use_wind_input") else 0)


def save_model(model, cfg):
    """Save weights (incl. normalization stats) + config to the active run."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pt"
        torch.save(model.state_dict(), path)
        mlflow.log_artifact(str(path), artifact_path="model")
    mlflow.log_dict(cfg, "model/config.json")


def load_model(run_id):
    """Rebuild a model saved by save_model from its MLflow run. Returns (model, cfg)."""
    path = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model"))
    cfg = json.loads((path / "config.json").read_text())
    model = build_model(cfg)
    model.load_state_dict(torch.load(path / "model.pt"))
    return model.eval(), cfg


def fit(model, train, val, traj, cfg):
    """Train `model` in place with the one-step (+ optional multi-step) loss, logging each epoch.

    Normalizers must already be set: fitted for a fresh model, kept as-is when fine-tuning.
    """
    Xtr, Utr, Ytr, Wtr = train
    use_multistep = cfg["multistep_weight"] > 0
    if use_multistep and traj is None:
        raise ValueError("multistep_weight > 0 needs trajectory data (use_trajectories: true)")
    target = model.out_norm.normalize(Ytr - Xtr)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    # decay the learning rate smoothly to ~0 so late epochs fine-tune instead of bouncing
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = torch.nn.MSELoss()

    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot_one, tot_multi, n_batches = 0.0, 0.0, 0
        for i in range(0, len(Xtr), cfg["batch_size"]):
            idx = perm[i : i + cfg["batch_size"]]
            loss_one = loss_fn(model.forward_normalized(Xtr[idx], Utr[idx], Wtr[idx]), target[idx])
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
            "val_one_step_mse": one_step_mse(model, *val),
            "lr": lr,
        }
        if use_multistep:
            metrics["train_multistep_loss"] = tot_multi / n_batches
        mlflow.log_metrics(metrics, step=epoch)
        print(f"epoch {epoch:3d}  " + "  ".join(f"{k} {v:.3e}" for k, v in metrics.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data", default="data/nominal.npz")
    parser.add_argument("--run-name", default=None, help="label shown in the MLflow UI")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    set_seed(cfg["seed"])

    train, val, traj = load_data(args.data, cfg["val_frac"], cfg["seed"], cfg["use_trajectories"])
    model = build_model(cfg)
    model.fit_normalizers(train[0], train[1], train[2], train[3])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(cfg)
        mlflow.log_params({"data": args.data, "model": "mlp", "n_train": len(train[0])})
        fit(model, train, val, traj, cfg)
        log_evaluation(model, *val)
        save_model(model, cfg)


if __name__ == "__main__":
    main()
