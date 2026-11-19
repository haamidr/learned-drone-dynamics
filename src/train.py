"""Train the dynamics MLP, evaluate one-step and rollout error, log everything to MLflow."""
import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.evaluate import log_evaluation, one_step_mse
from src.model import build_model, load_weights

EXPERIMENT = "learned-drone-dynamics"


def data_fingerprint(path):
    """Short SHA-256 of a data file, logged with every run so results trace to exact data."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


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


def load_trajectories(path, val_frac, seed):
    """Train/val trajectories split by flight, each (states, thrusts, wind) as in load_data."""
    d = np.load(path)
    t = lambda k: torch.tensor(d[k], dtype=torch.float32)
    S, A = t("traj_states"), t("traj_thrusts")
    Wt = t("traj_wind") if "traj_wind" in d else torch.zeros(len(S), 2)
    tr, va = _split(len(S), val_frac, seed)
    return (S[tr], A[tr], Wt[tr]), (S[va], A[va], Wt[va])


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
    load_weights(model, path / "model.pt")
    return model.eval(), cfg


def fit(model, train, val, traj, cfg, log=None):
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
        (log or mlflow.log_metrics)(metrics, step=epoch)
        print(f"epoch {epoch:3d}  " + "  ".join(f"{k} {v:.3e}" for k, v in metrics.items()))


def history_losses(model, S, A, horizon, batch_size, generator=None):
    """Losses for a HistoryDynamics model on random trajectory windows.

    Each window is K observed steps (history -> context) followed by `horizon` steps to
    predict. Returns (one_step, multi_step):
      one_step:   teacher-forced, each future step predicted from the true state
      multi_step: open-loop, the model feeds on its own predictions (as in multistep_loss)
    Both are in units of the one-step delta std.
    """
    K = model.history_len
    n, T = A.shape[:2]
    i = torch.randint(n, (batch_size, 1), generator=generator)
    t0 = torch.randint(T - K - horizon + 1, (batch_size, 1), generator=generator)
    steps = t0 + torch.arange(K + horizon + 1)
    states, thrusts = S[i, steps], A[i, steps[:, :-1]]  # (B, K+H+1, 6), (B, K+H, 2)
    context = model.make_context(states[:, : K + 1], thrusts[:, :K])

    std = model.out_norm.std
    x_true, u = states[:, K:], thrusts[:, K:]
    ctx = context[:, None].expand(-1, horizon, -1)
    pred = model(x_true[:, :-1], u, ctx)  # teacher-forced, all steps at once
    one_step = torch.mean(((pred - x_true[:, 1:]) / std) ** 2)

    x, multi = x_true[:, 0], 0.0
    for k in range(horizon):
        x = model(x, u[:, k], context)
        multi = multi + torch.mean(((x - x_true[:, k + 1]) / std) ** 2)
    return one_step, multi / horizon


def fit_history(model, traj, traj_val, cfg, log=None):
    """Train a HistoryDynamics model on trajectory windows only (it needs a history per sample).

    Loss = one-step (teacher-forced) + multistep_weight * open-loop multi-step. An epoch is as
    many batches as there are trajectory transitions / batch_size.
    """
    S, A = traj[:2]
    H, B = cfg["multistep_horizon"], cfg["batch_size"]
    batches = S.shape[0] * A.shape[1] // B
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    for epoch in range(cfg["epochs"]):
        model.train()
        tot_one = tot_multi = 0.0
        for _ in range(batches):
            one, multi = history_losses(model, S, A, H, B)
            loss = one + cfg["multistep_weight"] * multi
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_one += one.item()
            tot_multi += multi.item()
        lr = sched.get_last_lr()[0]
        sched.step()

        model.eval()
        with torch.no_grad():  # fixed validation windows so epochs are comparable
            v_one, v_multi = history_losses(model, *traj_val[:2], H, 2048,
                                            torch.Generator().manual_seed(0))
        metrics = {"train_loss": tot_one / batches, "train_multistep_loss": tot_multi / batches,
                   "val_window_one_step": v_one.item(), "val_window_multistep": v_multi.item(),
                   "lr": lr}
        (log or mlflow.log_metrics)(metrics, step=epoch)
        print(f"epoch {epoch:3d}  " + "  ".join(f"{k} {v:.3e}" for k, v in metrics.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--data", default="data/nominal.npz")
    parser.add_argument("--run-name", default=None, help="label shown in the MLflow UI")
    parser.add_argument("--seed", type=int, default=None, help="override the config's seed")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])

    model = build_model(cfg)
    mlflow.set_experiment(EXPERIMENT)

    if cfg.get("history_len", 0) > 0:
        traj, traj_val = load_trajectories(args.data, cfg["val_frac"], cfg["seed"])
        model.fit_normalizers(*traj[:2])
        with mlflow.start_run(run_name=args.run_name):
            mlflow.log_params(cfg)
            mlflow.log_params({"data": args.data, "data_sha256": data_fingerprint(args.data),
                               "model": "mlp-history",
                               "n_train": traj[1].shape[0] * traj[1].shape[1]})
            fit_history(model, traj, traj_val, cfg)
            model.fit_default_context(*traj[:2])
            if "physics" not in cfg:  # rollouts on this repo's simulator; not for another drone
                log_evaluation(model)
            save_model(model, cfg)
        return

    train, val, traj = load_data(args.data, cfg["val_frac"], cfg["seed"], cfg["use_trajectories"])
    model.fit_normalizers(train[0], train[1], train[2], train[3])
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(cfg)
        mlflow.log_params({"data": args.data, "data_sha256": data_fingerprint(args.data),
                           "model": "mlp", "n_train": len(train[0])})
        fit(model, train, val, traj, cfg)
        if "physics" not in cfg:
            log_evaluation(model, val)
        save_model(model, cfg)


if __name__ == "__main__":
    main()
