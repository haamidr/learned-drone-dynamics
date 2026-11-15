"""Drift detection and automatic retraining on a simulated stream of flights.

    python -m src.drift                                   # uses models/current
    python -m src.drift --api-url http://127.0.0.1:8000   # also tells a running API to reload

The stream is a sequence of 5 s "production" flights with noisy sensors. The drone starts
nominal, then gradually gets heavier and windier (see DriftSchedule). For every flight the
monitor scores how well the served model predicted each observed step:

    score = mean over steps and states of ((predicted - observed) / one-step delta std)^2

The first `ref_flights` flights calibrate a threshold (mean + k std of their scores; with
sensor noise the score never reaches 0). `patience` flights in a row above the threshold
raise an alarm. The monitor then collects `collect` fresh flights, fine-tunes a copy of the
model on them, and promotes it only if it beats the current model on held-out flights.
Promotion writes the model atomically to the model folder (and optionally calls the API's
/reload). The threshold stays fixed: the goal of retraining is to get back to the noise floor.

Everything is logged to one MLflow run (scores, alarms, retrains as nested runs, a plot),
and the stream itself is saved as the drifted dataset (data/drift_stream.npz).
"""
import argparse
import copy
import json
import shutil
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch

from src.controller import fly
from src.evaluate import rollout, rollout_metrics
from src.model import build_model
from src.simulator import MASS
from src.train import EXPERIMENT, fit, save_model, set_seed

# sensor noise std on observed [px, pz, vx, vz, phi, omega]
SENSOR_NOISE = np.array([0.005, 0.005, 0.01, 0.01, 0.002, 0.01])
FLIGHT_STEPS = 100


@dataclass
class DriftSchedule:
    """Nominal until `start`, linear ramp to the drifted values by `end`, then constant."""
    start: int = 30
    end: int = 80
    mass: float = 0.6
    wind_x: float = 0.3

    def at(self, flight):
        a = float(np.clip((flight - self.start) / (self.end - self.start), 0.0, 1.0))
        return MASS + a * (self.mass - MASS), a * self.wind_x


def simulate_flight(rng, mass, wind_x, sensor_noise=SENSOR_NOISE):
    """One flight under the hover controller. Returns observed (noisy) states and thrusts."""
    x0 = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
    S, A = fly(x0, FLIGHT_STEPS, rng, mass=mass, wind=(wind_x, 0.0))
    return S + rng.normal(0.0, sensor_noise, S.shape), A


@torch.no_grad()
def flight_score(model, S, A):
    S_t, A_t = torch.as_tensor(S, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)
    pred = model(S_t[:-1], A_t)
    return ((pred - S_t[1:]) / model.out_norm.std).pow(2).mean().item()


def as_training_data(flights):
    """List of (S, A) flights -> (one-step tuple, trajectory tuple) in the format fit() expects."""
    S = torch.tensor(np.stack([f[0] for f in flights]), dtype=torch.float32)
    A = torch.tensor(np.stack([f[1] for f in flights]), dtype=torch.float32)
    W = torch.zeros(len(flights), 2)  # the monitor does not know the wind
    flat = lambda z: z.reshape(-1, z.shape[-1])
    one_step = (flat(S[:, :-1]), flat(A), flat(S[:, 1:]), torch.zeros(len(flat(A)), 2))
    return one_step, (S, A, W)


def load_dir(model_dir):
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    model = build_model(cfg)
    if model.history_len or model.context_dim:
        raise ValueError("the drift monitor works with plain single-step models")
    model.load_state_dict(torch.load(model_dir / "model.pt", weights_only=True))
    meta_path = model_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model.eval(), cfg, meta


def promote(model, cfg, out_dir, meta):
    """Atomically replace the served model folder."""
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(model.state_dict(), tmp / "model.pt")
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)


def notify_api(api_url):
    try:
        req = urllib.request.Request(api_url.rstrip("/") + "/reload", method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except OSError as e:
        print(f"  could not reach API at {api_url}: {e}")
        return False


def plot_stream(log, threshold, schedule, alarms, promotions):
    flights = np.array([r["flight"] for r in log])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.semilogy(flights, [r["score"] for r in log], ".-", lw=1, label="flight score")
    ax1.axhline(threshold, color="C3", ls="--", label="threshold")
    for f in alarms:
        ax1.axvline(f, color="C3", alpha=0.4)
    for f in promotions:
        ax1.axvline(f, color="C2", alpha=0.6)
    ax1.plot([], [], color="C3", alpha=0.4, label="alarm")
    ax1.plot([], [], color="C2", alpha=0.6, label="new model promoted")
    ax1.set(ylabel="prediction error score", title="Drift monitor")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.plot(flights, [r["true_mass"] for r in log], label="mass (kg)")
    ax2.plot(flights, [r["true_wind_x"] for r in log], label="wind (N)")
    ax2.axvspan(schedule.start, schedule.end, color="0.9")
    ax2.set(xlabel="flight", ylabel="true value")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-dir", default="models/current", help="served model to monitor")
    p.add_argument("--out-dir", default=None, help="where promoted models go (default: model-dir)")
    p.add_argument("--api-url", default=None, help="call <api-url>/reload after each promotion")
    p.add_argument("--flights", type=int, default=150)
    p.add_argument("--ref-flights", type=int, default=20)
    p.add_argument("--k-std", type=float, default=4.0, help="threshold = ref mean + k * ref std")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--collect", type=int, default=10, help="fresh flights gathered per retrain")
    p.add_argument("--val-flights", type=int, default=2)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stream-out", default="data/drift_stream.npz")
    args = p.parse_args()
    out_dir = args.out_dir or args.model_dir

    schedule = DriftSchedule()
    rng = np.random.default_rng(args.seed)
    set_seed(args.seed)
    model, cfg, meta = load_dir(args.model_dir)
    original = copy.deepcopy(model)
    ft_cfg = {**cfg, "epochs": args.ft_epochs, "learning_rate": args.ft_lr}

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="drift-monitor"):
        mlflow.log_params({**{k: v for k, v in vars(args).items()}, **{f"drift_{k}": v for k, v in asdict(schedule).items()},
                           "initial_model": meta.get("run_name", args.model_dir)})
        ref_scores, log, alarms, promotions = [], [], [], []
        threshold, consecutive, collecting, version = None, 0, None, 0
        stream_S, stream_A, stream_mass, stream_wind = [], [], [], []
        recent = deque(maxlen=args.collect)

        for f in range(args.flights):
            mass, wind_x = schedule.at(f)
            S, A = simulate_flight(rng, mass, wind_x)
            stream_S.append(S); stream_A.append(A); stream_mass.append(mass); stream_wind.append(wind_x)
            score = flight_score(model, S, A)
            log.append({"flight": f, "score": score, "true_mass": mass, "true_wind_x": wind_x})
            mlflow.log_metrics({"score": score, "true_mass": mass, "true_wind_x": wind_x,
                                "model_version": version}, step=f)
            recent.append((S, A))

            if f < args.ref_flights:  # calibration period
                ref_scores.append(score)
                if f == args.ref_flights - 1:
                    threshold = float(np.mean(ref_scores) + args.k_std * np.std(ref_scores))
                    mlflow.log_metric("threshold", threshold)
                    print(f"threshold {threshold:.3e} from {args.ref_flights} reference flights")
                continue

            if collecting is not None:  # gathering data for a retrain
                collecting -= 1
                if collecting > 0:
                    continue
                collecting = None
                flights = list(recent)
                train_fl, val_fl = flights[:-args.val_flights], flights[-args.val_flights:]
                train, traj = as_training_data(train_fl)
                val, _ = as_training_data(val_fl)
                candidate = copy.deepcopy(model)
                with mlflow.start_run(run_name=f"retrain-flight{f}", nested=True):
                    mlflow.log_params({**ft_cfg, "trigger_flight": alarms[-1], "n_flights": len(train_fl)})
                    fit(candidate, train, val, traj, ft_cfg)
                    cand = np.mean([flight_score(candidate, *fl) for fl in val_fl])
                    curr = np.mean([flight_score(model, *fl) for fl in val_fl])
                    mlflow.log_metrics({"val_score_candidate": cand, "val_score_current": curr})
                    accepted = cand < curr
                    mlflow.log_param("promoted", accepted)
                    if accepted:
                        save_model(candidate, ft_cfg)
                        run_id = mlflow.active_run().info.run_id
                print(f"flight {f:3d}: retrained on {len(train_fl)} flights; val score "
                      f"{curr:.3e} -> {cand:.3e} ({'promoted' if accepted else 'rejected'})")
                if accepted:
                    model, version = candidate.eval(), version + 1
                    promotions.append(f)
                    promote(model, ft_cfg, out_dir, {
                        "run_id": run_id, "run_name": f"retrain-flight{f}",
                        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "version": version})
                    if args.api_url and notify_api(args.api_url):
                        print(f"  API at {args.api_url} reloaded")
                consecutive = 0
                continue

            consecutive = consecutive + 1 if score > threshold else 0
            if consecutive >= args.patience:
                alarms.append(f)
                mlflow.log_metric("alarm", 1, step=f)
                print(f"flight {f:3d}: DRIFT ALARM (score {score:.3e} > {threshold:.3e} for "
                      f"{args.patience} flights; true mass {mass:.3f} kg, wind {wind_x:.3f} N)")
                collecting, consecutive = args.collect, 0
                recent.clear()

        # save the stream as the drifted dataset
        Path(args.stream_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.stream_out, traj_states=np.stack(stream_S), traj_thrusts=np.stack(stream_A),
                 mass=np.array(stream_mass), traj_wind=np.stack([np.array(stream_wind), np.zeros(len(stream_wind))], 1),
                 sensor_noise=SENSOR_NOISE)

        # summary: original vs final model on fully drifted and nominal physics
        print("\nrollout position error at 1 s / 2.5 s (noise-free test flights):")
        for label, sim in [("drifted", dict(mass=schedule.mass, wind=(schedule.wind_x, 0.0))),
                           ("nominal", dict(mass=MASS, wind=(0.0, 0.0)))]:
            for name, m in [("original", original), ("final", model)]:
                pos, _ = rollout_metrics(*rollout(m, **sim))
                mlflow.log_metrics({f"{label}_{name}_pos_err_20": float(pos[20]),
                                    f"{label}_{name}_pos_err_50": float(pos[50])})
                print(f"  {label:8s} physics, {name:8s} model: {pos[20] * 100:7.2f} cm / {pos[50] * 100:7.2f} cm")

        fig = plot_stream(log, threshold, schedule, alarms, promotions)
        mlflow.log_figure(fig, "drift_monitor.png")
        fig.savefig(Path(args.stream_out).with_suffix(".png"), dpi=110)
        plt.close(fig)
        mlflow.log_metrics({"n_alarms": len(alarms), "n_promotions": len(promotions)})
        print(f"\n{len(alarms)} alarms, {len(promotions)} promotions; final model version {version}")


if __name__ == "__main__":
    main()
