"""Drift detection and automatic retraining on a simulated stream of flights.

    python -m src.drift                                   # uses models/current
    python -m src.drift --api-url http://127.0.0.1:8000   # also tells a running API to reload

The stream is a sequence of 5 s "production" flights with noisy sensors. The drone starts
nominal, then gradually gets heavier and windier (see DriftSchedule). For every flight the
monitor scores how well the served model predicted each observed step:

    score = mean over steps and states of ((predicted - observed) / one-step delta std)^2

The first `ref_flights` flights calibrate a threshold (mean + k std of their scores; with
sensor noise the score never reaches 0). `patience` flights in a row above the threshold
raise an alarm. The monitor first checks its pool of every model it has served: if one of
them fits the flights that raised the alarm (score under the threshold), it switches back
to that model at once (conditions returned to something seen before). Otherwise it collects
`collect` fresh flights, fine-tunes a copy of the model on them, and promotes it only if it
is clearly better than the current model on held-out flights (under the threshold, or
`min_gain` lower error); the new model joins the pool.

Why a pool and not "replay" (mixing old data into retraining): the model is not told the
conditions, so trained on both regimes it averages them and is wrong for both. Measured:
replay gave 66 cm error at 1 s on drifted physics and 19 cm on normal physics, versus
0.7 cm and 0.11 cm for the specialised models.
Promotion swaps the model folder in so that a complete model is always readable (src.model_store) (and optionally calls the API's
/reload). The threshold stays fixed: the goal of retraining is to get back to the noise floor.

Everything is logged to one MLflow run (scores, alarms, retrains as nested runs, a plot),
and the stream itself is saved as the drifted dataset (data/drift_stream.npz).
"""
import argparse
import copy
import json
import os
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.entities import Metric
import numpy as np
import torch

from src.controller import fly
from src.evaluate import rollout, rollout_metrics
from src.model import build_model, load_weights, predict_flight
from src.model_store import open_model_dir, staging_dir, swap_in
from src.simulator import MASS, SENSOR_NOISE
from src.train import EXPERIMENT, fit, fit_history, save_model, set_seed

FLIGHT_STEPS = 100


@dataclass
class DriftSchedule:
    """Nominal until `start`, linear ramp to the drifted values by `end`, constant until
    `revert` (payload dropped, wind stops), then nominal again. revert=None never reverts."""
    start: int = 30
    end: int = 80
    mass: float = 0.6
    wind_x: float = 0.3
    revert: int | None = 115

    def at(self, flight):
        if self.revert is not None and flight >= self.revert:
            return MASS, 0.0
        a = float(np.clip((flight - self.start) / (self.end - self.start), 0.0, 1.0))
        return MASS + a * (self.mass - MASS), a * self.wind_x


def simulate_flight(rng, mass, wind_x, sensor_noise=SENSOR_NOISE):
    """One flight under the hover controller. Returns observed (noisy) states and thrusts."""
    x0 = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
    S, A = fly(x0, FLIGHT_STEPS, rng, mass=mass, wind=(wind_x, 0.0))
    return S + rng.normal(0.0, sensor_noise, S.shape), A


@torch.no_grad()
def flight_score(model, S, A):
    """Mean squared one-step error in delta-std units, predicting as the live API does."""
    pred = predict_flight(model, S, A)
    return ((pred - torch.as_tensor(S[1:], dtype=torch.float32)) / model.out_norm.std).pow(2).mean().item()


def as_training_data(flights):
    """List of (S, A) flights -> (one-step tuple, trajectory tuple) in the format fit() expects."""
    S = torch.tensor(np.stack([f[0] for f in flights]), dtype=torch.float32)
    A = torch.tensor(np.stack([f[1] for f in flights]), dtype=torch.float32)
    W = torch.zeros(len(flights), 2)  # the monitor does not know the wind
    flat = lambda z: z.reshape(-1, z.shape[-1])
    one_step = (flat(S[:, :-1]), flat(A), flat(S[:, 1:]), torch.zeros(len(flat(A)), 2))
    return one_step, (S, A, W)


def finetune(model, train_flights, val_flights, cfg, log=None):
    """Fine-tune `model` in place on lists of (S, A) flights (history models on windows).

    Ensemble members are fine-tuned separately, each on its own loss: trained jointly on the
    mean they would stop disagreeing, and the ensemble's uncertainty would be lost. They run
    in parallel threads (PyTorch releases the GIL in its kernels): 2.5x faster than one after
    another for 5 members on a laptop CPU. Each member's metrics go to the caller's MLflow run
    as member<i>_<metric> (MLflow's active run is per thread, so a thread logging on its own
    would open a run of its own)."""
    if hasattr(model, "members"):
        overrides = {k: v for k, v in cfg.items() if k not in ("model_type", "members")}
        run = mlflow.active_run()
        client = mlflow.MlflowClient() if run else None

        def member_log(i):
            def log_metrics(metrics, step):
                if run:
                    t = int(time.time() * 1000)
                    client.log_batch(run.info.run_id, metrics=[
                        Metric(f"member{i}_{k}", float(v), t, step) for k, v in metrics.items()])
            return log_metrics

        def one(i):
            finetune(model.members[i], train_flights, val_flights,
                     {**cfg["members"][i], **overrides}, log=member_log(i))

        with ThreadPoolExecutor(len(model.members)) as ex:
            list(ex.map(one, range(len(model.members))))  # list(): re-raise a member's error
        return model.eval()
    train, traj = as_training_data(train_flights)
    val, traj_val = as_training_data(val_flights)
    if model.history_len:
        fit_history(model, traj, traj_val, cfg, log=log)
    else:
        fit(model, train, val, traj, cfg, log=log)
    return model.eval()


def uncertainty_meta(model, old_meta, flights):
    """meta.json entry for the uncertainty alarm of a fine-tuned ensemble ({} for other models).

    The threshold of the model it was fine-tuned from, or the highest uncertainty on the
    flights it was just fine-tuned on if that is higher: the new conditions are now familiar
    and must not raise the alarm. Without this the monitor would fall back to calibrating
    on its first blocks of live traffic, a different and much tighter method."""
    if not hasattr(model, "predict_with_uncertainty"):
        return {}
    from src.uncertainty import threshold_on_flights  # src.uncertainty imports this module
    new = threshold_on_flights(model, flights)
    old = old_meta.get("uncertainty_threshold")
    return {"uncertainty_threshold": new if old is None else max(new, float(old))}


def load_dir(model_dir):
    return open_model_dir(model_dir, _load_dir)


def _load_dir(model_dir):
    cfg = json.loads((model_dir / "config.json").read_text())
    model = build_model(cfg)
    if model.context_dim and not model.history_len:
        raise ValueError("the drift monitor cannot serve wind-input models (the wind is unknown)")
    load_weights(model, model_dir / "model.pt")
    meta_path = model_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model.eval(), cfg, meta


def promote(model, cfg, out_dir, meta):
    """Replace the served model folder; readers always find a complete model (src.model_store).
    The folder also gets the ONNX export the API serves from (src.onnx_export)."""
    from src.onnx_export import write_onnx
    tmp = staging_dir(out_dir)
    torch.save(model.state_dict(), tmp / "model.pt")
    write_onnx(model, tmp)
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    swap_in(tmp, out_dir)


def should_promote(cand, curr, threshold, min_gain=0.2):
    """Promote a retrained model only if it is clearly better than the served one: back
    under the threshold, or at least `min_gain` (relative) lower error. Small differences on
    a few held-out flights are noise and would make every retrain a promotion."""
    return cand < curr and (cand <= threshold or cand <= (1.0 - min_gain) * curr)


def notify_api(api_url):
    """POST /reload; sends RELOAD_TOKEN from the environment if it is set."""
    token = os.environ.get("RELOAD_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        req = urllib.request.Request(api_url.rstrip("/") + "/reload", method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except OSError as e:
        print(f"  could not reach API at {api_url}: {e}")
        return False


def plot_stream(log, threshold, schedule, alarms, promotions, switches=()):
    flights = np.array([r["flight"] for r in log])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.semilogy(flights, [r["score"] for r in log], ".-", lw=1, label="flight score")
    ax1.axhline(threshold, color="C3", ls="--", label="threshold")
    for f in alarms:
        ax1.axvline(f, color="C3", alpha=0.4)
    for f in promotions:
        ax1.axvline(f, color="C2", alpha=0.6)
    for f in switches:
        ax1.axvline(f, color="C1", alpha=0.8, ls=":")
    ax1.plot([], [], color="C3", alpha=0.4, label="alarm")
    ax1.plot([], [], color="C2", alpha=0.6, label="new model promoted")
    ax1.plot([], [], color="C1", alpha=0.8, ls=":", label="switched to stored model")
    ax1.set(ylabel="prediction error score", title="Drift monitor")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.plot(flights, [r["true_mass"] for r in log], label="mass (kg)")
    ax2.plot(flights, [r["true_wind_x"] for r in log], label="wind (N)")
    ax2.axvspan(schedule.start, schedule.end, color="0.9")
    if schedule.revert is not None:
        ax2.axvline(schedule.revert, color="0.5", ls="--")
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
    p.add_argument("--min-gain", type=float, default=0.2,
                   help="a retrained model above the threshold must cut the error by this fraction")
    p.add_argument("--no-revert", action="store_true", help="drift never reverts")
    p.add_argument("--no-pool", action="store_true",
                   help="always retrain on alarm, never switch back to a stored model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stream-out", default="data/drift_stream.npz")
    args = p.parse_args()
    out_dir = args.out_dir or args.model_dir

    schedule = DriftSchedule(revert=None) if args.no_revert else DriftSchedule()
    rng = np.random.default_rng(args.seed)
    set_seed(args.seed)
    model, cfg, meta = load_dir(args.model_dir)
    ft_cfg = {**cfg, "epochs": args.ft_epochs, "learning_rate": args.ft_lr}

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="drift-monitor"):
        mlflow.log_params({**{k: v for k, v in vars(args).items()}, **{f"drift_{k}": v for k, v in asdict(schedule).items()},
                           "initial_model": meta.get("run_name", args.model_dir)})
        ref_scores, log, alarms, promotions, switches = [], [], [], [], []
        pool = [{"version": 0, "model": model, "cfg": cfg,
                 "meta": {**meta, "version": 0}}]  # every model served so far
        last_flights = deque(maxlen=args.patience)  # the flights behind an alarm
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
            last_flights.append((S, A))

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
                candidate = copy.deepcopy(model)
                with mlflow.start_run(run_name=f"retrain-flight{f}", nested=True):
                    mlflow.log_params({**ft_cfg, "trigger_flight": alarms[-1], "n_flights": len(train_fl)})
                    finetune(candidate, train_fl, val_fl, ft_cfg)
                    cand = np.mean([flight_score(candidate, *fl) for fl in val_fl])
                    curr = np.mean([flight_score(model, *fl) for fl in val_fl])
                    mlflow.log_metrics({"val_score_candidate": cand, "val_score_current": curr})
                    accepted = should_promote(cand, curr, threshold, args.min_gain)
                    mlflow.log_param("promoted", accepted)
                    if accepted:
                        save_model(candidate, ft_cfg)
                        run_id = mlflow.active_run().info.run_id
                print(f"flight {f:3d}: retrained on {len(train_fl)} flights; val score "
                      f"{curr:.3e} -> {cand:.3e} ({'promoted' if accepted else 'rejected'})")
                if accepted:
                    unc = uncertainty_meta(candidate, pool[version]["meta"], flights)
                    model, version = candidate.eval(), len(pool)
                    promotions.append(f)
                    new_meta = {"run_id": run_id, "run_name": f"retrain-flight{f}",
                                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "version": version, **unc}
                    pool.append({"version": version, "model": model, "cfg": ft_cfg, "meta": new_meta})
                    promote(model, ft_cfg, out_dir, new_meta)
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
                consecutive = 0
                # 1) does a model we already have fit these flights? then switch, no retrain
                if not args.no_pool:
                    fits = [(np.mean([flight_score(e["model"], *fl) for fl in last_flights]), e)
                            for e in pool if e["version"] != version]
                    if fits:
                        best_score, best = min(fits, key=lambda t: t[0])
                        if best_score <= threshold:
                            model, version = best["model"], best["version"]
                            switches.append(f)
                            mlflow.log_metric("switch", best["version"], step=f)
                            promote(model, best["cfg"], out_dir, {
                                **best["meta"], "reinstated_at_flight": f,
                                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                            print(f"  switched back to stored model v{version} "
                                  f"({best['meta'].get('run_name', '?')}), score {best_score:.3e}; no retrain needed")
                            if args.api_url and notify_api(args.api_url):
                                print(f"  API at {args.api_url} reloaded")
                            continue
                # 2) otherwise gather fresh data and retrain
                collecting = args.collect
                recent.clear()

        # save the stream as the drifted dataset
        Path(args.stream_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.stream_out, traj_states=np.stack(stream_S), traj_thrusts=np.stack(stream_A),
                 mass=np.array(stream_mass), traj_wind=np.stack([np.array(stream_wind), np.zeros(len(stream_wind))], 1),
                 sensor_noise=SENSOR_NOISE)

        # summary: every model in the pool on fully drifted and on nominal physics
        print("\nrollout position error at 1 s / 2.5 s (noise-free test flights):")
        print(f"  {'model':28s} {'drifted physics':>20s} {'nominal physics':>20s}")
        for e in pool:
            cells = []
            for label, sim in [("drifted", dict(mass=schedule.mass, wind=(schedule.wind_x, 0.0))),
                               ("nominal", dict(mass=MASS, wind=(0.0, 0.0)))]:
                pos, _ = rollout_metrics(*rollout(e["model"], **sim))
                mlflow.log_metrics({f"v{e['version']}_{label}_pos_err_20": float(pos[20]),
                                    f"v{e['version']}_{label}_pos_err_50": float(pos[50])})
                cells.append(f"{pos[20] * 100:7.2f} / {pos[50] * 100:7.2f} cm")
            name = f"v{e['version']} {e['meta'].get('run_name', '')}"
            print(f"  {name:28s} {cells[0]:>20s} {cells[1]:>20s}")

        fig = plot_stream(log, threshold, schedule, alarms, promotions, switches)
        mlflow.log_figure(fig, "drift_monitor.png")
        fig.savefig(Path(args.stream_out).with_suffix(".png"), dpi=110)
        plt.close(fig)
        mlflow.log_metrics({"n_alarms": len(alarms), "n_promotions": len(promotions),
                            "n_switches": len(switches)})
        print(f"\n{len(alarms)} alarms, {len(promotions)} retrains promoted, {len(switches)} "
              f"switches to stored models; final model version {version}")


if __name__ == "__main__":
    main()
