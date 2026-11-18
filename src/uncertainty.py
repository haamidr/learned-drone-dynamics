"""Does the ensemble know when it is wrong? Uncertainty vs. actual error, inside and outside
the training range.

    python -m src.uncertainty models/ensemble          # -> results/uncertainty.md, .png

For each condition (mass, sideways wind wx, vertical wind wz), 30 noisy flights as in live
traffic (src.drift.simulate_flight) are predicted step by step as the API would
(predict_flight). Per condition it reports:

- uncertainty: mean member disagreement per step (delta-std units, after the first K steps)
- one-step error: sqrt of the monitor's score, same units, so the two can be compared
- rollout error: position error after 1 s of open-loop prediction on clean test flights
  (the experiments' TEST_SEED), the error that matters for planning
- flagged: share of flights whose mean uncertainty is above the alarm threshold (the
  model folder's meta.json `uncertainty_threshold`, see calibrate)
- also 1.25 N and 0.75 kg, just outside the range, to see how sharp the edge is

Training covered mass 0.4-0.7 kg, |wx| <= 1 N and wz = 0 (data/mass_wind_noisy.npz).

Why calibrate over the training range and not on nominal traffic: flights in one condition
vary very little, so a threshold set on nominal flights alone (mean + 4 std) flags 1 N and
0.7 kg, which the model knows well, on every flight.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.drift import load_dir, simulate_flight
from src.evaluate import rollout, rollout_metrics
from src.model import predict_flight

# (label, mass, wx, wz, inside the training range)
CONDITIONS = [
    ("nominal", 0.5, 0.0, 0.0, True),
    ("0.5 N", 0.5, 0.5, 0.0, True),
    ("1 N", 0.5, 1.0, 0.0, True),
    ("0.7 kg", 0.7, 0.0, 0.0, True),
    ("0.6 kg, 0.3 N", 0.6, 0.3, 0.0, True),
    ("1.25 N", 0.5, 1.25, 0.0, False),
    ("1.5 N", 0.5, 1.5, 0.0, False),
    ("2 N", 0.5, 2.0, 0.0, False),
    ("3 N", 0.5, 3.0, 0.0, False),
    ("0.75 kg", 0.75, 0.0, 0.0, False),
    ("0.85 kg", 0.85, 0.0, 0.0, False),
    ("1 kg", 1.0, 0.0, 0.0, False),
    ("updraft 0.5 N", 0.5, 0.0, 0.5, False),
    ("updraft 1 N", 0.5, 0.0, 1.0, False),
]
N_FLIGHTS = 30
TEST_SEED = 2027
TRAIN_MASS, TRAIN_WIND = (0.4, 0.7), 1.0  # the range of data/mass_wind_noisy.npz


def noisy_flight(rng, mass, wx, wz):
    if not wz:
        return simulate_flight(rng, mass, wx)
    from src.controller import fly  # simulate_flight has no vertical wind
    from src.simulator import SENSOR_NOISE
    x0 = np.array([0.0, 5.0, *rng.uniform(-0.5, 0.5, 2), *rng.uniform(-0.1, 0.1, 2)])
    S, A = fly(x0, 100, rng, mass=mass, wind=(wx, wz))
    return S + rng.normal(0.0, SENSOR_NOISE, S.shape), A


@torch.no_grad()
def flight_stats(model, S, A):
    """(mean uncertainty, RMS one-step error) of one flight, in delta-std units, over all
    steps (the first K with the default context, as in the API's blocks)."""
    pred, u = predict_flight(model, S, A, with_uncertainty=True)
    e = ((pred - torch.as_tensor(S[1:], dtype=torch.float32)) / model.out_norm.std).pow(2)
    return u.mean().item(), e.mean().sqrt().item()


def per_flight(model, mass, wx, wz, seed):
    rng = np.random.default_rng(seed)
    stats = [flight_stats(model, *noisy_flight(rng, mass, wx, wz)) for _ in range(N_FLIGHTS)]
    return tuple(np.array(z) for z in zip(*stats))


def calibrate(model, n=300, quantile=1.0, mass_range=TRAIN_MASS, wind_max=TRAIN_WIND, seed=99):
    """Alarm threshold: the `quantile` of per-flight uncertainty over `n` noisy flights with
    mass and sideways wind drawn across the training range. The default, the maximum, means
    "more uncertain than any flight inside the training range". Uncertainty rises smoothly
    towards the edges of the range (heaviest and windiest corner first), so a lower quantile
    flags flights at the edge (0.99 flagged 57% of flights at exactly 0.7 kg)."""
    rng = np.random.default_rng(seed)
    unc = [flight_stats(model, *simulate_flight(rng, rng.uniform(*mass_range),
                                                rng.uniform(-wind_max, wind_max)))[0]
           for _ in range(n)]
    return float(np.quantile(unc, quantile))


def threshold_on_flights(model, flights):
    """The same rule on given (S, A) flights, for retrains on live traffic where the
    conditions are unknown: the highest per-flight mean uncertainty."""
    return float(max(flight_stats(model, S, A)[0] for S, A in flights))


def analyse(model, threshold, seed=0):
    rows = []
    for i, (label, mass, wx, wz, inside) in enumerate(CONDITIONS):
        unc, err = per_flight(model, mass, wx, wz, seed + i)
        pos, _ = rollout_metrics(*rollout(model, wind=(wx, wz), mass=mass, warmup=10,
                                          seed=TEST_SEED))
        rows.append(dict(label=label, inside=inside, unc=unc, err=err, rollout=float(pos[20])))
        print(f"{label:15s} uncertainty {unc.mean():.3f}  one-step error {err.mean():.3f}  "
              f"rollout@1s {pos[20] * 100:.2f} cm", flush=True)
    for r in rows:
        r["flagged"] = float(np.mean(r["unc"] > threshold))
    return rows


def report(rows, threshold, name, out_md, out_png):
    all_u = np.concatenate([r["unc"] for r in rows])
    all_e = np.concatenate([r["err"] for r in rows])
    corr = np.corrcoef(np.log(all_u), np.log(all_e))[0, 1]
    lines = [
        f"# Ensemble uncertainty vs. error ({name})",
        "",
        "Generated by `python -m src.uncertainty`. Uncertainty and one-step error in one-step",
        "delta-std units, mean over 30 noisy flights per condition; rollout error after 1 s on",
        "clean test flights. *Flagged*: flights whose mean uncertainty is above the alarm",
        f"threshold {threshold:.4f} (highest of 300 flights across the training range).",
        "Training covered 0.4-0.7 kg, |wx| <= 1 N, no vertical wind.",
        "",
        "| condition | in training range | uncertainty | one-step error | rollout error @ 1 s (cm) | flagged |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {'yes' if r['inside'] else '**no**'} | {r['unc'].mean():.3f} | "
                     f"{r['err'].mean():.3f} | {r['rollout'] * 100:.2f} | {r['flagged']:.0%} |")
    lines += ["", f"Correlation of log uncertainty with log one-step error over all "
                  f"{len(all_u)} flights: {corr:.2f}.", ""]
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for r in rows:
        c = "C0" if r["inside"] else "C3"
        ax1.scatter(r["unc"], r["err"], s=8, color=c, alpha=0.4)
        ax2.scatter(r["unc"].mean(), r["rollout"] * 100, color=c)
        ax2.annotate(r["label"], (r["unc"].mean(), r["rollout"] * 100), fontsize=7,
                     xytext=(4, 2), textcoords="offset points")
    for ax in (ax1, ax2):
        ax.axvline(threshold, color="0.4", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    ax1.scatter([], [], color="C0", label="inside training range")
    ax1.scatter([], [], color="C3", label="outside")
    ax1.plot([], [], color="0.4", ls="--", label="alarm threshold")
    ax1.legend(fontsize=8)
    ax1.set(xlabel="ensemble uncertainty (per flight)", ylabel="one-step error (per flight)",
            title=f"Per flight (corr. of logs {corr:.2f})")
    ax2.set(xlabel="mean uncertainty", ylabel="rollout position error @ 1 s (cm)",
            title="Per condition")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print("\n" + "\n".join(lines))
    print(f"saved {out_md}, {out_png}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir", nargs="?", default="models/ensemble")
    p.add_argument("--out", default="results/uncertainty.md")
    p.add_argument("--plot", default="results/uncertainty.png")
    args = p.parse_args()
    model, _, meta = load_dir(Path(args.model_dir))
    if not hasattr(model, "predict_with_uncertainty"):
        raise SystemExit(f"{args.model_dir} is not an ensemble (see src.ensemble)")
    threshold = meta.get("uncertainty_threshold")
    if threshold is None:
        print("no uncertainty_threshold in meta.json; calibrating")
        threshold = calibrate(model)
    rows = analyse(model, threshold)
    report(rows, threshold, meta.get("run_name", args.model_dir), args.out, args.plot)


if __name__ == "__main__":
    main()
