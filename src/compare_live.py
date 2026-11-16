"""Compare live-demo runs on one physical scale, from their traffic logs.

    python -m src.compare_live data/traffic.jsonl data/traffic_adaptive.jsonl \
        --labels "plain model + retraining" "adaptive history model" --plot data/live_compare.png

Block scores are in each model's own units (its training delta std), so they cannot be
compared across models. Here every logged prediction is compared with what the drone did
next in m/s: the one-step velocity error sqrt(mean(dvx^2 + dvz^2)) per flight. It is never
zero, because the observations carry sensor noise (0.01 m/s per velocity).
"""
import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.autoretrain import read_log
from src.drift import DriftSchedule

PHASES = [("calibration", 0, 20), ("nominal", 20, 30), ("drifting", 30, 80),
          ("drifted", 80, 115), ("reverted", 115, None)]


def per_flight(path):
    """{flight number: velocity RMS error (m/s)} and the flights where the served model changed."""
    sq, models = defaultdict(list), {}
    changes, last = [], None
    for r in read_log(path):
        if "prediction" not in r:
            raise SystemExit(f"{path} has no predictions logged; rerun the demo with this version")
        f = int(r["flight_id"].rsplit("-", 1)[1])
        err = np.array(r["prediction"])[2:4] - np.array(r["next_state"])[2:4]
        sq[f].append(float(err @ err))
        if last is not None and r["model"] != last:
            changes.append(f)
        last = r["model"]
    return {f: float(np.sqrt(np.mean(v))) for f, v in sorted(sq.items())}, changes


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("logs", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--plot", default="data/live_compare.png")
    args = p.parse_args()
    labels = args.labels or args.logs
    runs = [(lbl, *per_flight(path)) for lbl, path in zip(labels, args.logs)]

    print(f"one-step velocity error (mm/s, RMS over each phase's flights)")
    print(f"  {'run':30s} " + " ".join(f"{name:>12s}" for name, *_ in PHASES) + "  model changes")
    for lbl, err, changes in runs:
        cells = []
        for _, a, b in PHASES:
            v = [e for f, e in err.items() if f >= a and (b is None or f < b)]
            cells.append(f"{np.sqrt(np.mean(np.square(v))) * 1000:12.1f}" if v else f"{'-':>12s}")
        print(f"  {lbl:30s} " + " ".join(cells) + f"  {len(changes)} {changes}")

    schedule = DriftSchedule()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for i, (lbl, err, changes) in enumerate(runs):
        ax1.semilogy(list(err), np.array(list(err.values())) * 1000, ".-", lw=1, color=f"C{i}", label=lbl)
        for f in changes:
            ax1.axvline(f, color=f"C{i}", alpha=0.4, ls=":")
    ax1.plot([], [], color="0.4", ls=":", label="served model changed")
    ax1.set(ylabel="velocity error per step (mm/s)", title="Live traffic: one-step prediction error")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)
    flights = np.arange(max(max(e) for _, e, _ in runs) + 1)
    mw = np.array([schedule.at(f) for f in flights])
    ax2.plot(flights, mw[:, 0], label="mass (kg)")
    ax2.plot(flights, mw[:, 1], label="wind (N)")
    ax2.set(xlabel="flight", ylabel="true value")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
