"""Simulated drones that use the /predict API, with physics that drift over time.

    python -m src.traffic --url http://127.0.0.1:8000 --flights 150

Each flight is 5 s of hover-controller flight with noisy sensors (as in src.drift), sent to
the API one control step at a time with a `flight_id`, so the API can score every prediction
against the next observed state. The physics follow src.drift.DriftSchedule: nominal, then
heavier and windier, then back to nominal. After each flight it prints the API's /monitor
status; at the end it saves a plot of the API's block scores.

Use 127.0.0.1 rather than localhost on Windows: "localhost" tries IPv6 first and adds ~2 s
to every request when the server listens on IPv4 only.
"""
import argparse
import http.client
import json
import time
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.drift import DriftSchedule, simulate_flight


class Client:
    """Keep-alive HTTP client (one TCP connection for the whole run)."""

    def __init__(self, url):
        u = urlparse(url)
        self.conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=30)

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        self.conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
        r = self.conn.getresponse()
        payload = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"{method} {path} -> HTTP {r.status}: {payload}")
        return payload


def fly_through_api(client, flight_id, S, A):
    """One request per observed state; the last state's request only serves as the
    observation for the previous prediction (a real drone keeps calling anyway)."""
    for t in range(len(S)):
        client.call("POST", "/predict", {"state": S[t].tolist(), "thrusts": A[min(t, len(A) - 1)].tolist(),
                                         "flight_id": flight_id})


def plot_monitor(blocks, threshold, schedule, out, unc=None):
    """Block scores (and, for an ensemble, its uncertainty blocks on a second axis)."""
    n = np.array([b["n"] for b in blocks]) / 100  # one block = one flight here
    fig, ax = plt.subplots(figsize=(10, 4.5 if unc else 4))
    ax.semilogy(n, [b["score"] for b in blocks], ".-", lw=1, label="block score (live traffic)")
    if threshold:
        ax.axhline(threshold, color="C3", ls="--", label="threshold")
    changes = [i for i in range(1, len(blocks)) if blocks[i]["model"] != blocks[i - 1]["model"]]
    for i in changes:
        ax.axvline(n[i], color="C2", alpha=0.6)
        ax.annotate(blocks[i]["model"], (n[i], ax.get_ylim()[1]), rotation=90, fontsize=7,
                    va="top", ha="right")
    ax.axvspan(schedule.start, schedule.end, color="0.92", label="physics drifting")
    if schedule.revert is not None:
        ax.axvline(schedule.revert, color="0.5", ls="--", label="back to nominal")
    ax.plot([], [], color="C2", alpha=0.6, label="served model changed")
    if unc and unc["recent_blocks"]:
        ax2 = ax.twinx()
        ub = unc["recent_blocks"]
        nu = np.array([b["n"] for b in ub]) / 101  # 101 requests per flight
        ax2.semilogy(nu, [b["uncertainty"] for b in ub], ".-", color="C1", lw=1, ms=3)
        thr = [b.get("threshold", unc["threshold"]) for b in ub]  # per block: it changes with the model
        if any(t is not None for t in thr):
            ax2.step(nu, [np.nan if t is None else t for t in thr], ":", color="C1", where="post")
        ax2.set_ylabel("ensemble uncertainty", color="C1")
        ax.plot([], [], ".-", color="C1", label="ensemble uncertainty (no outcome needed)")
        ax.plot([], [], ":", color="C1", label="uncertainty threshold")
    ax.set(xlabel="flight (100 observed steps)", ylabel="prediction error score",
           title="Live monitor (from the API's /monitor)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--flights", type=int, default=150)
    p.add_argument("--pause", type=float, default=0.5,
                   help="seconds between flights (gives the retrainer time to keep up)")
    p.add_argument("--no-revert", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--drift-mass", type=float, default=DriftSchedule.mass,
                   help="mass (kg) the drone drifts to")
    p.add_argument("--drift-wind", type=float, default=DriftSchedule.wind_x,
                   help="sideways wind (N) it drifts to")
    p.add_argument("--plot", default="data/live_monitor.png")
    args = p.parse_args()

    schedule = DriftSchedule(mass=args.drift_mass, wind_x=args.drift_wind,
                             **({"revert": None} if args.no_revert else {}))
    rng = np.random.default_rng(args.seed)
    client = Client(args.url)
    t_start, last_status = time.time(), None
    for f in range(args.flights):
        mass, wind_x = schedule.at(f)
        S, A = simulate_flight(rng, mass, wind_x)
        fly_through_api(client, f"drone-{f}", S, A)
        m = client.call("GET", "/monitor?last=1")
        score = f"{m['last_score']:.3e}" if m["last_score"] is not None else "-"
        line = (f"flight {f:3d}  mass {mass:.3f} kg  wind {wind_x:.3f} N  score {score}  "
                f"status {m['status']:11s} model {m['model']}")
        if m.get("uncertainty"):
            u = m["uncertainty"]
            line += f"  uncertainty {u['last'] or 0:.4f} ({u['status']})"
            status = (m["status"], u["status"])
        else:
            status = m["status"]
        if status != last_status or f % 10 == 0:
            print(line, flush=True)
        last_status = status
        time.sleep(args.pause)

    m = client.call("GET", "/monitor?last=0")
    dt = time.time() - t_start
    print(f"\n{args.flights} flights ({m['n_predictions']} predictions) in {dt:.0f} s; "
          f"{m['alarms']} alarms, {m['reloads']} model reloads, final model {m['model']}, "
          f"status {m['status']}"
          + (f"; {m['uncertainty']['alarms']} uncertainty alarms (first at prediction "
             f"{m['uncertainty']['alarm_at_prediction']})" if m.get("uncertainty") else ""))
    plot_monitor(m["recent_blocks"], m["threshold"], schedule, args.plot, m.get("uncertainty"))
    print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
