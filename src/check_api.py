"""Check a running /predict API against the simulator (the ground truth).

    python -m src.check_api                                  # API at http://localhost:8000
    python -m src.check_api --url http://localhost:8000 --n 200 --wind 0.5

Sends `--n` realistic states (taken from hover-controller flights, so they look like real
flight data) to the API and compares each prediction with the simulator's true next state.
Also measures the response time. Exits with code 1 if any check fails, so it can be used
in scripts or CI.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

from src.controller import fly
from src.simulator import STATE_NAMES, step

# what "works" means here: the nominal model's typical one-step error is ~0.1 mm / 1e-3
# in speed units, so a prediction off by more than this is a real failure, not noise
MAX_ABS_ERROR = np.array([0.002, 0.002, 0.01, 0.01, 0.005, 0.05])


def post(url, payload, timeout=10):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def sample_states(n, rng, wind_x):
    """n (state, thrusts) pairs from short controller flights."""
    pairs = []
    while len(pairs) < n:
        x0 = np.array([0.0, 5.0, *rng.uniform(-1.0, 1.0, 2), *rng.uniform(-0.2, 0.2, 2)])
        S, A = fly(x0, 20, rng, noise=0.15, wind=(wind_x, 0.0))
        pairs += list(zip(S[:-1], A))
    return pairs[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--wind", type=float, default=0.0,
                   help="true sideways wind (N) in the simulator; the nominal model should fail")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    base = args.url.rstrip("/")
    failures = []

    # 1. is it up, and which model is it serving?
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            health = json.loads(r.read())
    except OSError as e:
        sys.exit(f"API not reachable at {base}: {e}\nIs it running? (docker ps / docker start drone-api)")
    print(f"API up, serving model: {health['model'].get('run_name', '?')}")

    # 2. accuracy against the simulator
    rng = np.random.default_rng(args.seed)
    errors, times = [], []
    for state, thrusts in sample_states(args.n, rng, args.wind):
        t0 = time.perf_counter()
        _, body = post(base + "/predict", {"state": state.tolist(), "thrusts": thrusts.tolist()})
        times.append(time.perf_counter() - t0)
        truth = step(state, thrusts, wind=(args.wind, 0.0))
        errors.append(np.abs(np.array(body["next_state"]) - truth))
    errors = np.array(errors)

    print(f"\n{args.n} predictions vs simulator (wind {args.wind} N):")
    print(f"  {'state':6s} {'mean error':>12s} {'max error':>12s} {'allowed':>10s}")
    for i, name in enumerate(STATE_NAMES):
        mark = "ok" if errors[:, i].max() <= MAX_ABS_ERROR[i] else "TOO LARGE"
        print(f"  {name:6s} {errors[:, i].mean():12.2e} {errors[:, i].max():12.2e} "
              f"{MAX_ABS_ERROR[i]:10.0e}  {mark}")
        if mark != "ok":
            failures.append(f"{name} error up to {errors[:, i].max():.2e}")

    # 3. bad input must be rejected, not answered
    for label, payload in [("short state", {"state": [0, 5], "thrusts": [2.4, 2.4]}),
                           ("missing thrusts", {"state": [0] * 6})]:
        try:
            post(base + "/predict", payload)
            failures.append(f"{label} was accepted")
            print(f"  bad input ({label}): accepted  <- should be rejected")
        except urllib.error.HTTPError as e:
            print(f"  bad input ({label}): HTTP {e.code} {'ok' if e.code == 422 else ''}")
            if e.code != 422:
                failures.append(f"{label} gave HTTP {e.code}")

    t = np.array(times) * 1000
    print(f"\nresponse time: median {np.median(t):.1f} ms, 95th percentile {np.percentile(t, 95):.1f} ms")
    print("\nRESULT: " + ("PASS" if not failures else "FAIL\n  " + "\n  ".join(failures)))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
