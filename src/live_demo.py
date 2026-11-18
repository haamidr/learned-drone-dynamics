"""One command for the whole live loop: API + automatic retrainer + drifting drone traffic.

    python -m src.live_demo                    # starts from models/current
    python -m src.live_demo --flights 150 --port 8010
    python -m src.live_demo --source models/adaptive --plot data/live_monitor_adaptive.png --log data/traffic_adaptive.jsonl

Copies models/current to models/live (fresh pool, fresh traffic log), starts the API on
`--port` with monitoring and the traffic log switched on, starts src.autoretrain against
it, runs src.traffic, then stops both. Results: the console, data/live_monitor.png, the
API's /monitor while it runs, and the live-retrain-* runs in MLflow.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_for(url, seconds=60):
    t_end = time.time() + seconds
    while time.time() < t_end:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"{url} did not come up within {seconds} s")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", default="models/current", help="model to start from")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--flights", type=int, default=150)
    p.add_argument("--pause", type=float, default=0.5)
    p.add_argument("--no-revert", action="store_true")
    p.add_argument("--plot", default="data/live_monitor.png")
    p.add_argument("--log", default="data/traffic.jsonl", help="traffic log (overwritten)")
    p.add_argument("--drift-mass", type=float, default=None, help="passed to src.traffic")
    p.add_argument("--drift-wind", type=float, default=None, help="passed to src.traffic")
    p.add_argument("--ft-lr", type=float, default=None, help="passed to src.autoretrain")
    p.add_argument("--ft-epochs", type=int, default=None, help="passed to src.autoretrain")
    p.add_argument("--settle", type=int, default=None, help="passed to src.autoretrain")
    p.add_argument("--register", action="store_true", help="passed to src.autoretrain")
    args = p.parse_args()

    live, pool, log = Path("models/live"), Path("models/live-pool"), Path(args.log)
    for d in (live, pool):
        shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(args.source, live)
    log.parent.mkdir(exist_ok=True)
    log.unlink(missing_ok=True)

    url = f"http://127.0.0.1:{args.port}"
    env = {**os.environ, "MODEL_DIR": str(live), "TRAFFIC_LOG": str(log)}
    py = sys.executable
    api = subprocess.Popen([py, "-m", "uvicorn", "src.api:app", "--port", str(args.port),
                            "--log-level", "warning"], env=env)
    procs = [api]
    try:
        wait_for(url + "/health")
        print(f"API up at {url} (monitor: {url}/monitor, metrics: {url}/metrics)", flush=True)
        retrain = [py, "-m", "src.autoretrain", "--url", url, "--log", str(log), "--model-dir", str(live)]
        for flag in ("ft_lr", "ft_epochs", "settle"):
            if getattr(args, flag) is not None:
                retrain += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
        if args.register:
            retrain.append("--register")
        procs.append(subprocess.Popen(retrain))
        time.sleep(3)  # let the retrainer load before traffic starts
        cmd = [py, "-m", "src.traffic", "--url", url, "--flights", str(args.flights),
               "--pause", str(args.pause), "--plot", args.plot] + (["--no-revert"] if args.no_revert else [])
        for flag in ("drift_mass", "drift_wind"):
            if getattr(args, flag) is not None:
                cmd += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
        subprocess.run(cmd, check=True)
    finally:
        for proc in reversed(procs):
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()
