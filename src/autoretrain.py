"""Watch a running API's live drift monitor and retrain automatically when it alarms.

    TRAFFIC_LOG=data/traffic.jsonl MODEL_DIR=models/live uvicorn src.api:app --port 8000
    python -m src.autoretrain --url http://127.0.0.1:8000 --log data/traffic.jsonl --model-dir models/live

This is src.drift's loop, but driven by real /predict traffic instead of a simulation it
runs itself: the API scores predictions and logs every observed transition (src.monitor);
this process polls GET /monitor. On a new alarm it

  1. checks its pool of every model served so far against the latest block of traffic, and
     switches to a stored one if it fits (score under the threshold): no retraining;
  2. otherwise waits for `collect` blocks of fresh traffic, fine-tunes a copy of the served
     model on them, and promotes it only if it beats the served model on held-out flights.

Promotion writes the model folder atomically (with the threshold in meta.json, so a restarted
API keeps it) and calls POST /reload. Retrains are logged to MLflow like the offline ones.
The pool lives in <model-dir>-pool/v0, v1, ...
"""
import argparse
import copy
import json
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.drift import as_training_data, flight_score, load_dir, notify_api, promote
from src.train import EXPERIMENT, fit, save_model, set_seed

CHUNK = 50  # trajectory length (transitions) cut from logged flights for training


def get_monitor(url):
    with urllib.request.urlopen(url.rstrip("/") + "/monitor?last=1", timeout=10) as r:
        return json.loads(r.read())


def read_log(path, after=0, upto=None):
    """Logged transitions with after < n <= upto."""
    out = []
    if not Path(path).exists():
        return out
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # the API is writing this line right now
                break
            if rec["n"] > after and (upto is None or rec["n"] <= upto):
                out.append(rec)
    return out


def to_flights(records, chunk=CHUNK):
    """Logged transitions -> list of (S, A) arrays of `chunk` steps, grouped per flight_id.
    A flight is cut where consecutive transitions do not join up (e.g. across a reload)."""
    by_flight = defaultdict(list)
    for r in records:
        by_flight[r["flight_id"]].append(r)
    flights = {}
    for fid, recs in by_flight.items():
        recs.sort(key=lambda r: r["n"])
        pieces, cur = [], [recs[0]]
        for a, b in zip(recs, recs[1:]):
            if a["next_state"] == b["state"]:
                cur.append(b)
            else:
                pieces.append(cur)
                cur = [b]
        pieces.append(cur)
        chunks = []
        for piece in pieces:
            for i in range(0, len(piece) - chunk + 1, chunk):
                seg = piece[i : i + chunk]
                S = np.array([r["state"] for r in seg] + [seg[-1]["next_state"]])
                A = np.array([r["thrusts"] for r in seg])
                chunks.append((S, A))
        if chunks:
            flights[fid] = chunks
    return flights


@torch.no_grad()
def score_records(model, records):
    """The API's score (mean squared error in delta-std units) of `model` on logged transitions."""
    S = torch.tensor([r["state"] for r in records], dtype=torch.float32)
    A = torch.tensor([r["thrusts"] for r in records], dtype=torch.float32)
    Y = torch.tensor([r["next_state"] for r in records], dtype=torch.float32)
    return ((model(S, A) - Y) / model.out_norm.std).pow(2).mean().item()


def score_on(model, chunks):
    return float(np.mean([flight_score(model, S, A) for S, A in chunks]))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--log", default="data/traffic.jsonl", help="the API's TRAFFIC_LOG")
    p.add_argument("--model-dir", default="models/live", help="the API's MODEL_DIR")
    p.add_argument("--collect", type=int, default=10, help="blocks of fresh traffic per retrain")
    p.add_argument("--val-flights", type=int, default=2)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--poll", type=float, default=1.0, help="seconds between /monitor polls")
    p.add_argument("--max-minutes", type=float, default=None, help="stop after this long")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    model_dir = Path(args.model_dir)
    pool_dir = model_dir.with_name(model_dir.name + "-pool")
    model, cfg, meta = load_dir(model_dir)
    pool = []
    for d in sorted(pool_dir.glob("v*"), key=lambda d: int(d.name[1:])):
        m, c, mt = load_dir(d)
        pool.append({"version": int(d.name[1:]), "model": m, "cfg": c, "meta": mt, "dir": d})
    current = next((e for e in pool if e["meta"].get("run_name") == meta.get("run_name")), None)
    if current is None:  # first start: the served model becomes v0
        current = {"version": len(pool), "model": model, "cfg": cfg,
                   "meta": {**meta, "version": len(pool)}, "dir": pool_dir / f"v{len(pool)}"}
        promote(model, cfg, current["dir"], current["meta"])
        pool.append(current)
    print(f"watching {args.url}; serving v{current['version']} ({meta.get('run_name')}), "
          f"pool of {len(pool)}", flush=True)

    mlflow.set_experiment(EXPERIMENT)
    handled_alarms, collecting_from = None, None
    t_end = time.time() + args.max_minutes * 60 if args.max_minutes else None

    def serve(entry, threshold, why):
        nonlocal current
        current = entry
        promote(entry["model"], entry["cfg"], model_dir,
                {**entry["meta"], "drift_threshold": threshold, "served_at": now(), "reason": why})
        ok = notify_api(args.url)
        print(f"  now serving v{entry['version']} ({entry['meta'].get('run_name')})"
              f"{'; API reloaded' if ok else ''}", flush=True)

    while t_end is None or time.time() < t_end:
        try:
            m = get_monitor(args.url)
        except OSError as e:
            print(f"API not reachable ({e}); retrying", flush=True)
            time.sleep(5)
            continue
        if handled_alarms is None:
            handled_alarms = m["alarms"]  # alarms from before this process started are not ours
        block, threshold = m["settings"]["block"], m["threshold"]

        if collecting_from is None and m["alarms"] > handled_alarms:
            handled_alarms = m["alarms"]
            alarm_n = m["alarm_at_observation"]
            print(f"DRIFT ALARM at observation {alarm_n} (score {m['last_score']:.3e} > "
                  f"threshold {threshold:.3e}, serving {m['model']})", flush=True)
            # the latest block only: older blocks behind the alarm can straddle the change
            # (blocks need not line up with flights), and the threshold is per block anyway
            latest = read_log(args.log, alarm_n - block, alarm_n)
            fits = [(score_records(e["model"], latest), e) for e in pool
                    if e["version"] != current["version"]] if latest else []
            best = min(fits, key=lambda t: t[0]) if fits else None
            if best and best[0] <= threshold:
                print(f"  stored model v{best[1]['version']} fits the recent traffic "
                      f"(score {best[0]:.3e}); switching, no retrain", flush=True)
                serve(best[1], threshold, f"switched back after alarm at observation {alarm_n}")
            else:
                collecting_from = alarm_n
                print(f"  no stored model fits; collecting {args.collect} blocks of traffic", flush=True)

        elif collecting_from is not None and m["n_observed"] >= collecting_from + args.collect * block:
            upto = collecting_from + args.collect * block
            flights = to_flights(read_log(args.log, collecting_from, upto))
            ids = list(flights)
            val_ids, train_ids = ids[-args.val_flights:], ids[:-args.val_flights]
            train_chunks = [c for i in train_ids for c in flights[i]]
            val_chunks = [c for i in val_ids for c in flights[i]]
            collecting_from = None
            if not train_chunks or not val_chunks:
                print("  not enough contiguous traffic to retrain; waiting for the next alarm")
                continue
            train, traj = as_training_data(train_chunks)
            val, _ = as_training_data(val_chunks)
            ft_cfg = {**current["cfg"], "epochs": args.ft_epochs, "learning_rate": args.ft_lr}
            candidate = copy.deepcopy(current["model"])
            name = f"live-retrain-{datetime.now():%H%M%S}"
            t0 = time.time()
            with mlflow.start_run(run_name=name) as run:
                mlflow.log_params({**ft_cfg, "base_model": current["meta"].get("run_name"),
                                   "n_flights": len(train_ids), "trigger_observation": upto,
                                   "source": "live traffic"})
                fit(candidate, train, val, traj, ft_cfg)
                candidate.eval()
                cand, curr = score_on(candidate, val_chunks), score_on(current["model"], val_chunks)
                mlflow.log_metrics({"val_score_candidate": cand, "val_score_current": curr,
                                    "threshold": threshold})
                accepted = cand < curr
                mlflow.log_param("promoted", accepted)
                if accepted:
                    save_model(candidate, ft_cfg)
            print(f"  retrained on {len(train_ids)} flights in {time.time() - t0:.0f} s; "
                  f"held-out score {curr:.3e} -> {cand:.3e} "
                  f"({'promoted' if accepted else 'rejected'})", flush=True)
            if accepted:
                v = max(e["version"] for e in pool) + 1
                entry = {"version": v, "model": candidate, "cfg": ft_cfg, "dir": pool_dir / f"v{v}",
                         "meta": {"run_id": run.info.run_id, "run_name": name, "version": v,
                                  "exported_at": now()}}
                promote(candidate, ft_cfg, entry["dir"], entry["meta"])
                pool.append(entry)
                serve(entry, threshold, "retrained after alarm")
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
