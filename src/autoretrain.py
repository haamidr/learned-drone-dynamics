"""Watch a running API's live drift monitor and retrain automatically when it alarms.

    TRAFFIC_LOG=data/traffic.jsonl MODEL_DIR=models/live uvicorn src.api:app --port 8000
    python -m src.autoretrain --url http://127.0.0.1:8000 --log data/traffic.jsonl --model-dir models/live

This is src.drift's loop, but driven by real /predict traffic instead of a simulation it
runs itself: the API scores predictions and logs every observed transition (src.monitor);
this process polls GET /monitor and follows the log incrementally (LogTail). On a new alarm it

  1. checks its pool of every model served so far against the latest block of traffic, and
     switches to a stored one if it fits (score under the threshold): no retraining;
  2. optionally (`settle` > 0) waits for the drift to settle: until the mean score of the
     last `settle` blocks is within `settle_tol` of the `settle` blocks before (at most
     `settle_max` blocks). An alarm usually fires partway through a change, and a model
     fine-tuned on the ramp is out of date when it is done. If the score settled back under
     the threshold, the drift went away and nothing is retrained. Then the pool is checked
     again. The cost: the stale model serves while it waits, so this pays off only when a
     change ends in long stable conditions (off by default; in the default live demo, a
     50-flight ramp followed by 35 drifted flights, it made things worse);
  3. otherwise collects `collect` blocks of fresh traffic, fine-tunes a copy of the served
     model on them, and promotes it only if it is clearly better on held-out flights
     (src.drift.should_promote: under the threshold, or `min_gain` lower error).

With `register`, every model it serves is in the Model Registry (src.registry) and the
alias @live follows what is served, so the registry records each promotion and switch.

Promotion swaps the model folder in (src.model_store; with the threshold in meta.json, so a
restarted API keeps it) and calls POST /reload (with RELOAD_TOKEN from the environment if
set). Retrains are logged to MLflow like the offline ones. The pool lives in
<model-dir>-pool/v0, v1, ...
"""
import argparse
import copy
import json
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.drift import (finetune, flight_score, load_dir, notify_api, promote, should_promote,
                       uncertainty_meta)
from src.model import predict_flight
from src.train import EXPERIMENT, save_model, set_seed

CHUNK = 50  # trajectory length (transitions) cut from logged flights for training


def get_monitor(url):
    with urllib.request.urlopen(url.rstrip("/") + "/monitor?last=50", timeout=10) as r:
        return json.loads(r.read())


def _complete_lines(data):
    """Records in `data` up to its last newline (a line being written is left for later)."""
    end = data.rfind(b"\n") + 1
    return [json.loads(line) for line in data[:end].splitlines() if line.strip()], end


def read_log(path, after=0, upto=None):
    """Logged transitions with after < n <= upto, from <path>.1 (rotated) and <path>.
    Reads whole files: fine for tools and tests; the retrainer uses LogTail."""
    path = Path(path)
    out = []
    for p in (path.with_name(path.name + ".1"), path):
        if p.exists():
            recs, _ = _complete_lines(p.read_bytes())
            out += [r for r in recs if r["n"] > after and (upto is None or r["n"] <= upto)]
    return out


class LogTail:
    """Follows the traffic log, reading only what was appended since the last poll, and keeps
    the most recent `keep` records in memory. Handles one rotation (<log> -> <log>.1) between
    polls, and an API restart (n starts again at 1: older records are dropped)."""

    def __init__(self, path, keep=20_000):
        self.path = Path(path)
        self.offset, self.last_n = 0, 0
        self.records = deque(maxlen=keep)

    def poll(self):
        if not self.path.exists():
            return
        if self.path.stat().st_size < self.offset:  # rotated: finish the old file first
            self._read(self.path.with_name(self.path.name + ".1"), self.offset)
            self.offset = 0
        self.offset = self._read(self.path, self.offset)

    def _read(self, path, offset):
        try:
            with open(path, "rb") as f:
                f.seek(offset)
                data = f.read()
        except FileNotFoundError:
            return offset
        recs, used = _complete_lines(data)
        for r in recs:
            if r["n"] <= self.last_n:  # the API restarted and counts from 1 again
                self.records.clear()
            self.records.append(r)
            self.last_n = r["n"]
        return offset + used

    def between(self, after, upto):
        return [r for r in self.records if after < r["n"] <= upto]


def contiguous_pieces(records):
    """Logged transitions -> {flight_id: [piece, ...]}, each piece a list of records in order
    whose states join up. A flight is cut where they do not (e.g. across a reload)."""
    by_flight = defaultdict(list)
    for r in records:
        by_flight[r["flight_id"]].append(r)
    out = {}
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
        out[fid] = pieces
    return out


def piece_arrays(piece):
    S = np.array([r["state"] for r in piece] + [piece[-1]["next_state"]])
    return S, np.array([r["thrusts"] for r in piece])


def to_flights(records, chunk=CHUNK):
    """Logged transitions -> {flight_id: [(S, A), ...]} of `chunk`-step pieces of flight."""
    flights = {}
    for fid, pieces in contiguous_pieces(records).items():
        chunks = []
        for piece in pieces:
            for i in range(0, len(piece) - chunk + 1, chunk):
                chunks.append(piece_arrays(piece[i : i + chunk]))
        if chunks:
            flights[fid] = chunks
    return flights


@torch.no_grad()
def score_records(model, records, after=None):
    """The API's score (mean squared error in delta-std units) of `model` on logged
    transitions with n > after; earlier records only serve as history for history models."""
    errors = []
    for pieces in contiguous_pieces(records).values():
        for piece in pieces:
            S, A = piece_arrays(piece)
            pred = predict_flight(model, S, A)
            err = ((pred - torch.as_tensor(S[1:], dtype=torch.float32)) / model.out_norm.std).pow(2).mean(1)
            errors += [e for r, e in zip(piece, err.tolist()) if after is None or r["n"] > after]
    return float(np.mean(errors))


def score_on(model, chunks):
    return float(np.mean([flight_score(model, S, A) for S, A in chunks]))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Retrainer:
    """The decision logic, separate from HTTP: feed it /monitor snapshots with step()."""

    def __init__(self, model_dir, tail, notify=lambda: False, collect=10, val_flights=2,
                 ft_epochs=150, ft_lr=1e-4, min_gain=0.2, settle=0, settle_tol=0.1,
                 settle_max=45, register=False, log=print):
        self.model_dir = Path(model_dir)
        self.pool_dir = self.model_dir.with_name(self.model_dir.name + "-pool")
        self.tail, self.notify, self.log = tail, notify, log
        self.collect, self.val_flights, self.min_gain = collect, val_flights, min_gain
        self.ft_epochs, self.ft_lr = ft_epochs, ft_lr
        self.settle, self.settle_tol, self.settle_max = settle, settle_tol, settle_max
        self.register = register

        model, cfg, meta = load_dir(self.model_dir)
        self.pool = []
        for d in sorted(self.pool_dir.glob("v*"), key=lambda d: int(d.name[1:])):
            m, c, mt = load_dir(d)
            self.pool.append({"version": int(d.name[1:]), "model": m, "cfg": c, "meta": mt, "dir": d})
        self.current = next((e for e in self.pool if e["meta"].get("run_name") == meta.get("run_name")), None)
        if self.current is None:  # first start: the served model becomes the next version
            v = len(self.pool)
            self.current = {"version": v, "model": model, "cfg": cfg,
                            "meta": {**meta, "version": v}, "dir": self.pool_dir / f"v{v}"}
            promote(model, cfg, self.current["dir"], self.current["meta"])
            self.pool.append(self.current)
        self._mark_live(self.current)
        self.handled_alarms = None   # alarms from before this process started are not ours
        self.pending_alarm = None    # observation number of an alarm not yet handled
        self.settling_from = None    # observation number of the alarm being waited out
        self.collecting_from = None  # observation number where data collection started

    def step(self, m):
        """Act on one /monitor snapshot. Returns what was done (for logs and tests):
        None, 'waiting-for-log', 'switched', 'settling', 'recovered', 'collecting', 'promoted',
        'rejected', 'too-little-data'."""
        self.tail.poll()
        if self.handled_alarms is None:
            self.handled_alarms = m["alarms"]
        block, threshold = m["settings"]["block"], m["threshold"]

        if self.collecting_from is None and self.pending_alarm is None and m["alarms"] > self.handled_alarms:
            self.handled_alarms = m["alarms"]
            self.pending_alarm = m["alarm_at_observation"]
            self.log(f"DRIFT ALARM at observation {self.pending_alarm} (score {m['last_score']:.3e} > "
                     f"threshold {threshold:.3e}, serving {m['model']})")
        if self.pending_alarm is not None:
            if self.tail.last_n < self.pending_alarm:
                return "waiting-for-log"  # the API's log writer is a moment behind
            alarm_n, self.pending_alarm = self.pending_alarm, None
            return self._on_alarm(alarm_n, block, threshold)
        if self.settling_from is not None:
            return self._settle(m, block, threshold)
        if self.collecting_from is not None:
            upto = self.collecting_from + self.collect * block
            if self.tail.last_n >= upto:
                return self._retrain(upto, threshold)
        return None

    def _try_pool(self, upto, block, threshold, why):
        # the latest block only: older blocks behind it can straddle the change (blocks need
        # not line up with flights), and the threshold is per block anyway. The block before
        # it is read too, as history for history models.
        latest = self.tail.between(upto - 2 * block, upto)
        fits = [(score_records(e["model"], latest, after=upto - block), e) for e in self.pool
                if e["version"] != self.current["version"]] if latest else []
        best = min(fits, key=lambda t: t[0]) if fits else None
        if best and best[0] <= threshold:
            self.log(f"  stored model v{best[1]['version']} fits the recent traffic "
                     f"(score {best[0]:.3e}); switching, no retrain")
            self._serve(best[1], threshold, why)
            return True
        return False

    def _on_alarm(self, alarm_n, block, threshold):
        if self._try_pool(alarm_n, block, threshold,
                          f"switched back after alarm at observation {alarm_n}"):
            return "switched"
        if self.settle:
            self.settling_from = alarm_n
            self.log("  no stored model fits; waiting for the drift to settle")
            return "settling"
        self.log("  no stored model fits")
        return self._collect(alarm_n)

    def _collect(self, start):
        self.collecting_from = start
        self.log(f"  collecting {self.collect} blocks of traffic")
        return "collecting"

    def _settle(self, m, block, threshold):
        blocks = [b for b in m.get("recent_blocks", []) if b["n"] > self.settling_from]
        k = self.settle
        if len(blocks) < 2 * k:
            return None
        before = np.mean([b["score"] for b in blocks[-2 * k:-k]])
        last = np.mean([b["score"] for b in blocks[-k:]])
        if abs(last / before - 1) <= self.settle_tol:
            how = f"settled after {len(blocks)} blocks (score {before:.3e} -> {last:.3e})"
        elif len(blocks) >= self.settle_max:
            how = f"still changing after {len(blocks)} blocks; going ahead"
        else:
            return None
        upto = blocks[-1]["n"]
        if self.tail.last_n < upto:
            return "waiting-for-log"
        self.settling_from = None
        self.log(f"  drift {how}")
        if last <= threshold:
            self.log("  the score is back under the threshold; no retrain")
            return "recovered"
        if self._try_pool(upto, block, threshold, "switched after the drift settled"):
            return "switched"
        return self._collect(upto)

    def _retrain(self, upto, threshold):
        flights = to_flights(self.tail.between(self.collecting_from, upto))
        self.collecting_from = None
        ids = list(flights)
        val_ids, train_ids = ids[-self.val_flights:], ids[:-self.val_flights]
        train_chunks = [c for i in train_ids for c in flights[i]]
        val_chunks = [c for i in val_ids for c in flights[i]]
        if not train_chunks or not val_chunks:
            self.log("  not enough contiguous traffic to retrain; waiting for the next alarm")
            return "too-little-data"
        cur = self.current
        ft_cfg = {**cur["cfg"], "epochs": self.ft_epochs, "learning_rate": self.ft_lr}
        candidate = copy.deepcopy(cur["model"])
        name = f"live-retrain-{datetime.now():%H%M%S}"
        t0 = time.time()
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({**ft_cfg, "base_model": cur["meta"].get("run_name"),
                               "n_flights": len(train_ids), "trigger_observation": upto,
                               "source": "live traffic", "min_gain": self.min_gain})
            finetune(candidate, train_chunks, val_chunks, ft_cfg)
            cand, curr = score_on(candidate, val_chunks), score_on(cur["model"], val_chunks)
            mlflow.log_metrics({"val_score_candidate": cand, "val_score_current": curr,
                                "threshold": threshold})
            accepted = should_promote(cand, curr, threshold, self.min_gain)
            mlflow.log_param("promoted", accepted)
            if accepted:
                save_model(candidate, ft_cfg)
        note = "" if cand <= threshold else ", still above the threshold"
        self.log(f"  retrained on {len(train_ids)} flights in {time.time() - t0:.0f} s; "
                 f"held-out score {curr:.3e} -> {cand:.3e} "
                 f"({'promoted' if accepted else 'rejected'}{note if accepted else ''})")
        if not accepted:
            return "rejected"
        v = max(e["version"] for e in self.pool) + 1
        unc = uncertainty_meta(candidate, cur["meta"], train_chunks + val_chunks)
        if unc:
            self.log(f"  uncertainty threshold {cur['meta'].get('uncertainty_threshold', float('nan')):.4f}"
                     f" -> {unc['uncertainty_threshold']:.4f}")
        if unc:  # with the weights, so an export from MLflow or the registry keeps it
            mlflow.MlflowClient().log_dict(run.info.run_id, unc, "model/meta.json")
        entry = {"version": v, "model": candidate, "cfg": ft_cfg, "dir": self.pool_dir / f"v{v}",
                 "meta": {"run_id": run.info.run_id, "run_name": name, "version": v,
                          "exported_at": now(), **unc}}
        promote(candidate, ft_cfg, entry["dir"], entry["meta"])
        self.pool.append(entry)
        self._serve(entry, threshold, "retrained after alarm")
        return "promoted"

    def _serve(self, entry, threshold, why):
        self.current = entry
        promote(entry["model"], entry["cfg"], self.model_dir,
                {**entry["meta"], "drift_threshold": threshold, "served_at": now(), "reason": why})
        ok = self.notify()
        self.log(f"  now serving v{entry['version']} ({entry['meta'].get('run_name')})"
                 f"{'; API reloaded' if ok else ''}")
        self._mark_live(entry)

    def _mark_live(self, entry):
        """Point the registry alias @live at the served model, registering it if needed."""
        run_id = entry["meta"].get("run_id")
        if not self.register or not run_id:
            if self.register:
                self.log(f"  v{entry['version']} has no MLflow run; not in the registry")
            return
        from src import registry
        try:
            rv = registry.version_of_run(run_id) or registry.register(
                run_id, tags={"source": "live retrain" if entry["version"] else "served at start"})
            registry.set_alias("live", rv)
            self.log(f"  registry: {registry.NAME}@live -> version {rv}")
        except Exception as e:  # the registry is bookkeeping; never stop serving over it
            self.log(f"  registry update failed: {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--log", default="data/traffic.jsonl", help="the API's TRAFFIC_LOG")
    p.add_argument("--model-dir", default="models/live", help="the API's MODEL_DIR")
    p.add_argument("--collect", type=int, default=10, help="blocks of fresh traffic per retrain")
    p.add_argument("--val-flights", type=int, default=2)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--settle", type=int, default=0,
                   help="after an alarm, wait until the mean score of the last SETTLE blocks is "
                        "within --settle-tol of the SETTLE before (0, the default: collect at once)")
    p.add_argument("--settle-tol", type=float, default=0.1)
    p.add_argument("--settle-max", type=int, default=45,
                   help="collect anyway after this many blocks (at most the 50 /monitor returns)")
    p.add_argument("--register", action="store_true",
                   help="keep the Model Registry alias @live on the served model")
    p.add_argument("--min-gain", type=float, default=0.2,
                   help="a retrained model above the threshold must cut the error by this fraction")
    p.add_argument("--poll", type=float, default=1.0, help="seconds between /monitor polls")
    p.add_argument("--max-minutes", type=float, default=None, help="stop after this long")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    log = lambda msg: print(msg, flush=True)
    r = Retrainer(args.model_dir, LogTail(args.log), lambda: notify_api(args.url),
                  collect=args.collect, val_flights=args.val_flights, ft_epochs=args.ft_epochs,
                  ft_lr=args.ft_lr, min_gain=args.min_gain, settle=args.settle,
                  settle_tol=args.settle_tol, settle_max=args.settle_max,
                  register=args.register, log=log)
    log(f"watching {args.url}; serving v{r.current['version']} "
        f"({r.current['meta'].get('run_name')}), pool of {len(r.pool)}")
    t_end = time.time() + args.max_minutes * 60 if args.max_minutes else None
    while t_end is None or time.time() < t_end:
        try:
            m = get_monitor(args.url)
        except OSError as e:
            log(f"API not reachable ({e}); retrying")
            time.sleep(5)
            continue
        r.step(m)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
