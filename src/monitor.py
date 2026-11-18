"""Live drift monitoring of /predict traffic (used by src.api; needs only numpy).

The API cannot know the true next state when it answers. But a drone calls /predict every
control step, so the *next* request from the same flight carries the observed state the
previous prediction was about. A client that sends a `flight_id` therefore gets every
prediction scored, one step late:

    score = mean over states of ((predicted - observed) / one-step delta std)^2

the same score as the offline monitor in src.drift. Scores are averaged over blocks of
`block` transitions (100 = one 5 s flight). The first `ref_blocks` blocks calibrate the
threshold (mean + k std) unless the model folder's meta.json already has `drift_threshold`.
`patience` blocks in a row above it raise an alarm; `patience` blocks in a row below clear it.

With an ensemble model the API also passes each prediction's uncertainty (how much the
members disagree). That needs no observed outcome, so it is known the moment a request is
answered, for every request, with or without a flight_id. Blocks of `block` predictions
are averaged and calibrated the same way (or from meta.json `uncertainty_threshold`);
`patience` blocks in a row above raise an "unfamiliar conditions" alarm, separate from
the drift alarm. Unlike the drift threshold, this threshold belongs to the model and is
replaced on /reload. The alarm only reports: retraining (src.autoretrain) reacts to the
drift alarm, which says the model is wrong, not just unsure.

Every scored transition can be appended to a JSON-lines log (TRAFFIC_LOG), which is what
src.autoretrain retrains from. A background thread writes it, so requests never wait for
the disk, and rotates it to <log>.1 when it reaches `max_bytes` (one old file is kept).

The monitor is state inside one process: run the API with a single worker (uvicorn's
default). Several workers would each calibrate their own threshold and write overlapping
`n` values to the same log.
"""
import json
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

LATENCY_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0)


class TrafficLog:
    """JSON-lines log written by a background thread; rotates to <path>.1 at max_bytes."""

    def __init__(self, path, max_bytes=100 * 2**20, max_queue=100_000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.q = queue.Queue(maxsize=max_queue)
        self.dropped = 0          # records lost because the writer fell max_queue behind
        self.written_n = 0        # `n` of the last record on disk
        self.rotations = 0
        self.thread = threading.Thread(target=self._run, name="traffic-log", daemon=True)
        self.thread.start()

    def put(self, rec):
        try:
            self.q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def flush(self):
        """Block until everything queued so far is on disk."""
        self.q.join()

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=10)

    def _rotate(self, f):
        f.close()
        try:
            os.replace(self.path, self.path.with_name(self.path.name + ".1"))
            self.rotations += 1
        except OSError:  # e.g. a reader has it open on Windows; try again after the next write
            pass
        return self.path.open("a")

    def _run(self):
        f = self.path.open("a")
        try:
            while True:
                rec = self.q.get()
                try:
                    if rec is None:
                        return
                    f.write(json.dumps(rec) + "\n")
                    if self.q.empty():
                        f.flush()
                        self.written_n = rec["n"]
                        if f.tell() >= self.max_bytes:
                            f = self._rotate(f)
                finally:
                    self.q.task_done()
        finally:
            f.close()


class LiveMonitor:
    def __init__(self, block=100, ref_blocks=20, k_std=4.0, patience=3, max_flights=1000,
                 log_path=None, history=2000, log_max_bytes=100 * 2**20):
        self.block, self.ref_blocks, self.k_std, self.patience = block, ref_blocks, k_std, patience
        self.max_flights = max_flights
        self.log = TrafficLog(log_path, log_max_bytes) if log_path else None
        self.lock = threading.Lock()
        self.pending = OrderedDict()   # flight_id -> last (state, thrusts, wind, prediction)
        self.block_scores = []         # per-transition scores of the block being filled
        self.ref = []                  # block scores used for calibration
        self.history = deque(maxlen=history)  # finished blocks: dicts for /monitor and plots
        self.threshold = None
        self.above = self.below = 0
        self.drift = False
        self.alarms, self.alarm_at = 0, None
        self.n_predictions = self.n_observed = 0
        self.reloads = 0
        self.model_name, self.std = "?", None
        self.latency_counts = [0] * (len(LATENCY_BUCKETS) + 1)
        self.latency_sum = 0.0
        # ensemble uncertainty: same block / calibrate / patience logic, on every prediction
        self.unc_block, self.unc_ref = [], []
        self.unc_history = deque(maxlen=history)
        self.unc_threshold = None
        self.unc_above = self.unc_below = 0
        self.unfamiliar = False
        self.unc_alarms, self.unc_alarm_at = 0, None

    # ---- model changes -------------------------------------------------------------------

    def set_model(self, name, delta_std, threshold=None, reload=False, unc_threshold=None):
        """Called on startup and on /reload. Pending predictions belong to the old model, so
        they are dropped; the threshold is kept (the goal is to get back to the noise floor)."""
        with self.lock:
            self.model_name, self.std = name, np.asarray(delta_std, dtype=float)
            self.pending.clear()
            self.block_scores.clear()
            self.above = self.below = 0
            self.drift = False
            if threshold is not None and self.threshold is None:
                self.threshold = float(threshold)
            self.unc_block.clear()
            self.unc_above = self.unc_below = 0
            self.unfamiliar = False
            # unlike the drift threshold this one belongs to the model: how much members
            # disagree differs from one ensemble to the next (a fine-tuned one gets its own,
            # src.drift.uncertainty_meta). Without one it is calibrated afresh.
            self.unc_ref.clear()
            self.unc_threshold = None if unc_threshold is None else float(unc_threshold)
            if reload:
                self.reloads += 1

    # ---- traffic -------------------------------------------------------------------------

    def record(self, flight_id, state, thrusts, wind, prediction, latency, uncertainty=None):
        with self.lock:
            self.n_predictions += 1
            self.latency_sum += latency
            self.latency_counts[np.searchsorted(LATENCY_BUCKETS, latency)] += 1
            if uncertainty is not None:
                self.unc_block.append(float(uncertainty))
                if len(self.unc_block) >= self.block:
                    self._finish_unc_block(float(np.mean(self.unc_block)))
                    self.unc_block.clear()
            if flight_id is None:
                return
            prev = self.pending.pop(flight_id, None)
            if prev is not None:
                self._observe(flight_id, prev, state)
            self.pending[flight_id] = (state, thrusts, wind, prediction)
            while len(self.pending) > self.max_flights:  # flights that stopped calling
                self.pending.popitem(last=False)

    def _observe(self, flight_id, prev, observed):
        p_state, p_thrusts, p_wind, p_pred = prev
        err = (np.asarray(p_pred) - np.asarray(observed)) / self.std
        score = float(np.mean(err ** 2))
        self.n_observed += 1
        self.block_scores.append(score)
        if self.log:  # only queued here; the writer thread does the disk I/O
            self.log.put({"n": self.n_observed, "t": round(time.time(), 3), "flight_id": flight_id,
                          "model": self.model_name, "state": p_state, "thrusts": p_thrusts,
                          "wind": p_wind, "prediction": p_pred, "next_state": observed,
                          "score": score})
        if len(self.block_scores) >= self.block:
            self._finish_block(float(np.mean(self.block_scores)))
            self.block_scores.clear()

    def _finish_block(self, score):
        if self.threshold is None:
            self.ref.append(score)
            if len(self.ref) >= self.ref_blocks:
                self.threshold = float(np.mean(self.ref) + self.k_std * np.std(self.ref))
        elif score > self.threshold:
            self.above, self.below = self.above + 1, 0
            if self.above >= self.patience and not self.drift:
                self.drift, self.alarms, self.alarm_at = True, self.alarms + 1, self.n_observed
        else:
            self.above, self.below = 0, self.below + 1
            if self.below >= self.patience:
                self.drift = False
        self.history.append({"n": self.n_observed, "score": score, "model": self.model_name,
                             "drift": self.drift})

    def _finish_unc_block(self, value):
        if self.unc_threshold is None:
            self.unc_ref.append(value)
            if len(self.unc_ref) >= self.ref_blocks:
                self.unc_threshold = float(np.mean(self.unc_ref) + self.k_std * np.std(self.unc_ref))
        elif value > self.unc_threshold:
            self.unc_above, self.unc_below = self.unc_above + 1, 0
            if self.unc_above >= self.patience and not self.unfamiliar:
                self.unfamiliar = True
                self.unc_alarms, self.unc_alarm_at = self.unc_alarms + 1, self.n_predictions
        else:
            self.unc_above, self.unc_below = 0, self.unc_below + 1
            if self.unc_below >= self.patience:
                self.unfamiliar = False
        self.unc_history.append({"n": self.n_predictions, "uncertainty": value,
                                 "threshold": self.unc_threshold,  # changes with the model
                                 "model": self.model_name, "unfamiliar": self.unfamiliar})

    def _unc_snapshot(self, last):
        if not self.unc_history and not self.unc_ref and self.unc_threshold is None:
            return None  # not an ensemble
        blocks = list(self.unc_history)
        return {"status": ("calibrating" if self.unc_threshold is None
                           else "unfamiliar" if self.unfamiliar else "ok"),
                "threshold": self.unc_threshold,
                "last": blocks[-1]["uncertainty"] if blocks else None,
                "alarms": self.unc_alarms, "alarm_at_prediction": self.unc_alarm_at,
                "recent_blocks": blocks[-last:] if last else blocks}

    # ---- reporting -----------------------------------------------------------------------

    def status(self):
        if self.threshold is None:
            return "calibrating"
        return "drift" if self.drift else "ok"

    def snapshot(self, last=50):
        with self.lock:
            return {
                "status": self.status(), "threshold": self.threshold,
                "last_score": self.history[-1]["score"] if self.history else None,
                "blocks_above_threshold": self.above, "alarms": self.alarms,
                "alarm_at_observation": self.alarm_at, "n_predictions": self.n_predictions,
                "n_observed": self.n_observed, "model": self.model_name, "reloads": self.reloads,
                "n_logged": self.log.written_n if self.log else None,
                "log_dropped": self.log.dropped if self.log else None,
                "calibration": f"{len(self.ref)}/{self.ref_blocks} blocks" if self.threshold is None
                               else "done",
                "settings": {"block": self.block, "ref_blocks": self.ref_blocks,
                             "k_std": self.k_std, "patience": self.patience},
                "recent_blocks": list(self.history)[-last:] if last else list(self.history),
                "uncertainty": self._unc_snapshot(last),
            }

    def prometheus(self):
        """Metrics in the Prometheus text format, for GET /metrics."""
        with self.lock:
            nan = float("nan")
            last = self.history[-1]["score"] if self.history else nan
            unc = self.unc_history[-1]["uncertainty"] if self.unc_history else nan
            unc_thr = self.unc_threshold if self.unc_threshold is not None else nan
            name = self.model_name.replace("\\", "\\\\").replace('"', '\\"')
            lines = [
                "# HELP drone_predictions_total Predictions served.",
                "# TYPE drone_predictions_total counter",
                f"drone_predictions_total {self.n_predictions}",
                "# HELP drone_observed_transitions_total Predictions scored against the next observed state.",
                "# TYPE drone_observed_transitions_total counter",
                f"drone_observed_transitions_total {self.n_observed}",
                "# HELP drone_drift_score Mean prediction error score of the last finished block.",
                "# TYPE drone_drift_score gauge",
                f"drone_drift_score {last}",
                "# HELP drone_drift_threshold Alarm threshold (NaN while calibrating).",
                "# TYPE drone_drift_threshold gauge",
                f"drone_drift_threshold {self.threshold if self.threshold is not None else nan}",
                "# HELP drone_drift_alarm 1 while drift is detected.",
                "# TYPE drone_drift_alarm gauge",
                f"drone_drift_alarm {int(self.drift)}",
                "# HELP drone_drift_alarms_total Drift alarms raised.",
                "# TYPE drone_drift_alarms_total counter",
                f"drone_drift_alarms_total {self.alarms}",
                "# HELP drone_model_reloads_total Successful /reload calls.",
                "# TYPE drone_model_reloads_total counter",
                f"drone_model_reloads_total {self.reloads}",
                "# HELP drone_traffic_log_dropped_total Records not logged because the writer fell behind.",
                "# TYPE drone_traffic_log_dropped_total counter",
                f"drone_traffic_log_dropped_total {self.log.dropped if self.log else 0}",
                "# HELP drone_prediction_uncertainty Mean ensemble uncertainty of the last block (NaN if none).",
                "# TYPE drone_prediction_uncertainty gauge",
                f"drone_prediction_uncertainty {unc}",
                "# HELP drone_uncertainty_threshold Uncertainty alarm threshold (NaN while calibrating).",
                "# TYPE drone_uncertainty_threshold gauge",
                f"drone_uncertainty_threshold {unc_thr}",
                "# HELP drone_unfamiliar_alarm 1 while the ensemble is unusually uncertain.",
                "# TYPE drone_unfamiliar_alarm gauge",
                f"drone_unfamiliar_alarm {int(self.unfamiliar)}",
                "# HELP drone_unfamiliar_alarms_total Uncertainty alarms raised.",
                "# TYPE drone_unfamiliar_alarms_total counter",
                f"drone_unfamiliar_alarms_total {self.unc_alarms}",
                "# HELP drone_model_info Model being served.",
                "# TYPE drone_model_info gauge",
                f'drone_model_info{{run_name="{name}"}} 1',
                "# HELP drone_predict_latency_seconds Time to answer /predict.",
                "# TYPE drone_predict_latency_seconds histogram",
            ]
            cum = 0
            for le, c in zip(LATENCY_BUCKETS, self.latency_counts):
                cum += c
                lines.append(f'drone_predict_latency_seconds_bucket{{le="{le}"}} {cum}')
            lines += [f'drone_predict_latency_seconds_bucket{{le="+Inf"}} {self.n_predictions}',
                      f"drone_predict_latency_seconds_sum {self.latency_sum}",
                      f"drone_predict_latency_seconds_count {self.n_predictions}"]
        return "\n".join(lines) + "\n"
