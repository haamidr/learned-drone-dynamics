"""FastAPI service: predict the drone's next state from its current state and thrusts.

    uvicorn src.api:app --port 8000          # then open http://127.0.0.1:8000/docs

The model is loaded from MODEL_DIR (default models/current), a folder written by
src.export_model. This module needs only torch, fastapi and pydantic (no MLflow), so the
Docker image stays small.

Live monitoring (src.monitor): if a client sends a `flight_id`, each prediction is scored
against the state that flight reports next. GET /monitor shows the drift status, GET /metrics
exposes it to Prometheus. Settings come from environment variables:

    TRAFFIC_LOG=data/traffic.jsonl   append every scored transition here (for src.autoretrain)
    MONITOR_BLOCK=100                transitions per score block (one 5 s flight)
    MONITOR_REF_BLOCKS=20            blocks used to calibrate the threshold
    MONITOR_K_STD=4                  threshold = calibration mean + k std
    MONITOR_PATIENCE=3               blocks in a row above the threshold that raise an alarm
    TRAFFIC_LOG_MAX_MB=100           rotate the traffic log to <log>.1 at this size
    RELOAD_TOKEN=<secret>            if set, POST /reload needs "Authorization: Bearer <secret>"

Run a single worker (uvicorn's default): the monitor and the flight histories live in this
process, so several workers would each keep their own threshold, counters and histories.

Security: this is a demo service. Set RELOAD_TOKEN on anything reachable by others. Any
client that sends a flight_id also feeds the traffic log that automatic retraining learns
from; the retrainer only promotes a model that is clearly better on held-out flights, but
that check uses the same traffic, so do not expose /predict to untrusted clients if
src.autoretrain is running.

History models (HistoryDynamics) infer hidden conditions such as mass and wind from the last
K steps of the same flight. The API remembers the recent steps of each `flight_id`; until a
flight has K steps (or without a flight_id) the model's default context is used. The
response's `history_steps` says which (K or 0). Same rule as src.model.predict_flight.
"""
import json
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.model import build_model, load_weights
from src.model_store import open_model_dir
from src.monitor import LiveMonitor
from src.simulator import DT, STATE_NAMES

Finite = Annotated[float, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    state: list[Finite] = Field(min_length=6, max_length=6,
                                description="[px, pz, vx, vz, phi, omega] in m, m/s, rad, rad/s",
                                examples=[[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    thrusts: list[Finite] = Field(min_length=2, max_length=2,
                                  description="[thrust_left, thrust_right] in N",
                                  examples=[[2.4525, 2.4525]])
    wind: Optional[list[Finite]] = Field(
        None, min_length=2, max_length=2,
        description="[wx, wz] wind force in N; required only by wind-input models")
    flight_id: Optional[str] = Field(
        None, min_length=1, max_length=64,
        description="optional; send it on every step of a flight to have predictions monitored")


class PredictResponse(BaseModel):
    next_state: list[float]
    state_names: list[str]
    dt: float
    model_run: str
    history_steps: int = Field(0, description="past steps of this flight the model used")
    uncertainty: Optional[float] = Field(
        None, description="ensemble models only: how much the members disagree, in one-step "
                          "delta std units (RMS over states); high = conditions unlike training")


class LoadedModel:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        meta_path = model_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        model = build_model(cfg)
        load_weights(model, model_dir / "model.pt")
        self.model = model.eval()
        self.history_len = model.history_len
        self.ensemble = hasattr(model, "predict_with_uncertainty")
        self.needs_wind = model.context_dim > 0 and not model.history_len
        # wind components that never varied in training (e.g. wz with --wind-max 1.0 0.0):
        # their normalizer std is clamped to ~0, so any other value is amplified ~1e6 times
        self.fixed_wind = {}
        if self.needs_wind:
            mean, std = model.in_norm.mean[-2:].tolist(), model.in_norm.std[-2:].tolist()
            self.fixed_wind = {i: mean[i] for i in range(2) if std[i] <= 1e-5}
        self.name = self.meta.get("run_name", model_dir.name)
        # scale for monitoring errors: the one-step change the model was trained on
        norm = getattr(model, "out_norm", None)
        self.delta_std = norm.std.tolist() if norm is not None else [1.0] * len(STATE_NAMES)


class FlightHistories:
    """The last steps (state, thrusts) of each recent flight, kept across model reloads."""

    def __init__(self, keep=64, max_flights=1000):
        self.keep, self.max_flights = keep, max_flights
        self.flights = OrderedDict()
        self.lock = threading.Lock()

    def window(self, flight_id, k):
        """The last k steps of a flight as (states (k, 6), thrusts (k, 2)), or None."""
        if flight_id is None or k == 0:
            return None
        with self.lock:
            steps = self.flights.get(flight_id)
            if steps is None or len(steps) < k:
                return None
            last = list(steps)[-k:]
        return [s for s, _ in last], [u for _, u in last]

    def add(self, flight_id, state, thrusts):
        if flight_id is None:
            return
        with self.lock:
            steps = self.flights.pop(flight_id, None) or deque(maxlen=self.keep)
            steps.append((state, thrusts))
            self.flights[flight_id] = steps  # most recent at the end
            while len(self.flights) > self.max_flights:
                self.flights.popitem(last=False)


def load_model(path):
    """LoadedModel from `path`, read safely even while a promotion swaps the folder."""
    return open_model_dir(path, LoadedModel)


def model_dir():
    return os.environ.get("MODEL_DIR", "models/current")


def make_monitor():
    env = os.environ.get
    return LiveMonitor(block=int(env("MONITOR_BLOCK", 100)),
                       ref_blocks=int(env("MONITOR_REF_BLOCKS", 20)),
                       k_std=float(env("MONITOR_K_STD", 4.0)),
                       patience=int(env("MONITOR_PATIENCE", 3)),
                       log_path=env("TRAFFIC_LOG") or None,
                       log_max_bytes=int(float(env("TRAFFIC_LOG_MAX_MB", 100)) * 2**20))


def attach(monitor, loaded, reload=False):
    monitor.set_model(loaded.name, loaded.delta_std, loaded.meta.get("drift_threshold"), reload,
                      loaded.meta.get("uncertainty_threshold"))


@asynccontextmanager
async def lifespan(app):
    app.state.loaded = load_model(model_dir())
    app.state.monitor = make_monitor()
    app.state.histories = FlightHistories()
    attach(app.state.monitor, app.state.loaded)
    yield
    if app.state.monitor.log:
        app.state.monitor.log.close()  # write out what is still queued


app = FastAPI(title="Learned drone dynamics", lifespan=lifespan)


@app.get("/health")
def health():
    loaded = app.state.loaded
    return {"status": "ok", "model": loaded.meta, "needs_wind": loaded.needs_wind,
            "history_len": loaded.history_len, "ensemble": loaded.ensemble}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    loaded = app.state.loaded
    if loaded.needs_wind and req.wind is None:
        raise HTTPException(422, "this model takes wind as an input; include 'wind': [wx, wz]")
    for i, value in loaded.fixed_wind.items():
        if req.wind is not None and abs(req.wind[i] - value) > 1e-6:
            raise HTTPException(422, f"this model was trained only with wind[{i}] = {value:g} "
                                     f"({'wx' if i == 0 else 'wz'} never varied in its data)")
    x = torch.tensor([req.state], dtype=torch.float32)
    u = torch.tensor([req.thrusts], dtype=torch.float32)
    w = torch.tensor([req.wind], dtype=torch.float32) if req.wind is not None else None
    used = 0
    with torch.no_grad():
        if loaded.history_len:
            model, past = loaded.model, app.state.histories.window(req.flight_id, loaded.history_len)
            if past is None:
                ctx = model.default_context[None]
            else:
                hs = torch.tensor([past[0] + [req.state]], dtype=torch.float32)
                ha = torch.tensor([past[1]], dtype=torch.float32)
                ctx, used = model.make_context(hs, ha), loaded.history_len
        else:
            ctx = w
        if loaded.ensemble:
            mean, unc = loaded.model.predict_with_uncertainty(x, u, ctx)
            nxt, uncertainty = mean[0].tolist(), float(unc[0])
        else:
            nxt, uncertainty = loaded.model(x, u, ctx)[0].tolist(), None
    app.state.histories.add(req.flight_id, req.state, req.thrusts)
    app.state.monitor.record(req.flight_id, req.state, req.thrusts, req.wind, nxt,
                             time.perf_counter() - t0, uncertainty)
    return PredictResponse(next_state=nxt, state_names=STATE_NAMES, dt=DT, model_run=loaded.name,
                           history_steps=used, uncertainty=uncertainty)


@app.post("/reload")
def reload(authorization: Optional[str] = Header(None)):
    """Re-read MODEL_DIR, e.g. after automatic retraining exported a new model."""
    token = os.environ.get("RELOAD_TOKEN")
    if token and not secrets.compare_digest(authorization or "", f"Bearer {token}"):
        raise HTTPException(401, "reload needs 'Authorization: Bearer <RELOAD_TOKEN>'")
    try:
        loaded = load_model(model_dir())
    except Exception as e:  # keep serving the old model if the new one is broken
        raise HTTPException(500, f"reload failed, still serving previous model: {e}")
    app.state.loaded = loaded
    attach(app.state.monitor, loaded, reload=True)
    return health()


@app.get("/monitor")
def monitor(last: int = 50):
    """Drift status of live traffic, plus the last `last` block scores (0 = all kept)."""
    return app.state.monitor.snapshot(last)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus scrape endpoint."""
    return PlainTextResponse(app.state.monitor.prometheus(),
                             media_type="text/plain; version=0.0.4")
