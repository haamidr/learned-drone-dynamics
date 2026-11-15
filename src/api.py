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
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.model import build_model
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


class LoadedModel:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        meta_path = model_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        model = build_model(cfg)
        if model.history_len:
            raise ValueError("history models need a window of past steps; /predict serves "
                             "single-step models only")
        model.load_state_dict(torch.load(model_dir / "model.pt", weights_only=True))
        self.model = model.eval()
        self.needs_wind = model.context_dim > 0
        self.name = self.meta.get("run_name", model_dir.name)
        # scale for monitoring errors: the one-step change the model was trained on
        norm = getattr(model, "out_norm", None)
        self.delta_std = norm.std.tolist() if norm is not None else [1.0] * len(STATE_NAMES)


def model_dir():
    return os.environ.get("MODEL_DIR", "models/current")


def make_monitor():
    env = os.environ.get
    return LiveMonitor(block=int(env("MONITOR_BLOCK", 100)),
                       ref_blocks=int(env("MONITOR_REF_BLOCKS", 20)),
                       k_std=float(env("MONITOR_K_STD", 4.0)),
                       patience=int(env("MONITOR_PATIENCE", 3)),
                       log_path=env("TRAFFIC_LOG") or None)


def attach(monitor, loaded, reload=False):
    monitor.set_model(loaded.name, loaded.delta_std, loaded.meta.get("drift_threshold"), reload)


@asynccontextmanager
async def lifespan(app):
    app.state.loaded = LoadedModel(model_dir())
    app.state.monitor = make_monitor()
    attach(app.state.monitor, app.state.loaded)
    yield


app = FastAPI(title="Learned drone dynamics", lifespan=lifespan)


@app.get("/health")
def health():
    loaded = app.state.loaded
    return {"status": "ok", "model": loaded.meta, "needs_wind": loaded.needs_wind}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    loaded = app.state.loaded
    if loaded.needs_wind and req.wind is None:
        raise HTTPException(422, "this model takes wind as an input; include 'wind': [wx, wz]")
    x = torch.tensor([req.state], dtype=torch.float32)
    u = torch.tensor([req.thrusts], dtype=torch.float32)
    w = torch.tensor([req.wind], dtype=torch.float32) if req.wind is not None else None
    with torch.no_grad():
        nxt = loaded.model(x, u, w)[0].tolist()
    app.state.monitor.record(req.flight_id, req.state, req.thrusts, req.wind, nxt,
                             time.perf_counter() - t0)
    return PredictResponse(next_state=nxt, state_names=STATE_NAMES, dt=DT, model_run=loaded.name)


@app.post("/reload")
def reload():
    """Re-read MODEL_DIR, e.g. after automatic retraining exported a new model."""
    try:
        loaded = LoadedModel(model_dir())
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
