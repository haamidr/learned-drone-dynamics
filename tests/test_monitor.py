import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.autoretrain import read_log, to_flights
from src.monitor import LiveMonitor

STD = [1.0] * 6


def feed(mon, flight_id, errors):
    """One flight whose predictions are off by `errors[t]` (in std units) at each step."""
    state = [0.0] * 6
    for t, e in enumerate(errors + [0.0]):
        nxt_pred = [float(t + 1) + e] * 6  # prediction for the next state
        mon.record(flight_id, state, [2.4, 2.4], None, nxt_pred, 0.001)
        state = [float(t + 1)] * 6  # what is then observed


def test_prediction_is_scored_against_next_observed_state():
    mon = LiveMonitor(block=2, ref_blocks=100)
    mon.set_model("m", STD)
    feed(mon, "a", [0.5, 0.5])
    assert mon.n_observed == 2 and mon.n_predictions == 3
    assert mon.ref == [pytest.approx(0.25)]  # error 0.5 std -> score 0.25


def test_requests_without_flight_id_are_counted_not_scored():
    mon = LiveMonitor(block=2)
    mon.set_model("m", STD)
    for _ in range(5):
        mon.record(None, [0.0] * 6, [2.4, 2.4], None, [1.0] * 6, 0.001)
    assert mon.n_predictions == 5 and mon.n_observed == 0


def test_calibrate_alarm_and_clear():
    rng = np.random.default_rng(0)
    mon = LiveMonitor(block=10, ref_blocks=5, k_std=4, patience=2)
    mon.set_model("m", STD)
    for i in range(5):  # calibration: small errors
        feed(mon, f"ref{i}", list(rng.normal(0, 0.1, 10)))
    assert mon.status() == "ok" and mon.threshold is not None
    feed(mon, "bad0", [1.0] * 10)
    assert mon.status() == "ok"  # one bad block is not enough (patience 2)
    feed(mon, "bad1", [1.0] * 10)
    assert mon.status() == "drift" and mon.alarms == 1
    for i in range(2):
        feed(mon, f"good{i}", list(rng.normal(0, 0.1, 10)))
    assert mon.status() == "ok" and mon.alarms == 1


def test_reload_keeps_threshold_and_drops_pending():
    mon = LiveMonitor(block=1, ref_blocks=1)
    mon.set_model("old", STD)
    feed(mon, "a", [0.1])
    threshold = mon.threshold
    mon.record("b", [0.0] * 6, [2.4, 2.4], None, [9.0] * 6, 0.001)
    mon.set_model("new", STD, reload=True)
    mon.record("b", [0.0] * 6, [2.4, 2.4], None, [0.0] * 6, 0.001)  # old prediction not scored
    assert mon.threshold == threshold and mon.reloads == 1 and mon.n_observed == 1


def test_threshold_from_meta_skips_calibration():
    mon = LiveMonitor(block=1, ref_blocks=50)
    mon.set_model("m", STD, threshold=0.3)
    assert mon.status() == "ok" and mon.threshold == 0.3


def test_traffic_log_round_trip_to_training_chunks(tmp_path):
    log = tmp_path / "t.jsonl"
    mon = LiveMonitor(block=100, log_path=log)
    mon.set_model("m", STD)
    feed(mon, "a", [0.0] * 12)
    feed(mon, "b", [0.0] * 7)
    mon.log.flush()
    recs = read_log(log)
    assert len(recs) == 19 and recs[0]["flight_id"] == "a"
    flights = to_flights(recs, chunk=5)
    assert set(flights) == {"a", "b"} and len(flights["a"]) == 2 and len(flights["b"]) == 1
    S, A = flights["a"][0]
    assert S.shape == (6, 6) and A.shape == (5, 2)
    np.testing.assert_array_equal(S[1:, 0], np.arange(1, 6))  # states join up
    assert len(read_log(log, after=10, upto=15)) == 5


def test_to_flights_cuts_at_gaps():
    def rec(n, s, ns):
        return {"n": n, "flight_id": "a", "state": [s] * 6, "thrusts": [2.4, 2.4], "next_state": [ns] * 6}
    recs = [rec(1, 0, 1), rec(2, 1, 2), rec(3, 5, 6), rec(4, 6, 7)]  # gap between 2 and 3
    assert len(to_flights(recs, chunk=2)["a"]) == 2
    assert "a" not in to_flights(recs, chunk=3)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from tests.test_api import CFG, write_model

    write_model(tmp_path / "m", CFG)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("MONITOR_BLOCK", "2")
    monkeypatch.setenv("MONITOR_REF_BLOCKS", "2")
    monkeypatch.setenv("TRAFFIC_LOG", str(tmp_path / "log.jsonl"))
    with TestClient(api.app) as c:
        c.log = tmp_path / "log.jsonl"
        yield c


def test_api_monitor_and_metrics(client):
    state = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(6):
        r = client.post("/predict", json={"state": state, "thrusts": [2.45, 2.45], "flight_id": "f1"})
        state = r.json()["next_state"]  # observed == predicted -> score 0
    client.post("/predict", json={"state": state, "thrusts": [2.45, 2.45]})  # unmonitored
    m = client.get("/monitor").json()
    assert m["n_predictions"] == 7 and m["n_observed"] == 5
    assert m["status"] == "ok" and m["threshold"] == pytest.approx(0.0, abs=1e-9)
    assert len(m["recent_blocks"]) == 2
    client.app.state.monitor.log.flush()
    assert len(client.log.read_text().splitlines()) == 5

    text = client.get("/metrics").text
    metrics = dict(line.rsplit(" ", 1) for line in text.splitlines() if not line.startswith("#"))
    assert metrics["drone_predictions_total"] == "7"
    assert metrics["drone_observed_transitions_total"] == "5"
    assert metrics['drone_predict_latency_seconds_bucket{le="+Inf"}'] == "7"
    assert metrics['drone_model_info{run_name="test-run"}'] == "1"


def test_api_rejects_bad_flight_id(client):
    body = {"state": [0.0] * 6, "thrusts": [2.4, 2.4], "flight_id": ""}
    assert client.post("/predict", json=body).status_code == 422


def test_retrainer_score_matches_api_score(client):
    """The retrainer judges stored models with the same number the API alarms on."""
    import torch
    from src.autoretrain import score_records

    rng = np.random.default_rng(0)
    state = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(3):
        r = client.post("/predict", json={"state": state, "thrusts": [2.45, 2.45], "flight_id": "f"})
        state = (np.array(r.json()["next_state"]) + rng.normal(0, 0.01, 6)).tolist()  # noisy observation
    client.app.state.monitor.log.flush()
    recs = read_log(client.log)
    from src.serving import TorchBackend
    model = TorchBackend(client.app.state.loaded.dir).model  # the API itself runs on onnxruntime
    torch.testing.assert_close(score_records(model, recs),
                               float(np.mean([r["score"] for r in recs])), rtol=1e-4, atol=0)
