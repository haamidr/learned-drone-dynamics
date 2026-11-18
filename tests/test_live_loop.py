"""The live loop's moving parts: traffic log writer and reader, promotion gate, /reload
token, the retrainer's decisions, and smoke runs of the drift and experiments drivers."""
import json
import sys

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src import api, drift, experiments
from src.autoretrain import LogTail, Retrainer, read_log
from src.drift import promote, should_promote, simulate_flight
from src.model import build_model
from src.monitor import LiveMonitor, TrafficLog
from tests.test_api import CFG, write_model

FT = {"hidden_size": 16, "num_layers": 2, "learning_rate": 1e-3, "epochs": 5, "batch_size": 64,
      "multistep_horizon": 5, "multistep_weight": 0.01, "use_trajectories": True, "val_frac": 0.1,
      "seed": 0}


def rec(n, **kw):
    return {"n": n, "flight_id": "a", "state": [0.0] * 6, "thrusts": [2.4, 2.4],
            "next_state": [0.0] * 6, **kw}


# ---- traffic log -----------------------------------------------------------------------

def test_traffic_log_rotates_and_read_log_spans_both_files(tmp_path):
    path = tmp_path / "t.jsonl"
    log = TrafficLog(path, max_bytes=300)
    for n in range(1, 4):
        log.put(rec(n))
        log.flush()  # one record per write: the size check runs each time
    log.close()
    assert (tmp_path / "t.jsonl.1").exists() and log.rotations >= 1
    assert [r["n"] for r in read_log(path)][-1] == 3
    assert log.written_n == 3


def test_log_tail_reads_incrementally_and_survives_rotation_and_restart(tmp_path):
    path = tmp_path / "t.jsonl"
    tail = LogTail(path)
    tail.poll()  # no file yet
    with path.open("w") as f:
        f.write(json.dumps(rec(1)) + "\n" + json.dumps(rec(2))[:10])  # second line half written
    tail.poll()
    assert tail.last_n == 1
    with path.open("a") as f:
        f.write(json.dumps(rec(2))[10:] + "\n")
    tail.poll()
    assert [r["n"] for r in tail.records] == [1, 2]

    with path.open("a") as f:  # more lines, then the API rotates and continues
        f.write(json.dumps(rec(3)) + "\n")
    path.rename(tmp_path / "t.jsonl.1")
    path.write_text(json.dumps(rec(4)) + "\n")
    tail.poll()
    assert [r["n"] for r in tail.records] == [1, 2, 3, 4]
    assert [r["n"] for r in tail.between(1, 3)] == [2, 3]

    with path.open("a") as f:  # API restarted: counting starts again
        f.write(json.dumps(rec(1)) + "\n")
    tail.poll()
    assert [r["n"] for r in tail.records] == [1]


def test_monitor_does_not_write_on_the_request_thread(tmp_path, monkeypatch):
    mon = LiveMonitor(block=100, log_path=tmp_path / "t.jsonl")
    mon.set_model("m", [1.0] * 6)
    calls = []
    monkeypatch.setattr(mon.log, "put", lambda r: calls.append(r))  # nothing reaches the file
    for t in range(3):
        mon.record("a", [float(t)] * 6, [2.4, 2.4], None, [float(t + 1)] * 6, 0.0)
    assert len(calls) == 2 and not (tmp_path / "t.jsonl").read_text()


# ---- promotion gate and /reload token -----------------------------------------------

@pytest.mark.parametrize("cand, curr, ok", [
    (0.009, 0.010, True),   # under the threshold (0.01): promote
    (0.15, 0.18, False),    # 17% better but still above: noise, keep the served model
    (0.07, 0.18, True),     # above the threshold but 61% better: promote
    (0.20, 0.18, False),    # worse
])
def test_should_promote(cand, curr, ok):
    assert should_promote(cand, curr, threshold=0.01, min_gain=0.2) is ok


def test_reload_requires_token_when_set(tmp_path, monkeypatch):
    write_model(tmp_path / "m", CFG)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("RELOAD_TOKEN", "s3cret")
    with TestClient(api.app) as c:
        assert c.post("/reload").status_code == 401
        assert c.post("/reload", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/reload", headers={"Authorization": "Bearer s3cret"}).status_code == 200


# ---- retrainer ---------------------------------------------------------------------------

def flights(n, seed, mass=0.5, wind=0.0):
    rng = np.random.default_rng(seed)
    return [simulate_flight(rng, mass, wind) for _ in range(n)]


def fitted_model(data, seed=0):
    torch.manual_seed(seed)
    model = build_model(FT)
    S = torch.tensor(np.concatenate([s[:-1] for s, _ in data]), dtype=torch.float32)
    A = torch.tensor(np.concatenate([a for _, a in data]), dtype=torch.float32)
    Y = torch.tensor(np.concatenate([s[1:] for s, _ in data]), dtype=torch.float32)
    model.fit_normalizers(S, A, Y)
    return model.eval()


def send_traffic(path, model, data, block=100, start=0):
    """What the API does: predict with `model`, score one step late, log."""
    mon = LiveMonitor(block=block, ref_blocks=1000, log_path=path)
    mon.set_model("m", model.out_norm.std.tolist())
    mon.n_observed = start
    with torch.no_grad():
        for i, (S, A) in enumerate(data):
            St, At = torch.tensor(S, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)
            pred = model(St[:-1], At)
            for t in range(len(A)):
                mon.record(f"f{start}-{i}", S[t].tolist(), A[t].tolist(), None, pred[t].tolist(), 0.0)
            mon.record(f"f{start}-{i}", S[-1].tolist(), [2.4, 2.4], None, S[-1].tolist(), 0.0)
    mon.log.close()
    return mon.n_observed


def snapshot(alarms, alarm_at, threshold, block=100):
    return {"alarms": alarms, "alarm_at_observation": alarm_at, "threshold": threshold,
            "last_score": 1.0, "model": "x", "settings": {"block": block}}


def test_retrainer_switches_back_to_a_stored_model_that_fits(tmp_path):
    data = flights(3, 0)
    good, bad = fitted_model(data, 0), fitted_model(data, 1)
    with torch.no_grad():
        for p in bad.parameters():
            p.add_(0.5)
    promote(good, FT, tmp_path / "live-pool" / "v0", {"run_name": "good", "version": 0})
    promote(bad, FT, tmp_path / "live", {"run_name": "bad"})
    log = tmp_path / "t.jsonl"
    n = send_traffic(log, bad, data)
    reloads = []
    r = Retrainer(tmp_path / "live", LogTail(log), notify=lambda: reloads.append(1) or True,
                  log=lambda m: None)
    assert [e["version"] for e in r.pool] == [0, 1] and r.current["version"] == 1
    assert r.step(snapshot(0, None, 1.0)) is None  # alarms before start are not ours
    from src.autoretrain import score_records
    good_score = score_records(good, read_log(log), after=n - 100)
    assert r.step(snapshot(1, n, threshold=good_score * 1.01)) == "switched"
    meta = json.loads((tmp_path / "live" / "meta.json").read_text())
    assert meta["run_name"] == "good" and meta["drift_threshold"] == pytest.approx(good_score * 1.01)
    assert reloads == [1]


def test_retrainer_waits_for_the_log_then_collects_and_retrains(tmp_path):
    nominal = flights(4, 0)
    model = fitted_model(nominal)
    promote(model, FT, tmp_path / "live", {"run_name": "base"})
    log = tmp_path / "t.jsonl"
    r = Retrainer(tmp_path / "live", LogTail(log), collect=4, val_flights=1, ft_epochs=60,
                  ft_lr=1e-3, settle=0, log=lambda m: None)
    r.step(snapshot(0, None, 1e-6))
    assert r.step(snapshot(1, 300, 1e-6)) == "waiting-for-log"  # alarm before its records are on disk
    n = send_traffic(log, model, nominal[:3])
    assert r.step(snapshot(1, n, 1e-6)) == "collecting"  # threshold too low for any stored model
    assert r.step(snapshot(1, n, 1e-6)) is None  # still collecting
    drifted = flights(4, 1, mass=0.6, wind=0.3)
    send_traffic(log, model, drifted, start=n)
    assert r.step(snapshot(1, n, 1e-6)) == "promoted"
    assert r.current["version"] == 1 and (tmp_path / "live-pool" / "v1" / "model.pt").exists()
    assert json.loads((tmp_path / "live" / "meta.json").read_text())["run_name"].startswith("live-retrain")


class FakeTail:
    """The log is fully written up to `last_n`; no records needed (only the served model is
    in the pool, so the pool check reads nothing)."""
    def __init__(self, last_n=10**9):
        self.last_n = last_n

    def poll(self):
        pass

    def between(self, a, b):
        return []


def blocks_snapshot(scores, start=1000, block=100, threshold=0.1):
    snap = snapshot(1, start, threshold, block)
    snap["recent_blocks"] = [{"n": start + (i + 1) * block, "score": sc} for i, sc in enumerate(scores)]
    return snap


def settling_retrainer(tmp_path, **kw):
    promote(fitted_model(flights(2, 0)), FT, tmp_path / "live", {"run_name": "base"})
    r = Retrainer(tmp_path / "live", FakeTail(), settle=3, settle_tol=0.1, log=lambda m: None, **kw)
    r.step(snapshot(0, None, 0.1))
    assert r.step(blocks_snapshot([])) == "settling"
    return r


def test_retrainer_waits_for_the_drift_to_settle_before_collecting(tmp_path):
    r = settling_retrainer(tmp_path)
    ramp = [0.12, 0.13, 0.14, 0.15, 0.16, 0.17]
    assert r.step(blocks_snapshot(ramp[:5])) is None  # fewer than 2 x settle blocks
    assert r.step(blocks_snapshot(ramp)) is None  # still rising: 0.13 -> 0.16
    plateau = ramp + [0.19, 0.18, 0.19, 0.185, 0.19, 0.18]
    assert r.step(blocks_snapshot(plateau)) == "collecting"
    assert r.collecting_from == 1000 + len(plateau) * 100  # fresh traffic only, not the ramp


def test_retrainer_does_not_retrain_when_the_drift_went_away(tmp_path):
    r = settling_retrainer(tmp_path)
    assert r.step(blocks_snapshot([0.12, 0.11, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07])) == "recovered"
    assert r.collecting_from is None and r.settling_from is None


def test_retrainer_goes_ahead_if_the_drift_never_settles(tmp_path):
    r = settling_retrainer(tmp_path, settle_max=8)
    rising = [0.12 * 1.1 ** i for i in range(8)]
    assert r.step(blocks_snapshot(rising[:7])) is None
    assert r.step(blocks_snapshot(rising)) == "collecting"


# ---- drivers -----------------------------------------------------------------------------

def test_drift_main_smoke(tmp_path, monkeypatch, capsys):
    data = flights(3, 0)
    promote(fitted_model(data), FT, tmp_path / "m", {"run_name": "base"})
    monkeypatch.setattr(sys, "argv", [
        "drift", "--model-dir", str(tmp_path / "m"), "--flights", "14", "--ref-flights", "4",
        "--patience", "2", "--collect", "3", "--val-flights", "1", "--ft-epochs", "3",
        "--stream-out", str(tmp_path / "stream.npz")])
    real = drift.DriftSchedule
    monkeypatch.setattr(drift, "DriftSchedule", lambda revert=None: real(start=5, end=8, revert=None))
    drift.main()
    out = capsys.readouterr().out
    assert "DRIFT ALARM" in out and "retrained on 2 flights" in out  # both paths ran
    stream = np.load(tmp_path / "stream.npz")
    assert stream["traj_states"].shape == (14, 101, 6)
    assert (tmp_path / "stream.png").exists()


def test_experiments_run_builds_commands_and_skips_finished(monkeypatch):
    calls = []
    monkeypatch.setattr(experiments, "ensure_data", lambda key: f"data/{key}.npz")
    monkeypatch.setattr(experiments.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(experiments, "find_run", lambda name: "id" if name == "nominal-s1" else None)
    experiments.run_one("nominal", 1)
    experiments.run_one("physics", 1)
    assert calls == []  # already finished / nothing to train
    experiments.run_one("adaptive", 2)
    cmd = calls[0]
    assert cmd[2:4] == ["src.train", "--config"] and "configs/experiments/history.json" in cmd
    assert cmd[-2:] == ["--run-name", "adaptive-s2"] and "data/mass_wind_noisy.npz" in cmd


def test_experiments_fmt():
    assert experiments.fmt([0.01]) == "1.00"
    assert experiments.fmt([0.01, 0.03]) == "2.00 ± 1.41"
