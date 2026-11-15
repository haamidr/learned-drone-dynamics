import numpy as np
import torch

from src.drift import DriftSchedule, as_training_data, flight_score, load_dir, promote, simulate_flight
from src.model import build_model
from src.simulator import MASS

CFG = {"hidden_size": 16, "num_layers": 2}


def test_schedule_ramps_between_nominal_and_drifted():
    s = DriftSchedule(start=10, end=20, mass=0.6, wind_x=0.3)
    assert s.at(0) == (MASS, 0.0)
    np.testing.assert_allclose(s.at(15), ((MASS + 0.6) / 2, 0.15))
    assert s.at(100) == (0.6, 0.3)


def test_simulated_flight_shapes():
    S, A = simulate_flight(np.random.default_rng(0), MASS, 0.0)
    assert S.shape == (101, 6) and A.shape == (100, 2)


def test_training_data_format():
    rng = np.random.default_rng(0)
    one_step, (S, A, W) = as_training_data([simulate_flight(rng, MASS, 0.0) for _ in range(3)])
    assert one_step[0].shape == (300, 6) and one_step[1].shape == (300, 2)
    assert S.shape == (3, 101, 6) and W.shape == (3, 2)


def test_promote_round_trip(tmp_path):
    torch.manual_seed(0)
    model = build_model(CFG).eval()
    promote(model, CFG, tmp_path / "m", {"version": 1})
    loaded, cfg, meta = load_dir(tmp_path / "m")
    S, A = simulate_flight(np.random.default_rng(0), MASS, 0.0)
    assert cfg == CFG and meta["version"] == 1
    assert flight_score(loaded, S, A) == flight_score(model, S, A)
    assert not (tmp_path / "m.tmp").exists()


def test_schedule_reverts_to_nominal():
    s = DriftSchedule(start=10, end=20, mass=0.6, wind_x=0.3, revert=30)
    assert s.at(25) == (0.6, 0.3)
    assert s.at(30) == (MASS, 0.0)
    assert DriftSchedule(revert=None).at(10_000) == (DriftSchedule().mass, DriftSchedule().wind_x)
