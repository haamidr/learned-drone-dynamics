"""Model-predictive control: the planner flies a perfect model to the target, the cost has no
bias against holding position under a disturbance, and history models get their context."""
import numpy as np
import torch

from src import mpc
from src.model import build_model


def test_cost_does_not_penalize_what_holding_position_needs():
    # at the target, still, leaning 0.3 rad into a wind with extra thrust: free
    x = torch.tensor([[*mpc.TARGET, 0.0, 0.0, 0.3, 0.0]])
    u = torch.tensor([[3.2, 3.2]])
    assert mpc.stage_cost(x, u, u).item() == 0.0
    off = x.clone()
    off[0, 0] += 0.1
    assert mpc.stage_cost(off, u, u).item() > 0.0


def test_oracle_mpc_reaches_and_holds_the_target_in_wind(monkeypatch):
    monkeypatch.setattr(mpc, "SAMPLES", 64)
    monkeypatch.setattr(mpc, "STEPS", 50)
    monkeypatch.setattr(mpc, "HOLD_FROM", 30)
    traj, crashed = mpc.episode(mpc.CEMController(mpc.TrueDynamics(0.5, 1.0)), 0.5, 1.0, seed=0)
    hold, settle, _ = mpc.metrics(traj, crashed)
    assert not crashed and hold < 0.05 and settle < 2.0


def test_pid_without_integral_is_pushed_off_target_by_wind():
    g = dict(kp=4.0, kd=3.5, k_phi=4.0, k_omega=0.7, tilt=0.6)
    pd = mpc.metrics(*mpc.episode(mpc.PositionPID(**g), 0.5, 1.0, seed=0))[0]
    pid = mpc.metrics(*mpc.episode(mpc.PositionPID(**g, ki=5.0), 0.5, 1.0, seed=0))[0]
    assert pid < pd


def test_history_models_plan_with_the_context_of_the_last_steps():
    torch.manual_seed(0)
    model = build_model({"hidden_size": 8, "num_layers": 1, "history_len": 3, "latent_dim": 2}).eval()
    c = mpc.CEMController(model)
    S = [np.array([0.0, 5.0, 0.1 * i, 0.0, 0.0, 0.0]) for i in range(5)]
    A = [np.array([2.45, 2.45])] * 4
    torch.testing.assert_close(c.context((S[:2], A[:1])), model.default_context[None])
    want = model.make_context(torch.tensor(np.array(S[-4:]), dtype=torch.float32)[None],
                              torch.tensor(np.array(A[-3:]), dtype=torch.float32)[None])
    torch.testing.assert_close(c.context((S, A)), want)
    u = c(S[-1], (S, A))
    assert u.shape == (2,) and np.all((u >= mpc.THRUST_LOW) & (u <= mpc.THRUST_HIGH))
