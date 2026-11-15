import numpy as np
import torch

from src.generate_data import generate_trajectories
from src.model import DynamicsMLP
from src.train import multistep_loss


def test_trajectory_shapes():
    S, A = generate_trajectories(3, 20, np.random.default_rng(0))
    assert S.shape == (3, 21, 6) and A.shape == (3, 20, 2)


def test_multistep_loss_horizon_one_matches_one_step_error():
    """With horizon 1 there is no feedback, so it must equal the scaled one-step error."""
    torch.manual_seed(0)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(1, 1, np.random.default_rng(0)))
    model = DynamicsMLP(hidden_size=16, num_layers=2)
    model.fit_normalizers(torch.randn(50, 6), torch.randn(50, 2), torch.randn(50, 6))
    expected = torch.mean(((model(S[:, 0], A[:, 0]) - S[:, 1]) / model.out_norm.std) ** 2)
    torch.testing.assert_close(multistep_loss(model, S, A, torch.zeros(1, 2), horizon=1, batch_size=4), expected)


def test_history_losses_run_and_backprop():
    from src.model import HistoryDynamics
    from src.train import history_losses

    torch.manual_seed(0)
    S, A = (torch.tensor(z, dtype=torch.float32)
            for z in generate_trajectories(4, 30, np.random.default_rng(0)))
    model = HistoryDynamics(history_len=5, latent_dim=2, hidden_size=16, num_layers=2)
    model.fit_normalizers(S, A)
    one, multi = history_losses(model, S, A, horizon=4, batch_size=8)
    (one + multi).backward()
    assert torch.isfinite(one) and torch.isfinite(multi)
    assert model.encoder[0].weight.grad.abs().sum() > 0  # gradients reach the encoder
