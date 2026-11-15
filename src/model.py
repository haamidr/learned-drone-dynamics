"""MLP that predicts the state change over one time step, with built-in normalization."""
import torch
from torch import nn


class Normalizer(nn.Module):
    """Stores mean/std as buffers so they are saved with the model."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, data):
        self.mean.copy_(data.mean(dim=0))
        self.std.copy_(data.std(dim=0).clamp_min(1e-6))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


N_POS = 2  # px, pz come first in the state vector


class DynamicsMLP(nn.Module):
    """Predicts x_next = x + delta(x, u). The network learns the normalized delta.

    The physics does not depend on where the drone is, so positions are dropped from the
    network input: delta = f(vx, vz, phi, omega, u). This makes the model exactly
    translation-invariant and stops position drift from pushing inputs out of range.

    With context_dim > 0 the network also receives a context vector (here: the wind force),
    i.e. delta = f(vx, vz, phi, omega, u, c). With context_dim = 0 any context is ignored.
    """

    def __init__(self, state_dim=6, input_dim=2, hidden_size=128, num_layers=3, context_dim=0):
        super().__init__()
        self.context_dim = context_dim
        d_in = state_dim - N_POS + input_dim + context_dim
        layers, d = [], d_in
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_size), nn.Tanh()]
            d = hidden_size
        layers.append(nn.Linear(d, state_dim))
        self.net = nn.Sequential(*layers)
        self.in_norm = Normalizer(d_in)
        self.out_norm = Normalizer(state_dim)

    def _inputs(self, states, thrusts, context=None):
        parts = [states[..., N_POS:], thrusts]
        if self.context_dim:
            if context is None:
                raise ValueError("this model was built with context_dim > 0 and needs context")
            parts.append(context)
        return torch.cat(parts, dim=-1)

    def fit_normalizers(self, states, thrusts, next_states, context=None):
        self.in_norm.fit(self._inputs(states, thrusts, context))
        self.out_norm.fit(next_states - states)

    def forward_normalized(self, states, thrusts, context=None):
        """Normalized delta prediction; used for the training loss."""
        return self.net(self.in_norm.normalize(self._inputs(states, thrusts, context)))

    def forward(self, states, thrusts, context=None):
        """Predicted next state in physical units."""
        delta = self.out_norm.denormalize(self.forward_normalized(states, thrusts, context))
        return states + delta


class LinearDynamics(nn.Module):
    """Baseline: x_next = x + W [x, u, 1], fit in closed form by least squares.

    Same interface as DynamicsMLP, so the same evaluation code works for both.
    """

    def __init__(self, state_dim=6, input_dim=2):
        super().__init__()
        self.context_dim = 0
        self.register_buffer("W", torch.zeros(state_dim + input_dim + 1, state_dim))

    @staticmethod
    def _features(states, thrusts):
        ones = torch.ones(states.shape[0], 1, dtype=states.dtype)
        return torch.cat([states, thrusts, ones], dim=-1)

    def fit(self, states, thrusts, next_states):
        A = self._features(states, thrusts).double()
        B = (next_states - states).double()
        self.W.copy_(torch.linalg.lstsq(A, B).solution.float())
        return self

    def forward(self, states, thrusts, context=None):  # context ignored, kept for a shared interface
        return states + self._features(states, thrusts) @ self.W
