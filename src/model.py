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


class DynamicsMLP(nn.Module):
    """Predicts x_next = x + delta(x, u). The network learns the normalized delta."""

    def __init__(self, state_dim=6, input_dim=2, hidden_size=128, num_layers=3):
        super().__init__()
        layers, d = [], state_dim + input_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_size), nn.Tanh()]
            d = hidden_size
        layers.append(nn.Linear(d, state_dim))
        self.net = nn.Sequential(*layers)
        self.in_norm = Normalizer(state_dim + input_dim)
        self.out_norm = Normalizer(state_dim)

    def fit_normalizers(self, states, thrusts, next_states):
        self.in_norm.fit(torch.cat([states, thrusts], dim=-1))
        self.out_norm.fit(next_states - states)

    def forward_normalized(self, states, thrusts):
        """Normalized delta prediction; used for the training loss."""
        return self.net(self.in_norm.normalize(torch.cat([states, thrusts], dim=-1)))

    def forward(self, states, thrusts):
        """Predicted next state in physical units."""
        return states + self.out_norm.denormalize(self.forward_normalized(states, thrusts))
