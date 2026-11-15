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
        self.history_len = 0
        d_in = state_dim - N_POS + input_dim + context_dim
        layers, d = [], d_in
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_size), nn.Tanh()]
            d = hidden_size
        layers.append(nn.Linear(d, state_dim))
        self.net = nn.Sequential(*layers)
        self.in_norm = Normalizer(d_in)
        self.out_norm = Normalizer(state_dim)

    def make_context(self, hist_states, hist_thrusts, wind):
        """Context for a rollout: the true wind if this model takes it, else nothing."""
        return wind if self.context_dim else None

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
        self.history_len = 0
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

    def make_context(self, hist_states, hist_thrusts, wind):
        return None

    def forward(self, states, thrusts, context=None):  # context ignored, kept for a shared interface
        return states + self._features(states, thrusts) @ self.W


def history_features(hist_states, hist_thrusts):
    """Per-step features of an observed history: [vx, vz, phi, omega, u, change in those 4].

    hist_states (B, K+1, 6), hist_thrusts (B, K, 2) -> (B, K, 10). Positions are dropped,
    as in DynamicsMLP; the state *changes* are what reveal an unmodelled force like wind.
    """
    s = hist_states[..., N_POS:]
    return torch.cat([s[:, :-1], hist_thrusts, s[:, 1:] - s[:, :-1]], dim=-1)


class HistoryDynamics(nn.Module):
    """Dynamics model that infers hidden conditions (e.g. wind) from the last K observed steps.

    An encoder turns the history into a small latent vector, which DynamicsMLP receives as
    context in place of the true wind. Both are trained together; the wind is never given.
    """

    N_FEAT = 10

    def __init__(self, history_len=10, latent_dim=4, hidden_size=128, num_layers=3,
                 encoder_hidden=64):
        super().__init__()
        self.history_len = history_len
        self.context_dim = latent_dim
        self.hist_norm = Normalizer(self.N_FEAT)
        self.encoder = nn.Sequential(
            nn.Linear(history_len * self.N_FEAT, encoder_hidden), nn.Tanh(),
            nn.Linear(encoder_hidden, encoder_hidden), nn.Tanh(),
            nn.Linear(encoder_hidden, latent_dim),
        )
        self.dyn = DynamicsMLP(hidden_size=hidden_size, num_layers=num_layers,
                               context_dim=latent_dim)

    @property
    def out_norm(self):
        return self.dyn.out_norm

    def fit_normalizers(self, S, A):
        """Fit from trajectories S (N, T+1, 6), A (N, T, 2).

        The latent is learned, so its slots in the dynamics input normalizer are left at
        mean 0 / std 1 and the encoder learns whatever scale suits it.
        """
        self.hist_norm.fit(history_features(S, A).reshape(-1, self.N_FEAT))
        flat = lambda z: z.reshape(-1, z.shape[-1])
        X, U, Y = flat(S[:, :-1]), flat(A), flat(S[:, 1:])
        self.dyn.fit_normalizers(X, U, Y, torch.zeros(len(X), self.context_dim))
        self.dyn.in_norm.mean[-self.context_dim:] = 0.0
        self.dyn.in_norm.std[-self.context_dim:] = 1.0

    def make_context(self, hist_states, hist_thrusts, wind=None):
        """Latent context from history (B, K+1, 6) and (B, K, 2). The wind argument is ignored."""
        feats = self.hist_norm.normalize(history_features(hist_states, hist_thrusts))
        return self.encoder(feats.flatten(1))

    def forward_normalized(self, states, thrusts, context):
        return self.dyn.forward_normalized(states, thrusts, context)

    def forward(self, states, thrusts, context):
        return self.dyn(states, thrusts, context)


def build_model(cfg):
    """Build an untrained model from a training config dict (as saved in model/config.json)."""
    if cfg.get("model_type") == "linear":
        return LinearDynamics()
    if cfg.get("history_len", 0) > 0:
        return HistoryDynamics(history_len=cfg["history_len"], latent_dim=cfg["latent_dim"],
                               hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"])
    return DynamicsMLP(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                       context_dim=2 if cfg.get("use_wind_input") else 0)
