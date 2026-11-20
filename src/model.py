"""MLP that predicts the state change over one time step, with built-in normalization.

Two systems (a model config picks one with "system"; planar is the default):
- planar: this repo's 2D quadrotor, state [px, pz, vx, vz, phi, omega], thrusts [left, right];
- quadrotor3d: a 3D quadrotor (benchmarks/safe_control_gym_3d), state [px, py, pz, vx, vy, vz,
  phi, theta, psi, p, q, r] (Z-Y-X Euler angles, body rates), four rotor thrusts.
"""
import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from src.simulator import ARM, DT, G, INERTIA, MASS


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

# Nominal constants of the physics prior: this repo's simulator. A model config may override
# them with "physics": {...} (e.g. for another drone, benchmarks/safe_control_gym).
PHYSICS = {"mass": MASS, "inertia": INERTIA, "arm": ARM, "dt": DT, "g": G}


def physics_constants(physics=None):
    unknown = set(physics or {}) - set(PHYSICS)
    if unknown:
        raise ValueError(f"unknown physics constants {sorted(unknown)}; known: {sorted(PHYSICS)}")
    return {**PHYSICS, **(physics or {})}


def physics_step(states, thrusts, physics=None):
    """Simplified physics: one explicit Euler step of the nominal drone (0.5 kg, no wind).

    Deliberately not the simulator itself (RK4, true mass and wind): it stands for the
    rough first-principles model an engineer would write down, and the network learns what
    it gets wrong (integration error, extra payload, wind). `physics` overrides the nominal
    constants (mass, inertia, arm, dt, g).
    """
    p = PHYSICS if physics is None else physics
    vx, vz, phi, omega = states[..., 2], states[..., 3], states[..., 4], states[..., 5]
    total = thrusts[..., 0] + thrusts[..., 1]
    ax = -total * torch.sin(phi) / p["mass"]
    az = total * torch.cos(phi) / p["mass"] - p["g"]
    alpha = (thrusts[..., 1] - thrusts[..., 0]) * p["arm"] / p["inertia"]
    return states + p["dt"] * torch.stack([vx, vz, ax, az, omega, alpha], dim=-1)


# 3D quadrotor: the Crazyflie of safe-control-gym. arm is the moment arm of each rotor about
# the roll and pitch axes (rotor distance / sqrt 2, X configuration), gamma = KM / KF
PHYSICS_3D = {"mass": 0.027, "ixx": 1.4e-5, "iyy": 1.4e-5, "izz": 2.17e-5, "arm": 0.0397 / math.sqrt(2),
              "gamma": 7.94e-12 / 3.16e-10, "dt": 0.02, "g": 9.8}


def physics_step_3d(states, thrusts, physics=None):
    """One explicit Euler step of the rigid-body quadrotor (nominal constants, no wind): the
    model safe-control-gym's MPC uses for its 3D quadrotor (quadrotor.py, _setup_symbolic),
    integrated cruder. Rotation R = Rz(psi) Ry(theta) Rx(phi); rotor mixing as there."""
    p = PHYSICS_3D if physics is None else physics
    v = states[..., 3:6]
    phi, theta, psi = states[..., 6], states[..., 7], states[..., 8]
    wp, wq, wr = states[..., 9], states[..., 10], states[..., 11]
    f1, f2, f3, f4 = thrusts[..., 0], thrusts[..., 1], thrusts[..., 2], thrusts[..., 3]
    cf, sf, ct, st, cp, sp = (torch.cos(phi), torch.sin(phi), torch.cos(theta), torch.sin(theta),
                              torch.cos(psi), torch.sin(psi))
    a_t = (f1 + f2 + f3 + f4) / p["mass"]  # along the body z axis = third column of R
    acc = torch.stack([a_t * (cp * st * cf + sp * sf), a_t * (sp * st * cf - cp * sf), a_t * ct * cf - p["g"]], -1)
    mx = p["arm"] * (f1 + f2 - f3 - f4)
    my = p["arm"] * (-f1 + f2 + f3 - f4)
    mz = p["gamma"] * (-f1 + f2 - f3 + f4)
    ixx, iyy, izz = p["ixx"], p["iyy"], p["izz"]
    rate_dot = torch.stack([(mx - (izz - iyy) * wq * wr) / ixx,
                            (my - (ixx - izz) * wp * wr) / iyy,
                            (mz - (iyy - ixx) * wp * wq) / izz], -1)
    ang_dot = torch.stack([wp + (sf * wq + cf * wr) * st / ct, cf * wq - sf * wr, (sf * wq + cf * wr) / ct], -1)
    return states + p["dt"] * torch.cat([v, acc, ang_dot, rate_dot], -1)


@dataclass(frozen=True)
class System:
    """What a dynamics model needs to know about the vehicle: sizes, where the positions are
    (first n_pos states; not network inputs, so models are translation-invariant), and the
    physics prior with its nominal constants."""
    name: str
    state_dim: int
    input_dim: int
    n_pos: int
    step: Callable
    defaults: dict

    def constants(self, physics=None):
        unknown = set(physics or {}) - set(self.defaults)
        if unknown:
            raise ValueError(f"unknown physics constants {sorted(unknown)} for {self.name}; known: "
                             f"{sorted(self.defaults)}")
        return {**self.defaults, **(physics or {})}

    @property
    def n_feat(self):
        """Per-step history features: the non-position state, the thrusts, and the state change."""
        return 2 * (self.state_dim - self.n_pos) + self.input_dim


SYSTEMS = {
    "planar": System("planar", 6, 2, 2, physics_step, PHYSICS),
    "quadrotor3d": System("quadrotor3d", 12, 4, 3, physics_step_3d, PHYSICS_3D),
}


def get_system(name=None):
    if name is None:
        return SYSTEMS["planar"]
    if name not in SYSTEMS:
        raise ValueError(f"unknown system {name!r}; known: {sorted(SYSTEMS)}")
    return SYSTEMS[name]


class PhysicsDynamics(nn.Module):
    """The physics prior alone, with the model interface; a baseline for the hybrid models."""

    def __init__(self, state_dim=None, physics=None, system=None):
        super().__init__()
        self.system = get_system(system)
        self.context_dim = 0
        self.history_len = 0
        self.physics = self.system.constants(physics)
        self.out_norm = Normalizer(state_dim or self.system.state_dim)  # delta scale, for scores

    def make_context(self, hist_states, hist_thrusts, wind):
        return None

    def forward(self, states, thrusts, context=None):
        return self.system.step(states, thrusts, self.physics)


class DynamicsMLP(nn.Module):
    """Predicts x_next = x + delta(x, u). The network learns the normalized delta.

    The physics does not depend on where the drone is, so positions are dropped from the
    network input: delta = f(vx, vz, phi, omega, u). This makes the model exactly
    translation-invariant and stops position drift from pushing inputs out of range.

    With context_dim > 0 the network also receives a context vector (here: the wind force),
    i.e. delta = f(vx, vz, phi, omega, u, c). With context_dim = 0 any context is ignored.

    With physics_prior the model is a hybrid: x_next = physics_step(x, u) + residual, and the
    network learns only the residual (res_norm scales it). out_norm still holds the scale of
    the whole one-step delta, so losses and monitoring scores mean the same for every model.
    """

    def __init__(self, state_dim=None, input_dim=None, hidden_size=128, num_layers=3, context_dim=0,
                 physics_prior=False, physics=None, system=None):
        super().__init__()
        self.system = get_system(system)
        state_dim = state_dim or self.system.state_dim
        input_dim = input_dim or self.system.input_dim
        self.context_dim = context_dim
        self.history_len = 0
        self.physics_prior = physics_prior
        self.physics = self.system.constants(physics)
        d_in = state_dim - self.system.n_pos + input_dim + context_dim
        layers, d = [], d_in
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_size), nn.Tanh()]
            d = hidden_size
        layers.append(nn.Linear(d, state_dim))
        self.net = nn.Sequential(*layers)
        self.in_norm = Normalizer(d_in)
        self.out_norm = Normalizer(state_dim)
        if physics_prior:
            self.res_norm = Normalizer(state_dim)

    def make_context(self, hist_states, hist_thrusts, wind):
        """Context for a rollout: the true wind if this model takes it, else nothing."""
        return wind if self.context_dim else None

    def _inputs(self, states, thrusts, context=None):
        parts = [states[..., self.system.n_pos:], thrusts]
        if self.context_dim:
            if context is None:
                raise ValueError("this model was built with context_dim > 0 and needs context")
            parts.append(context)
        return torch.cat(parts, dim=-1)

    def fit_normalizers(self, states, thrusts, next_states, context=None):
        self.in_norm.fit(self._inputs(states, thrusts, context))
        self.out_norm.fit(next_states - states)
        if self.physics_prior:
            self.res_norm.fit(next_states - self.system.step(states, thrusts, self.physics))

    def forward_normalized(self, states, thrusts, context=None):
        """Normalized delta prediction (out_norm units); used for the training loss."""
        out = self.net(self.in_norm.normalize(self._inputs(states, thrusts, context)))
        if not self.physics_prior:
            return out
        nxt = self.system.step(states, thrusts, self.physics) + self.res_norm.denormalize(out)
        return self.out_norm.normalize(nxt - states)

    def forward(self, states, thrusts, context=None):
        """Predicted next state in physical units."""
        out = self.net(self.in_norm.normalize(self._inputs(states, thrusts, context)))
        if self.physics_prior:
            return self.system.step(states, thrusts, self.physics) + self.res_norm.denormalize(out)
        return states + self.out_norm.denormalize(out)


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


def history_features(hist_states, hist_thrusts, physics_residual=False, physics=None, system=None):
    """Per-step features of an observed history: [vx, vz, phi, omega, u, change in those 4].

    hist_states (B, K+1, 6), hist_thrusts (B, K, 2) -> (B, K, 10). Positions are dropped,
    as in DynamicsMLP; the state *changes* are what reveal an unmodelled force like wind.
    With physics_residual the change is replaced by what physics_step got wrong
    (observed next state - physics prediction): the thrust-driven motion is removed, and a
    wind or extra mass shows up directly, in proportion to its size.
    """
    sys_ = get_system(system)
    s = hist_states[..., sys_.n_pos:]
    if physics_residual:
        change = s[:, 1:] - sys_.step(hist_states[:, :-1], hist_thrusts, physics)[..., sys_.n_pos:]
    else:
        change = s[:, 1:] - s[:, :-1]
    return torch.cat([s[:, :-1], hist_thrusts, change], dim=-1)


class HistoryDynamics(nn.Module):
    """Dynamics model that infers hidden conditions (e.g. wind) from the last K observed steps.

    An encoder turns the history into a small latent vector, which DynamicsMLP receives as
    context in place of the true wind. Both are trained together; the wind is never given.
    """

    def __init__(self, history_len=10, latent_dim=4, hidden_size=128, num_layers=3,
                 encoder_hidden=64, physics_prior=False, residual_history=False, physics=None, system=None):
        super().__init__()
        self.system = get_system(system)
        self.N_FEAT = self.system.n_feat
        self.history_len = history_len
        self.residual_history = residual_history
        self.context_dim = latent_dim
        self.hist_norm = Normalizer(self.N_FEAT)
        self.encoder = nn.Sequential(
            nn.Linear(history_len * self.N_FEAT, encoder_hidden), nn.Tanh(),
            nn.Linear(encoder_hidden, encoder_hidden), nn.Tanh(),
            nn.Linear(encoder_hidden, latent_dim),
        )
        self.dyn = DynamicsMLP(hidden_size=hidden_size, num_layers=num_layers,
                               context_dim=latent_dim, physics_prior=physics_prior,
                               physics=physics, system=system)
        self.physics = self.dyn.physics
        # context used before K steps of a flight have been observed: the average latent
        # over the training windows (set by fit_default_context after training)
        self.register_buffer("default_context", torch.zeros(latent_dim))

    @property
    def out_norm(self):
        return self.dyn.out_norm

    def fit_normalizers(self, S, A):
        """Fit from trajectories S (N, T+1, 6), A (N, T, 2).

        The latent is learned, so its slots in the dynamics input normalizer are left at
        mean 0 / std 1 and the encoder learns whatever scale suits it.
        """
        self.hist_norm.fit(history_features(S, A, self.residual_history, self.physics, self.system.name)
                           .reshape(-1, self.N_FEAT))
        flat = lambda z: z.reshape(-1, z.shape[-1])
        X, U, Y = flat(S[:, :-1]), flat(A), flat(S[:, 1:])
        self.dyn.fit_normalizers(X, U, Y, torch.zeros(len(X), self.context_dim))
        self.dyn.in_norm.mean[-self.context_dim:] = 0.0
        self.dyn.in_norm.std[-self.context_dim:] = 1.0

    def make_context(self, hist_states, hist_thrusts, wind=None):
        """Latent context from history (B, K+1, 6) and (B, K, 2). The wind argument is ignored."""
        feats = self.hist_norm.normalize(history_features(hist_states, hist_thrusts, self.residual_history,
                                                          self.physics, self.system.name))
        return self.encoder(feats.flatten(1))

    @torch.no_grad()
    def fit_default_context(self, S, A):
        """Mean latent over every K-step window of trajectories S (N, T+1, 6), A (N, T, 2)."""
        K = self.history_len
        hs = S.unfold(1, K + 1, 1)[:, : A.shape[1] - K + 1].permute(0, 1, 3, 2).reshape(-1, K + 1, S.shape[-1])
        ha = A.unfold(1, K, 1)[:, : A.shape[1] - K + 1].permute(0, 1, 3, 2).reshape(-1, K, A.shape[-1])
        self.default_context.copy_(torch.cat([self.make_context(hs[i : i + 4096], ha[i : i + 4096])
                                              for i in range(0, len(hs), 4096)]).mean(0))

    def forward_normalized(self, states, thrusts, context):
        return self.dyn.forward_normalized(states, thrusts, context)

    def forward(self, states, thrusts, context):
        return self.dyn(states, thrusts, context)


class EnsembleDynamics(nn.Module):
    """Several models trained alike (different seeds); the prediction is their mean and
    their disagreement is the uncertainty.

    Members must share history_len. For history members the context is the members'
    latents concatenated, so predict_flight, rollouts and the API use an ensemble exactly
    like a single model. Members that need the true wind are not supported.
    """

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        lens = {m.history_len for m in members}
        if len(lens) != 1:
            raise ValueError(f"ensemble members need the same history_len, got {sorted(lens)}")
        if any(m.context_dim and not m.history_len for m in members):
            raise ValueError("wind-input models cannot be ensemble members")
        self.history_len = lens.pop()
        self.dims = [m.context_dim for m in members]
        self.context_dim = sum(self.dims)

    @property
    def out_norm(self):
        return self.members[0].out_norm

    @property
    def default_context(self):
        return torch.cat([m.default_context for m in self.members], dim=-1)

    def make_context(self, hist_states, hist_thrusts, wind=None):
        if not self.history_len:
            return None
        return torch.cat([m.make_context(hist_states, hist_thrusts) for m in self.members], dim=-1)

    def member_predictions(self, states, thrusts, context=None):
        """(M, B, 6): every member's next-state prediction."""
        ctxs = (torch.split(context, self.dims, dim=-1) if self.history_len
                else [None] * len(self.members))
        return torch.stack([m(states, thrusts, c) for m, c in zip(self.members, ctxs)])

    def forward(self, states, thrusts, context=None):
        return self.member_predictions(states, thrusts, context).mean(0)

    def predict_with_uncertainty(self, states, thrusts, context=None):
        """Mean prediction (B, 6) and uncertainty (B,): the members' std per state in units
        of the one-step delta std, RMS over states. Same units as the square root of the
        monitor's error score, so the two can be compared."""
        preds = self.member_predictions(states, thrusts, context)
        spread = preds.std(0) / self.out_norm.std
        return preds.mean(0), spread.pow(2).mean(-1).sqrt()


@torch.no_grad()
def predict_flight(model, S, A, with_uncertainty=False):
    """One-step predictions along one observed flight, as a live service would make them.

    S (T+1, 6), A (T, 2) -> (T, 6), where row t predicts S[t+1] from S[t] and A[t]. A history
    model uses the K steps observed before t (S[t-K..t], A[t-K..t-1]) and its default context
    while fewer than K steps exist. The API, the drift monitor and the retrainer all score
    models with this rule, so their numbers agree. with_uncertainty (ensembles only) also
    returns the per-step uncertainty (T,).
    """
    S, A = torch.as_tensor(S, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)
    K, T = model.history_len, A.shape[0]
    ctx = None
    if not K:
        if model.context_dim:
            raise ValueError("wind-input models need the true wind, which a live flight does not give")
    else:
        ctx = model.default_context.expand(T, -1).clone()
        if T > K:
            hs = S.unfold(0, K + 1, 1)[: T - K].permute(0, 2, 1)  # windows S[t-K..t], t = K..T-1
            ha = A.unfold(0, K, 1)[: T - K].permute(0, 2, 1)
            ctx[K:] = model.make_context(hs, ha)
    if with_uncertainty:
        return model.predict_with_uncertainty(S[:-1], A, ctx)
    return model(S[:-1], A, ctx)


def load_weights(model, path):
    """load_state_dict that accepts history models saved before default_context existed."""
    missing, unexpected = model.load_state_dict(torch.load(path, weights_only=True), strict=False)
    if unexpected or any(not k.endswith("default_context") for k in missing):
        raise RuntimeError(f"weights in {path} do not fit the model: missing {missing}, "
                           f"unexpected {unexpected}")
    return model


def build_model(cfg):
    """Build an untrained model from a training config dict (as saved in model/config.json)."""
    if cfg.get("model_type") == "linear":
        return LinearDynamics()
    system = cfg.get("system")
    if cfg.get("model_type") == "physics":
        return PhysicsDynamics(physics=cfg.get("physics"), system=system)
    if cfg.get("model_type") == "ensemble":
        return EnsembleDynamics([build_model(c) for c in cfg["members"]])
    prior = cfg.get("physics_prior", False)
    if cfg.get("history_len", 0) > 0:
        return HistoryDynamics(history_len=cfg["history_len"], latent_dim=cfg["latent_dim"],
                               hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                               physics_prior=prior,
                               residual_history=cfg.get("residual_history", False),
                               physics=cfg.get("physics"), system=system)
    return DynamicsMLP(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                       context_dim=2 if cfg.get("use_wind_input") else 0, physics_prior=prior,
                       physics=cfg.get("physics"), system=system)
