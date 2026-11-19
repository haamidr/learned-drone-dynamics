"""RL baselines: the benchmark's own PPO and SAC, trained on this evaluation task.

    python -m benchmarks.safe_control_gym.rl --algo ppo --variant nominal      # -> models/scg-rl/ppo-nominal
    python -m benchmarks.safe_control_gym.rl --algo sac --variant randomized

The benchmark's trained policies are for another setup of this task (1 m figure-8, 5 s), so
they are retrained here with the benchmark's PPO/SAC code and hyperparameters
(examples/rl/config_overrides/quadrotor_2D/{ppo,sac}_quadrotor_2D.yaml) on the evaluation
task itself (0.75 m, 6 s, the same random starts), in two variants:
- nominal: the 27 g drone, no force, as the benchmark's other controllers know it;
- randomized: each episode a random mass (22-32 g) and side force (|f| <= 0.06 N), the ranges
  the adaptive hybrid was trained on (domain randomization, the RL counterpart of adaptation).

The interface is the benchmark's RL setup (its rl_reward, exponential, weights from its
quadrotor_2D_track.yaml; the observation is the state plus the next reference point; actions
in [-1, 1] scale thrust around hover), with two changes:
- hover is the nominal drone's: the benchmark scales by the true mass, which would tell the
  policy the mass that the other controllers have to do without;
- the range is +-50% of hover, not +-10%: around the nominal hover, +-10% cannot even hold a
  15% heavier drone in the air (a first run scored 48-94 cm there), and the figure-8 alone
  needs about +-20%. +-50% covers the heaviest training mass and stays in the motor limits.
"""
import argparse
import json
import random
import shutil
import tempfile
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from safe_control_gym.controllers.base_controller import BaseController

from benchmarks.safe_control_gym.common import EXAMPLES, NOMINAL_MASS, env_func

RL_CONFIGS = EXAMPLES / "rl/config_overrides/quadrotor_2D"
HOVER = NOMINAL_MASS * 9.8 / 2
ACT_SCALE = 0.5  # +-50% of nominal hover (the benchmark uses 0.1 of the true hover, see above)
REW_STATE = np.array([1, 0.01, 1, 0.01, 0.01, 0.01])  # the benchmark's RL reward weights
REW_ACT = 0.01
MASS_RANGE, FORCE_RANGE = (0.022, 0.032), (-0.06, 0.06)  # as benchmarks.safe_control_gym.collect


def rl_obs(state, x_goal, steps):
    """State plus the next reference point, as the benchmark's obs_goal_horizon=1."""
    return np.concatenate([state, x_goal[min(steps + 1, len(x_goal) - 1)]]).astype(np.float32)


def to_thrust(action, lo, hi):
    return np.clip((1 + ACT_SCALE * np.asarray(action, dtype=np.float64)) * HOVER, lo, hi)


class TrackingEnv(gym.Env):
    """The evaluation task for RL training: a fresh benchmark env every episode."""

    def __init__(self, randomize=False, seed=None, **_):
        self.randomize, self.rng, self.env = randomize, np.random.default_rng(seed), None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, seed=None, options=None):
        if self.env is not None:
            self.env.close()
        mass, fx = None, 0.0
        if self.randomize:
            mass, fx = self.rng.uniform(*MASS_RANGE), self.rng.uniform(*FORCE_RANGE)
        self.env = env_func(fx=fx, mass=mass, seed=int(self.rng.integers(2**31)))()
        self.lo, self.hi = self.env.physical_action_bounds
        obs, info = self.env.reset()
        self.t = 0
        return rl_obs(obs, self.env.X_GOAL, 0), info

    def step(self, action):
        u = to_thrust(action, self.lo, self.hi)
        obs, _, done, info = self.env.step(u)
        self.t += 1
        err = obs - self.env.X_GOAL[min(self.t, len(self.env.X_GOAL) - 1)]
        rew = float(np.exp(-(np.sum(REW_STATE * err ** 2) + REW_ACT * np.sum((u - HOVER) ** 2))))
        return rl_obs(obs, self.env.X_GOAL, self.t), rew, done, info

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def algo_config(algo):
    """The algorithm's defaults with the benchmark's 2D-quadrotor overrides, as its ConfigFactory."""
    import safe_control_gym
    base = Path(safe_control_gym.__file__).parent / "controllers" / algo / f"{algo}.yaml"
    return {**yaml.safe_load(base.read_text()),
            **yaml.safe_load((RL_CONFIGS / f"{algo}_quadrotor_2D.yaml").read_text())["algo_config"]}


class RLPolicy(BaseController):
    """A trained policy as a controller on the evaluation env (same env as every controller)."""

    def __init__(self, env_func, model_dir, **kwargs):
        from safe_control_gym.utils.registration import make
        super().__init__(env_func, **kwargs)
        meta = json.loads((Path(model_dir) / "meta.json").read_text())
        ref_env = env_func()
        self.x_goal, (self.lo, self.hi) = ref_env.X_GOAL, ref_env.physical_action_bounds
        ref_env.close()
        self.tmp = tempfile.mkdtemp()
        self.agent = make(meta["algo"], partial(TrackingEnv), training=False, output_dir=self.tmp,
                          **algo_config(meta["algo"]))
        best = Path(model_dir) / "model_best.pt"  # best on the training-time evaluation episodes
        self.agent.load(str(best if best.exists() else Path(model_dir) / "model_latest.pt"))
        self.reset()

    def reset(self):
        self.t = 0

    def reset_before_run(self, obs=None, info=None, env=None):
        self.reset()

    def select_action(self, obs, info=None):
        a = self.agent.select_action(rl_obs(obs, self.x_goal, self.t), info)
        self.t += 1
        return to_thrust(a, self.lo, self.hi)

    def close(self):
        self.agent.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


def main():
    from safe_control_gym.utils.registration import make
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--algo", choices=["ppo", "sac"], required=True)
    p.add_argument("--variant", choices=["nominal", "randomized"], required=True)
    p.add_argument("--seed", type=int, default=2)  # the benchmark's training script uses seed 2
    p.add_argument("--steps", type=int, default=None, help="default: the benchmark's max_env_steps")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = Path(args.out or f"models/scg-rl/{args.algo}-{args.variant}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    torch.set_num_threads(1)  # small networks: one thread is fastest, and trainings run side by side
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = algo_config(args.algo)
    if args.steps:
        cfg["max_env_steps"] = args.steps
    ctrl = make(args.algo, partial(TrackingEnv, randomize=args.variant == "randomized"), training=True,
                checkpoint_path=str(out / "model_latest.pt"), output_dir=str(out), seed=args.seed, **cfg)
    ctrl.reset()
    ctrl.learn()
    ctrl.close()
    (out / "meta.json").write_text(json.dumps({"algo": args.algo, "variant": args.variant,
                                               "seed": args.seed, "algo_config": cfg}, indent=1))
    print(f"trained {args.algo} ({args.variant}) -> {out}")


if __name__ == "__main__":
    main()
