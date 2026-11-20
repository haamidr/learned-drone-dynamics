"""Animate one benchmark episode: our controller and the benchmark's MPC on the figure-8.

    python -m benchmarks.safe_control_gym.animate              # -> results/figure8.gif

Both fly the same episode of the results table (same seed, so the same random start) under
the same side force, scored by the benchmark: the RMSE shown is the one its BaseExperiment
reports for this episode. Default: seed 0 of the 0.08 N column (outside our training range).
The drones are drawn 3x their size so their tilt is visible; the bright trail is the last second.
"""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.safe_control_gym.common import env_func, to_ours

CONTROLLERS = [  # (name in run.py, label, colour)
    ("MPC (nonlinear)", "benchmark's nonlinear MPC", "#d1495b"),
    ("Ours: iLQR-MPC, adaptive hybrid", "ours: adaptive hybrid + iLQR (C++)", "#2e86ab"),
]


def fly(name, fx, seed, model_dir):
    """One episode: true states in our convention (T+1, 6), the benchmark's RMSE, failed?"""
    from safe_control_gym.experiments.base_experiment import BaseExperiment

    from benchmarks.safe_control_gym.run import make_controller
    f = env_func(fx=fx)
    env, ctrl = f(), make_controller(name, f, model_dir)
    data, metrics = BaseExperiment(env=env, ctrl=ctrl).run_evaluation(n_episodes=1, seeds=[seed], verbose=False)
    steps = int(env.CTRL_FREQ * env.EPISODE_LEN_SEC)
    ref, dt = to_ours(env.X_GOAL), 1 / env.CTRL_FREQ
    ctrl.close()
    env.close()
    states = to_ours(np.asarray(data["state"][0]))
    return states, ref, dt, float(np.atleast_1d(metrics["rmse"])[0]), len(data["action"][0]) < steps


def animate(runs, ref, dt, fx, seed, out, every=2, scale=3.0, recent=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    arm = 0.028 * np.sqrt(2) * scale  # the Crazyflie's half-width, drawn larger
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=80)
    ax.plot(ref[:, 0], ref[:, 1], color="0.6", lw=1.5, ls="--", label="reference")
    pts = np.concatenate([ref[:, :2]] + [s[:, :2] for s, *_ in runs])
    lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", xlabel="x (m)", ylabel="z (m)")
    ax.grid(alpha=0.3)
    ax.annotate("", xy=(lo[0] + 0.30, hi[1] - 0.07), xytext=(lo[0] + 0.05, hi[1] - 0.07),
                arrowprops=dict(arrowstyle="->", lw=2, color="0.3"))
    ax.text(lo[0] + 0.33, hi[1] - 0.07, f"side force {fx:g} N ({fx / 0.265:.0%} of weight)",
            va="center", fontsize=9, color="0.3")
    target, = ax.plot([], [], "o", color="0.4", ms=5)
    artists = []
    for (states, label, colour, rmse, failed) in runs:
        path, = ax.plot([], [], color=colour, lw=1, alpha=0.25)   # the whole flight so far
        trail, = ax.plot([], [], color=colour, lw=2.2, alpha=0.9)  # the last `recent` seconds
        body, = ax.plot([], [], color=colour, lw=4, solid_capstyle="round")
        tag = " (left the flight area)" if failed else ""
        ax.plot([], [], color=colour, lw=3, label=f"{label}: RMSE {rmse * 100:.1f} cm{tag}")
        artists.append((states, path, trail, body))
    ax.legend(loc="lower center", fontsize=8.5, framealpha=0.9, bbox_to_anchor=(0.5, 1.0))
    clock = ax.text(0.98, 0.02, "", transform=ax.transAxes, ha="right", fontsize=9, color="0.3")
    fig.text(0.5, 0.005, f"safe-control-gym 2D quadrotor, figure-8 tracking, seed {seed} (same start for both); "
             f"drones drawn {scale:g}x; bright: last {recent:g} s", ha="center", fontsize=7, color="0.45")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    n = max(len(s) for s, *_ in artists)
    w = int(round(recent / dt))

    def frame(i):
        k = min(i * every, n - 1)
        target.set_data([ref[min(k, len(ref) - 1), 0]], [ref[min(k, len(ref) - 1), 1]])
        for states, path, trail, body in artists:
            j = min(k, len(states) - 1)  # a failed episode stops where the drone left
            path.set_data(states[: j + 1, 0], states[: j + 1, 1])
            trail.set_data(states[max(0, j - w): j + 1, 0], states[max(0, j - w): j + 1, 1])
            px, pz, phi = states[j, 0], states[j, 1], states[j, 4]
            dx, dz = arm * np.cos(phi), arm * np.sin(phi)
            body.set_data([px - dx, px + dx], [pz - dz, pz + dz])
        clock.set_text(f"t = {k * dt:.1f} s")
        return []

    frames = (n - 1) // every + 1
    anim = FuncAnimation(fig, frame, frames=frames + 15)  # hold the last frame briefly
    anim.save(out, writer=PillowWriter(fps=round(1 / (dt * every))))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--fx", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-dir", default="models/scg-hybrid")
    p.add_argument("--out", default="results/figure8.gif")
    args = p.parse_args()
    runs, ref, dt = [], None, None
    for name, label, colour in CONTROLLERS:
        states, ref, dt, rmse, failed = fly(name, args.fx, args.seed, args.model_dir)
        runs.append((states, label, colour, rmse, failed))
        print(f"{label}: RMSE {rmse * 100:.1f} cm{' (failed)' if failed else ''}")
    animate(runs, ref, dt, args.fx, args.seed, args.out)
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
