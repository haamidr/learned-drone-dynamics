# Learned Drone Dynamics

Learn the dynamics of a planar (2D) quadrotor with a neural network, and measure how
well it predicts one step ahead and over multi-step rollouts.

State `x = [px, pz, vx, vz, phi, omega]`, input `u = [thrust_left, thrust_right]`.
The ground-truth simulator integrates the equations of motion with RK4 at `dt = 0.05 s`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

## Usage

Run all commands from the project root.

```bash
python -m pytest                # simulator sanity checks (hover, free fall)
python -m src.generate_data     # writes data/nominal.npz
python -m src.train             # trains and logs to MLflow
mlflow ui                       # browse runs at http://127.0.0.1:5000
```

Hyperparameters live in `configs/train.json`.

## Layout

| Path | Purpose |
|---|---|
| `src/simulator.py` | dynamics + RK4 step |
| `src/generate_data.py` | samples states and thrusts, saves `data/nominal.npz` |
| `src/model.py` | MLP and normalization |
| `src/train.py` | training, one-step and rollout error, MLflow logging |
| `tests/test_simulator.py` | hover and free-fall tests |
