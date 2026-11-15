# Learned Drone Dynamics

Learn the dynamics of a planar (2D) quadrotor with a neural network, and measure how
well it predicts one step ahead and over multi-step rollouts.

State `x = [px, pz, vx, vz, phi, omega]`, input `u = [thrust_left, thrust_right]`.
The ground-truth simulator integrates the equations of motion with RK4 at `dt = 0.05 s`.
All physical constants live in `src/simulator.py`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

## Usage

Run all commands from the project root.

```bash
python -m pytest                # simulator, model and training tests
python -m src.generate_data     # writes data/nominal.npz
python -m src.train             # trains the MLP, logs to MLflow
python -m src.baseline          # linear least-squares baseline, same evaluation
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Use `--run-name` on `train`/`baseline` to label runs in the MLflow UI.

## Data

`generate_data` writes two kinds of samples:

- **uniform**: 50k random states and thrusts across the whole state box, one step each
- **trajectories**: 500 five-second flights under a PD hover controller with thrust
  noise (`src/controller.py`), used as extra one-step samples and for multi-step training

## Model and training

The MLP predicts the one-step state change from `[vx, vz, phi, omega, u]`. Position is
left out because the physics does not depend on it, which makes the model exactly
translation-invariant.

Config (`configs/train.json`):

| Key | Meaning |
|---|---|
| `hidden_size`, `num_layers` | MLP size |
| `learning_rate`, `epochs`, `batch_size` | Adam with cosine learning-rate decay |
| `use_trajectories` | add trajectory transitions to the one-step training set |
| `multistep_horizon`, `multistep_weight` | extra loss from rolling the model forward on its own predictions; weight 0 disables. 0.01 beat 0, 0.1 and 1.0; at 1.0 it wrecks one-step accuracy |

## Evaluation

Every run logs:

- `val_one_step_mse` on held-out uniform samples
- open-loop rollouts: 50 flights of 100 steps (5 s). The true drone flies under the
  hover controller; the recorded thrusts are replayed to the model, which only sees its
  own predictions. Logged as `rollout_pos_err_{20,50,100}`, per-state
  `rollout_err_<state>_{20,50,100}`, the full `rollout_pos_err_curve`, and a
  `rollouts.png` plot of true vs predicted paths.

## Layout

| Path | Purpose |
|---|---|
| `src/simulator.py` | physical constants, dynamics, RK4 step |
| `src/controller.py` | PD hover controller and `fly()` helper |
| `src/generate_data.py` | uniform samples + controller trajectories → `data/nominal.npz` |
| `src/model.py` | MLP, normalization, linear baseline |
| `src/train.py` | training (one-step + multi-step loss) and MLflow logging |
| `src/evaluate.py` | one-step and rollout metrics, plots |
| `src/baseline.py` | linear baseline run |
| `tests/` | simulator, model and training tests |
