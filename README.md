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
python -m pytest                # all tests
python -m src.generate_data     # writes data/nominal.npz
python -m src.train             # trains the MLP, logs to MLflow
python -m src.baseline          # linear least-squares baseline, same evaluation
python -m src.finetune --base-run <run_id> --data <file.npz>   # adapt a trained model
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Use `--run-name` on `train`/`baseline` to label runs in the MLflow UI.

## Data

`generate_data` writes two kinds of samples:

- **uniform**: 50k random states and thrusts across the whole state box, one step each
- **trajectories**: 500 five-second flights under a PD hover controller with thrust
  noise (`src/controller.py`), used as extra one-step samples and for multi-step training

Wind is a constant force in newtons, `(wx, wz)`, added in the simulator. Weight is 4.9 N,
so 1 N sideways is about 20% of it.

```bash
python -m src.generate_data --wind-max 1.0 0.0 --out data/wind_mixed.npz      # random wind per sample/flight
python -m src.generate_data --n 0 --n-traj 20 --wind 0.5 0.0 --seed 7 --out data/wind_0.5_small.npz
```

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
| `use_wind_input` | give the model the wind force as an extra input (needs data with varied wind) |
| `history_len`, `latent_dim` | history model: infer hidden conditions from the last `history_len` steps (see below); 0 disables |
| `multistep_horizon`, `multistep_weight` | extra loss from rolling the model forward on its own predictions; weight 0 disables. 0.01 beat 0, 0.1 and 1.0; at 1.0 it wrecks one-step accuracy |

### History model

With `history_len > 0`, an encoder reads the last K observed steps (speeds, tilt, rotation
rate, thrusts and how they changed) and produces a small latent vector that the dynamics
network uses in place of the wind. The wind is never given; the model has to infer it
from how the drone has been moving. It trains on trajectory windows only (K history steps
+ `multistep_horizon` steps to predict), so it needs a dataset with plenty of flights:

```bash
python -m src.generate_data --n-traj 1000 --wind-max 1.0 0.0 --out data/wind_mixed_1k.npz
python -m src.train --config <config with history_len 10, latent_dim 4> --data data/wind_mixed_1k.npz
```

## Evaluation

Every run logs:

- `val_one_step_mse` on held-out uniform samples
- open-loop rollouts: 50 flights of 100 steps (5 s). The true drone flies under the
  hover controller; the recorded thrusts are replayed to the model, which only sees its
  own predictions. Logged as `rollout_pos_err_{20,50,100}`, per-state
  `rollout_err_<state>_{20,50,100}`, the full `rollout_pos_err_curve`, and a
  `rollouts.png` plot of true vs predicted paths.
- the same rollouts in a constant sideways wind of 0.25, 0.5 and 1.0 N, logged with a
  `wind<force>_` prefix (e.g. `wind0.5_rollout_pos_err_20`) and `rollouts_wind<force>.png`.
  Models with a wind input are told the true wind; history models first observe
  `history_len` steps of flight.

To compare saved models on identical test flights (all get the same 10-step warmup, and
all start predicting from the same states):

```bash
python -m src.compare W0-nominal W2b-wind-input-1k H1-history --warmup 10
```

## Reproducing all experiments

Every experiment is defined in `src/experiments.py` with its config in `configs/experiments/`.
Datasets are regenerated from fixed seeds, so they are identical on any machine, and every
MLflow run records a fingerprint of its data file (`data_sha256`).

```bash
python -m src.experiments list
python -m src.experiments run all --seeds 0 1 2      # ~1 h on a laptop CPU; skips finished runs
python -m src.experiments summary --seeds 0 1 2      # writes results/experiments.md
```

Results over 3 seeds are in [results/experiments.md](results/experiments.md). Main findings
(position error at 1 s, mean ± std):

- Wind breaks the nominal model in proportion to the force: 50 cm at 0.5 N, 100 cm at 1 N.
- Training on mixed wind without telling the model the wind does not help (33 cm at 0.5 N)
  and hurts with no wind (9.3 cm vs 0.11 cm).
- Giving the true wind as input (0.14-0.16 cm) and inferring it from the last 10 steps
  (0.16-0.28 cm) both fix it. The two are statistically tied: their seed ranges overlap at
  every wind and horizon. The history model needs no wind sensor.
- Fine-tuning on 20 windy flights beats training from scratch on them by about 9x at 1 s
  (0.12 vs 1.12 cm) and 11x at 2.5 s (2.5 vs 28.8 cm), consistently across seeds.

## Serving: `/predict` API

Export a trained model from MLflow into a plain folder, then serve it:

```bash
python -m src.export_model W0-nominal          # writes models/current/{model.pt, config.json, meta.json}
uvicorn src.api:app --port 8000                # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json"      -d '{"state": [0, 5, 0.3, -0.2, 0.1, 0.2], "thrusts": [2.3, 2.6]}'
# {"next_state": [...6 values...], "state_names": ["px", ...], "dt": 0.05, "model_run": "W0-nominal"}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `state` (6 numbers), `thrusts` (2); `wind` (2) only for wind-input models. Bad shapes or NaN give HTTP 422 |
| `GET /health` | which model is loaded |
| `POST /reload` | re-read `MODEL_DIR` (used after automatic retraining); keeps the old model if the new one fails to load |

The API serves single-step models only (plain or wind-input); history models need a window of
past steps. `MODEL_DIR` selects the folder (default `models/current`).

### Docker

```bash
python -m src.export_model W0-nominal          # the image bakes in models/current
docker build -t drone-dynamics-api .
docker run -p 8000:8000 drone-dynamics-api
# serve another model without rebuilding:
docker run -p 8000:8000 -v "$PWD/models/current:/app/models/current:ro" drone-dynamics-api
```

The image installs only `requirements-api.txt` plus CPU-only torch (no MLflow).

### Checking a running API

```bash
python -m src.check_api                      # default http://localhost:8000
python -m src.check_api --wind 0.5           # true drone in 0.5 N wind: the nominal model should FAIL
```

Sends 200 realistic states to `/predict`, compares each answer with the simulator, checks that
bad input gets HTTP 422, and reports response times. Prints PASS/FAIL and exits 1 on failure.

## Drift detection and automatic retraining

```bash
python -m src.drift --model-dir models/current [--api-url http://127.0.0.1:8000]
```

Simulates 150 five-second "production" flights with sensor noise. The drone starts nominal,
then over flights 30-80 its mass ramps from 0.5 to 0.6 kg and a sideways wind from 0 to 0.3 N.
At flight 115 conditions return to nominal (payload dropped, wind stops; `--no-revert` to
keep the drift). For each flight the monitor scores the served model's one-step prediction error:

1. **Calibrate**: the first 20 flights set the threshold (mean + 4 std of their scores).
2. **Detect**: 3 flights in a row above the threshold raise an alarm.
3. **Reuse**: every model ever served is kept in a pool. If one of them fits the 3 alarm
   flights (score under the threshold), switch back to it immediately: no data collection,
   no retraining. This is what happens when conditions return to something seen before.
4. **Retrain** (only if no stored model fits): collect 10 fresh flights, fine-tune a copy of the
   model on 8, compare with the current model on the other 2, and promote only if it is better.
5. **Promote**: write the new model atomically to `--out-dir` (default: the model folder) and,
   with `--api-url`, call `/reload` so the API serves it immediately.

Everything goes to one MLflow run (`drift-monitor`, with each retrain as a nested run and a
`drift_monitor.png` plot). The flights are saved as the drifted dataset `data/drift_stream.npz`.
A fixed-condition drifted dataset can also be made with
`python -m src.generate_data --mass 0.6 --wind 0.3 0 --out data/drifted.npz`.

Why a pool instead of mixing old data into retraining ("replay"): the model is not told
which conditions it is in, so trained on both it averages them and is wrong for both.
Measured on the same 8 drifted flights, error at 1 s:

| retraining data | drifted physics | normal physics |
|---|---|---|
| drifted flights only | 0.7 cm | 85 cm |
| drifted + 8 nominal flights (replay) | 66 cm | 19 cm |

With the pool, when conditions revert at flight 115 the original model is back in service at
flight 117. With `--no-pool` the monitor instead spends 10 flights at about 14x the threshold
collecting data, then promotes a retrained nominal model that is 8x less accurate than the
original (0.94 vs 0.11 cm at 1 s), because it learned from only 8 noisy flights.

`--model-dir models/current` replaces the served model on promotion. To restore the nominal
one: `python -m src.export_model W0-nominal`.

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
| `src/finetune.py` | fine-tune a saved model on new data |
| `src/compare.py` | evaluate saved models side by side on identical test flights |
| `src/experiments.py`, `configs/experiments/` | every experiment, reproducible over seeds |
| `results/experiments.md` | multi-seed results table |
| `src/export_model.py` | copy a model from MLflow into a plain folder for serving |
| `src/api.py` | FastAPI `/predict`, `/health`, `/reload` |
| `src/check_api.py` | check a running API against the simulator |
| `src/drift.py` | drift stream, detection, automatic retraining and promotion |
| `Dockerfile`, `requirements-api.txt` | API container |
| `tests/` | simulator, model, training, API and drift tests |
