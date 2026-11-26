# Learned Drone Dynamics

[![CI](https://github.com/haamidr/learned-drone-dynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/haamidr/learned-drone-dynamics/actions/workflows/ci.yml)

A neural dynamics model of a quadrotor that infers its unknown mass and wind from the last
half-second of flight, used inside model-predictive control (iLQR, and a sampling MPC),
and run as a monitored,
retrained service. Planar (2D) quadrotor, in simulation.

**Key results**

- **External benchmark** ([safe-control-gym](#external-benchmark-safe-control-gym), 2D
  quadrotor figure-8 tracking): under side force it is the best controller. Its tracking
  error is 26-39% lower than the benchmark's nonlinear MPC (16.5 vs 22.3 cm; 18.2 vs 29.9 cm
  at a force outside its training range) and 26-32% lower than the best of the benchmark's
  PPO and SAC retrained on the task, with no failed episodes. In still air it is level with
  the MPC. **In 3D** ([12 states, 4 rotors](#external-benchmark-in-3d-safe-control-gym-3d-quadrotor)) the same
  holds: 23-38% better than the nonlinear MPC under wind, level without.
- **Real time, in C++**: the iLQR planner (box-constrained, analytic Jacobians, closed-form QP,
  the network included; Eigen + pybind11) plans each 20 ms control step in 0.82-0.87 ms median on
  one CPU thread, 7-8x faster than its Python + ONNX version, with the same tracking.
- **Adaptive control** ([MPC](#control-model-predictive-control-with-the-learned-models)):
  with unknown mass and wind, MPC on the learned model holds the drone 1.3-1.9 cm from the
  target, as close as an oracle that knows the true dynamics (1.2-1.5 cm). MPC on the
  physics alone misses by 25-38 cm, a tuned PID by 8-12 cm.
- **Prediction**: 0.6 cm position error 1 s ahead in 0-1 N of wind (1.1 cm with a heavier
  drone), against 48-96 cm for the physics prior in the same conditions
  ([model card](docs/model_card.md)).
- **Engineering**: 139 Python tests and 27 C++ unit tests (GoogleTest, run under
  AddressSanitizer and UBSan in CI); CI that trains, builds and checks the Docker image; ONNX serving
  without torch; MLflow model registry; drift detection with automatic retraining;
  Prometheus, Alertmanager and Grafana; a DVC pipeline; a [model card](docs/model_card.md).

![Our controller and the benchmark's MPC tracking the figure-8 under a side force](results/figure8.gif)

*One episode of the benchmark table under a 0.08 N side force (30% of the drone's weight, more than
in training): our controller in blue, the benchmark's nonlinear MPC in red. Seed 0 was fixed in
advance, not picked. It is one of our weaker episodes (25.8 cm against our mean of 18.2 cm).*

![MPC distance to target](results/mpc.png)

What did not work is reported too: the network's own Jacobians were too noisy for iLQR (the
planner linearises with the physics prior instead), an uncertainty penalty in MPC made
control worse, and updrafts, absent from training, are a blind spot that the ensemble's
uncertainty does not reveal.

**Contents.** The model: [data](#data), [model and training](#model-and-training),
[evaluation](#evaluation). Control: [MPC](#control-model-predictive-control-with-the-learned-models),
[external benchmark](#external-benchmark-safe-control-gym), [in 3D](#external-benchmark-in-3d-safe-control-gym-3d-quadrotor). Operations:
[serving](#serving-predict-api), [ensemble and uncertainty](#ensemble-and-uncertainty),
[drift and retraining](#drift-detection-and-automatic-retraining),
[dashboards and alerts](#dashboards-and-alerts-prometheus-alertmanager-and-grafana),
[CI](#continuous-integration). There is also a [docs site](#docs-site) built from this README.

**Conventions.** State `x = [px, pz, vx, vz, phi, omega]`, input
`u = [thrust_left, thrust_right]`. The ground-truth simulator integrates the equations of
motion with RK4 at `dt = 0.05 s`; all physical constants live in `src/simulator.py`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate     # Linux, macOS (Windows: .venv\Scripts\activate)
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
| `physics_prior` | hybrid model: physics step + learned residual (see below) |
| `residual_history` | hybrid history model: the encoder sees what the physics got wrong instead of raw state changes |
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

The same model can infer the mass too, if the data varies it. The `adaptive` experiment
trains on 2000 flights with random mass and wind and with sensor noise on every observation
(as in live traffic):

```bash
python -m src.generate_data --n 0 --n-traj 2000 --mass-range 0.4 0.7 --wind-max 1.0 0.0     --sensor-noise --seed 3 --out data/mass_wind_noisy.npz
python -m src.train --config configs/experiments/history.json --data data/mass_wind_noisy.npz
```

Before K steps of a flight have been seen, the model uses a *default context*: the average
latent over the training windows. `src.model.predict_flight` is the one rule for this,
shared by the API, the drift monitor and the retrainer, so they all score a model the same way.

### Hybrid model: physics + learned residual

With `physics_prior: true` the network no longer predicts the whole step. A simplified
physics model does (`src.model.physics_step`: one explicit Euler step with the nominal
0.5 kg and no wind), and the network adds a correction for what it misses: integration
error, extra mass, wind. The prior is deliberately not the simulator (RK4, true mass and
wind); it stands for the rough first-principles model one would write down, and on its own
it is 1.5 cm off at 1 s in still air and ~90 cm off in wind. Losses and monitoring scores
stay in units of the whole one-step change, so hybrid and plain models are scored alike,
and the API, monitor and retrainer serve hybrids unchanged.

With `residual_history: true` the history encoder also leans on the physics: instead of how
the state changed, it sees how far each observed step was from the physics prediction.
Thrust-driven motion is removed, and wind or extra mass shows up directly as a steady
offset.

```bash
python -m src.experiments run hybrid hybrid-residual --seeds 0 1 2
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
python -m src.compare nominal-s0 wind-input-s0 history-s0 --warmup 10
```

## Reproducing all experiments

Every experiment is defined in `src/experiments.py` with its config in `configs/experiments/`.
Datasets are regenerated from fixed seeds, so they are identical on any machine, and every
MLflow run records a fingerprint of its data file (`data_sha256`).

```bash
python -m src.experiments list
python -m src.experiments run all --seeds 0 1 2      # ~3 h on a laptop CPU; skips finished runs
python -m src.experiments summary --seeds 0 1 2      # writes results/experiments.md
```

Results over 3 seeds are in [results/experiments.md](results/experiments.md). They are
measured on their own test flights (seed 2027). The rollouts every training run logs (seed
123) were used for design choices such as `multistep_weight`, so they serve as validation
only. Main findings (position error at 1 s, mean ± std):

- Wind breaks the nominal model in proportion to the force: 50 cm at 0.5 N, 100 cm at 1 N.
- Training on mixed wind without telling the model the wind does not help (31 cm at 0.5 N)
  and hurts with no wind (10 cm vs 0.12 cm).
- Giving the true wind as input (0.14-0.15 cm) and inferring it from the last 10 steps
  (0.15-0.30 cm) both fix it. The two are indistinguishable at n = 3 seeds (their per-seed
  ranges overlap or touch at every wind and horizon). The history model needs no wind sensor.
- Neither knows about mass: at the drift stream's end state (0.6 kg, 0.3 N) both are off by
  ~90 cm. The **adaptive** model (history model trained with random mass 0.4-0.7 kg as well
  as wind, on noisy observations) gets 1.3 cm there. Its price is accuracy in nominal
  conditions: 0.8 cm vs 0.12 cm. A plain MLP trained on the same varied data
  (`mixed-mass-wind`) averages the conditions and is poor everywhere (14-67 cm).
- Fine-tuning on 20 windy flights beats training from scratch on them by about 9x at 1 s
  (0.12 vs 1.12 cm) and 11x at 2.5 s (2.5 vs 27.6 cm), on every seed.
- Harder test conditions: with start states and thrust noise as wide
  as in training, the nominal model stays good (0.19 cm); at 1.5 N, stronger than any
  training wind, wind-input and history models degrade but do not break (0.9 and 2.8 cm,
  against 150 cm for the nominal model).
- **Physics + learned residual** (`hybrid-residual`, same data as `adaptive`) is better
  than `adaptive` everywhere inside the training range, and steadier across seeds: 0.60 vs
  0.81 cm with no wind, 0.61 vs 0.89 cm at 1 N, 1.10 vs 1.33 cm at 0.6 kg / 0.3 N. It
  narrows but does not close the gap to the nominal specialist in still air (0.12 cm).
  The simplified physics alone gets 1.5 cm there, so the network does add accuracy.
- The hope that physics would help **outside** the training range did not come true. At
  1.5 N, `adaptive` is best (3.7 cm at 1 s), then `hybrid-residual` (5.6), then `hybrid`
  without the residual history features (7.4). The prior has no wind in it, so a wind
  stronger than any in training still has to come from the network. In the hybrid that
  correction is the bulk of what the network outputs, and 1.5 N lies further outside its
  training range there than in the adaptive model, where wind is a small part of the
  whole step (a likely explanation, not tested). Feeding the encoder the physics residuals
  recovered about half of the loss at 1 s.

## Pipeline: DVC

The shipped model (hybrid-residual, seed 0) is also a [DVC](https://dvc.org) pipeline,
`dvc.yaml`: **data** (the 2000 mass-and-wind flights) → **train** (and export to
`models/dvc/hybrid-residual`) → **evaluate** (`src/score.py`: test-flight error per
condition and horizon, `results/metrics.json`). `dvc.lock` records the hash of every input,
config value and output of the last run, so it is checked in with the code that made it.

```bash
pip install -r requirements-dvc.txt
dvc repro               # runs only the stages whose code, config or inputs changed
dvc status              # what is out of date, and why
dvc metrics show        # results/metrics.json
dvc exp run -S 'configs/experiments/hybrid_residual.json:epochs=40'   # try a change
dvc metrics diff        # against the committed metrics
```

Run with nothing cached, the full pipeline took 12 min on a laptop CPU. It reproduced the data
bit for bit (same hash as the file `src.experiments` generated) and the seed-0 run of
`results/experiments.md` exactly: all 12 numbers (6 conditions, 1 s and 2.5 s) match to the
hundredth of a cm. A second `dvc repro` skips all three stages.

DVC keeps its cache in `.dvc/cache` (gitignored). There is no remote configured; to share
data and models, add one (`dvc remote add -d storage s3://...`, or any path) and `dvc push`.
`tests/test_pipeline.py` checks that the data stage uses the same arguments as
`src.experiments`, that the stages chain, and the scorer.

## Control: model-predictive control with the learned models

Does a better model fly better? `src.mpc` flies the drone from hover at (0, 5) m to
(1, 5.5) m and holds it there for 5 s, with noisy sensors and the true mass and wind unknown to
every controller except the oracle. The planner is the same for every model: the
cross-entropy method over 0.75 s of thrusts (200 samples, 4 iterations), replanned every step,
thrusts within the hover controller's limits. History models plan with the context of the
last 10 observed steps.

```bash
python -m src.mpc                 # ~40 min -> results/mpc.md, results/mpc.png
```

Hold error, RMS distance to the target over the last 2 s, cm, mean of 5 episodes
(full table with settle times in [results/mpc.md](results/mpc.md)):

| controller | nominal | 1 N | 0.65 kg | 0.6 kg + 0.8 N | 1.5 N (outside) | 2 N (outside) |
|---|---|---|---|---|---|---|
| PD (tuned) | 3.7 | 45.2 | 73.0 | 57.0 | 67.9 | 90.1 |
| PID (tuned) | 6.1 | 10.2 | 11.9 (2 of 5 crashed) | 7.9 | 16.7 | 36.5 |
| MPC + physics prior | 0.9 | 38.2 | 24.9 | 32.5 | 56.9 | 75.1 |
| MPC + plain MLP (same data as the hybrid) | 4.2 | 95.3 | all crashed | all crashed | 104.7 | 117.9 (4 crashed) |
| **MPC + adaptive hybrid** | 1.3 | **1.4** | **1.9** | **1.8** | **2.6** | **8.9** |
| MPC + ensemble + uncertainty penalty | 1.0 | 1.3 | 4.8 | 2.9 | 4.7 | 13.4 |
| MPC + true model (oracle) | 1.4 | 1.3 | 1.5 | 1.2 | 1.4 | 1.4 |

![MPC distance to target](results/mpc.png)

- **The adaptive hybrid is what makes MPC work.** It holds within 2 cm of the target in every
  condition inside its training range, as close as the oracle, and settles in 1.5-1.9 s
  where the tuned PID needs 3.5-4 s. Outside the range it degrades gracefully (2.6 cm at
  1.5 N, 8.9 cm at 2 N) instead of failing.
- **A model that does not adapt is worse than none.** With the physics prior (nominal mass,
  no wind) MPC is the best controller in still air (0.9 cm) but holds 25-75 cm off target under
  any disturbance: unlike the PID it has no integral action. The plain MLP, trained on
  the same mixed data as the hybrid but without history, averages the conditions it saw. The
  planner then exploits its errors: it crashed in all 5 episodes at 0.65 kg and drifted away
  late in the wind runs (the red curves).
- **The uncertainty penalty hurt.** Penalizing member disagreement (weight 50) keeps the
  plan in familiar states rather than on the target, so the ensemble held worse than a
  single hybrid where it was unsure. Without the penalty (same episodes, `--unc-weight 0`)
  it matches the hybrid: 1.8 cm at 0.65 kg, 2.7 cm at 1.5 N, 9.0 cm at 2 N. The averaging
  helps no more than in the one-step accuracy tables, at 5x the planning cost.
- **Classical baselines were tuned, not strawmen.** A grid search over position and tilt gains,
  integral gain and tilt limit, on other seeds and over every condition, gives the PD and PID.
  The PID's integral removes steady wind and mass offsets, but needs 3.5-5 s and crashed twice
  at 0.65 kg.
- **Two pitfalls in the setup.** First, a cost on tilt or on thrust away from hover makes even
  the oracle hold off target, because holding against wind or a heavier drone needs both; the
  cost has neither, only smooth thrusts and a soft tilt limit. Second, a wide sampling spread
  piles samples onto the thrust limits and biased the oracle 7 cm high at 0.65 kg; the
  spread is 0.08 x hover thrust. No case heavier than the training range: 0.75 kg already needs
  98% of the maximum thrust to hover.
- **Not real time.** Planning takes 0.1-0.4 s per 0.05 s step in PyTorch (the ensemble 5x
  more). This compares models; a flight controller would need a compiled model (the ONNX
  export runs the ensemble 6x faster), fewer samples, or a learned policy.

## External benchmark: safe-control-gym

The results above come from this repo's own simulator. To check them on someone else's,
[`benchmarks/safe_control_gym/`](benchmarks/safe_control_gym/) runs the adaptive hybrid on the
2D quadrotor figure-8 tracking task of
[safe-control-gym](https://github.com/learnsyslab/safe-control-gym) (pinned commit, PyBullet at
1000 Hz, a 27 g Crazyflie). It competes against the benchmark's own controllers with their own
configs, and against its PPO and SAC retrained on this task, all scored by its own
`BaseExperiment`. The benchmark is Linux-only, so it runs in a container:

```bash
docker build -t scg-bench benchmarks/safe_control_gym
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.collect  # 600 episodes, ~5 min
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.train    # ~15 min
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.rl --algo ppo --variant nominal  # x4: ppo/sac, nominal/randomized; ~40 min (PPO), ~2 h (SAC)
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.run      # ~15 min
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.animate  # results/figure8.gif
```

The model is `configs/experiments/hybrid_residual.json` unchanged, with the Crazyflie's nominal
constants for its physics prior (`"physics"` in the config). It is trained on 600 episodes of
the benchmark's simulator flown by its PID, with random mass, side force and reference, and
never told the mass or the force. Our planner is box-constrained iLQR with the benchmark MPC's
cost and horizon, in C++, real time on one CPU thread.

Position RMSE, cm, 10 episodes per cell (same starts for every controller), mean over episodes
that did not leave the flight area; full table and notes in
[results/safe_control_gym.md](results/safe_control_gym.md):

| controller | nominal | wind 0.05 N | mass +15% | mass +15%, wind 0.03 N | wind 0.08 N (outside training) |
|---|---|---|---|---|---|
| PID (benchmark) | 13.8 | 13.5 (5 of 10 failed) | 14.5 | 14.5 (3 failed) | all 10 failed |
| LQR (benchmark) | 20.5 | 45.9 | 21.3 | 30.1 | 68.6 |
| Linear MPC (benchmark) | 8.6 (3 failed) | 25.6 (3 failed) | 9.6 (2 failed) | 16.0 (2 failed) | 39.0 (4 failed) |
| MPC, nonlinear (benchmark) | **12.9** | 22.3 | **13.2** | **16.6** | 29.9 |
| PPO, nominal | 13.7 | 25.0 | 19.9 | 23.6 | 35.2 |
| PPO, randomized mass and force | 19.1 | 22.2 | 23.3 | 24.5 | 26.6 |
| SAC, nominal | 22.4 | 31.6 | 27.1 | 29.9 | 43.9 |
| SAC, randomized mass and force | 29.3 | 33.3 | 30.9 | 32.3 | 39.3 |
| ours, physics only | 13.9 | 24.7 | 14.2 | 18.2 | 33.5 |
| **ours, adaptive hybrid** | 14.4 | **16.5** | 15.0 | 17.0 | **18.2** |

- **Under wind the adaptive hybrid is the best controller in the benchmark.** It is 26% better than
  the benchmark's nonlinear MPC at 0.05 N, and 39% better at 0.08 N, a force outside its training
  range. It also beats the best RL policy (PPO trained on random mass and force) by 26% and 32%.
  It never fails, where the PID fails 3 to 10 of the 10 episodes in each windy condition. With the same
  planner on the nominal physics, it tracks no better than the benchmark's MPC; the
  learned model makes the difference.
- **Without wind it is level with the benchmark's MPC, not better** (1-2 cm behind, well within
  the spread of the random starts). The MPC's model is exact there, and a 15% heavier drone
  barely matters to it.
- **Lower averages for Linear MPC and PID come with failed episodes.** They fail the hardest starts,
  which leaves the easier ones in their average.
- **RL: domain randomization trades still-air accuracy for robustness.** The benchmark's PPO and SAC
  (its code and hyperparameters) are retrained on this task, once on the nominal drone and
  once with random mass and force each episode, the same ranges as our model's data. PPO on the
  nominal drone matches the MPC in still air; randomized, it is 24% better than nominal PPO at
  0.08 N but worse without wind. SAC with the benchmark's settings (200k steps) is behind PPO
  everywhere. One change to the benchmark's RL setup: actions scale thrust ±50% around the
  *nominal* hover. The benchmark scales by the true mass, which would tell the policy the mass.
  Its ±10% around the nominal hover cannot hold a 15% heavier drone up (a first run scored
  48-94 cm there).
- **Planning used the prior's derivatives.** The learned model predicts 0.4 s ahead 6-13x more
  accurately than the prior on held-out episodes. But iLQR planned on its own Jacobians tracked
  worse than physics only: a network's derivatives are noisy even where its values are right.
  So the model predicts the plan and the prior supplies the derivatives. Tuned on nominal
  conditions only (seeds 100-102); the table is seeds 0-9.
- **Real time, in C++.** The planner runs in C++ ([`ilqr_cpp/`](ilqr_cpp/): Eigen, exposed to
  Python with pybind11). That covers the whole control step: the context encoder, the model's
  network, the backward pass with closed-form prior Jacobians and a closed-form 2-thrust box QP,
  and the line search. With the hybrid it plans each 20 ms step in 0.82-0.87 ms (median; 99th
  percentile 1.3-1.8 ms) on one CPU thread, physics only in 0.13 ms. The first version,
  NumPy for iLQR and the model's forward pass compiled to one ONNX graph, took 6.4-6.6 ms in the
  same run: the port is 7-8x faster with the hybrid and 36-41x with physics only. Plain
  PyTorch took 30-40 ms. The two planners track the same: run side by side on the 100 episodes,
  mean RMSE per condition agrees within 0.02 cm (single episodes within 1.35 cm, float rounding
  grown over 300 closed-loop steps). Tests check the C++ model, context encoder and whole plans
  against the Python reference (`src/ilqr.py`) to float precision; CI builds the module and
  runs them.
- **C++ unit tests, no Python.** The planner is header only ([`ilqr_cpp/ilqr.hpp`](ilqr_cpp/ilqr.hpp);
  the bindings are `ilqr.cpp`), and [`ilqr_cpp/tests/`](ilqr_cpp/tests/test_ilqr.cpp) tests it on
  its own with GoogleTest, for both systems: Jacobians against finite differences (and the
  hand-derived 2D one against AutoDiff), the box QPs against their KKT conditions on 500 random
  problems each, hover as a fixed point of the dynamics and of the planner, iLQR never raising
  the cost from one iteration to the next, the folded-context network against the plain one, the
  history-feature layout, shape checks, and a 10 s receding-horizon loop on the physics model.
  CI builds them with GCC (Release) and Clang (Debug, AddressSanitizer + UBSan), warnings as
  errors.

```bash
docker run --rm -v "$PWD:/work" -w /work/ilqr_cpp scg-bench python setup.py build_ext --inplace  # once

# C++ unit tests (Eigen, CMake; GoogleTest from the system or downloaded)
cmake -S ilqr_cpp -B ilqr_cpp/build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build ilqr_cpp/build/cmake -j && ctest --test-dir ilqr_cpp/build/cmake --output-on-failure
```

## External benchmark in 3D: safe-control-gym 3D quadrotor

The same comparison on the benchmark's **3D** quadrotor
([`benchmarks/safe_control_gym_3d/`](benchmarks/safe_control_gym_3d/)): 12 states (position,
velocity, Z-Y-X Euler angles, body rates), four rotor thrusts, and the official 3D tracking task,
a 0.75 m figure-8 tilted out of the x-z plane with random starts in every axis and attitude.
Forces are now horizontal in any direction; a force along y pushes partly across the tilted
figure-8.

```bash
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym_3d.collect  # 800 episodes, ~7 min
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym_3d.train    # ~15 min
docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym_3d.run      # ~15 min
```

Position RMSE, cm, 10 episodes per cell, same starts for every controller
([results/safe_control_gym_3d.md](results/safe_control_gym_3d.md)):

| controller | nominal | wind 0.05 N, x | wind 0.05 N, y | mass +15% | mass +15%, wind 0.03 N, x | wind 0.08 N, x (outside training) |
|---|---|---|---|---|---|---|
| PID (benchmark) | 22.5 | 24.7 (1 failed) | 28.4 (4 failed) | 22.7 | 23.4 | 24.4 (8 of 10 failed) |
| LQR (benchmark) | 33.6 | 54.3 | 68.6 | 33.6 | 40.3 | 75.2 |
| Linear MPC (benchmark) | 22.5 | 31.2 (1 failed) | 36.0 | 22.7 | 26.3 | 39.3 (1 failed) |
| MPC, nonlinear (benchmark) | **18.9** | 26.0 | 28.8 | **18.9** | 21.1 | 33.4 |
| ours, physics only | 20.1 | 28.0 | 31.6 | 20.0 | 22.3 | 36.4 |
| **ours, adaptive hybrid** | 20.1 | **19.9** | **22.0** | 19.4 | **19.0** | **20.6** |

- **The 2D result holds in 3D.** Under wind the adaptive hybrid is 23-38% better than the
  benchmark's nonlinear MPC (19.9 vs 26.0 cm along x, 22.0 vs 28.8 cm along y, 20.6 vs 33.4 cm
  at 0.08 N, outside its training range), 10% with extra mass and light wind, and level without
  wind (1.2 cm behind in still air, 0.5 cm with the heavier drone). It stays at 19-22 cm in every
  condition and fails no episode; the PID fails 8 of 10 at 0.08 N. The same planner on the
  physics alone is 1-3 cm behind the MPC everywhere, so the learned model makes the difference.
- **Nothing was tuned for 3D.** The model is the repo's `hybrid_residual` config with
  `"system": "quadrotor3d"`; the planner keeps the 2D horizon, iterations, line search and the
  benchmark MPC's cost.
- **One fix to the data was needed.** Euler angles are singular at 90 degrees of pitch. Episodes
  in which the data-collecting PID crashed end in near-vertical states, where the prior's
  1/cos(pitch) terms explode, and yaw wraps at ±π. A first model trained on those collapsed
  (multi-step loss 2.5e4, constant predictions). Unwrapping yaw and dropping windows outside the
  flight envelope (tilt over 1 rad or body rates over 10 rad/s: 6% of windows) fixed it.
- **The planner, generalised.** `src/model.py` gained a `System` (planar or 3D: sizes, physics
  prior, constants), so the same model classes, training and ONNX export serve both. The C++
  planner is one template over the system: the 3D prior's derivatives come from automatic
  differentiation (Eigen AutoDiff) of the same templated physics step, and the four-thrust box
  QP is solved by projected Newton (Tassa et al. 2014) instead of the 2D closed form. Tests
  check the 3D physics against the benchmark's own symbolic model (to 1e-13), the derivatives
  against autograd, the QP against its optimality conditions, and whole C++ plans against the
  Python planner. It plans each 3D step in 0.92 ms median (99th percentile 1.6 ms) on one CPU
  thread.
- **Not compared:** the benchmark's own iLQR, which learns one control sequence from repeated
  runs of the episode on the true system (a different setting from feedback control of unseen
  starts), and RL (retraining PPO and SAC for 3D takes hours; see the 2D table).

## Serving: `/predict` API

Export a trained model from MLflow into a plain folder, then serve it (`nominal-s0` is
the run made by `python -m src.experiments run nominal --seeds 0`; any run name or id works):

```bash
python -m src.export_model nominal-s0          # writes models/current/{model.pt, config.json, meta.json, model.onnx, onnx.json}
uvicorn src.api:app --port 8000                # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json"      -d '{"state": [0, 5, 0.3, -0.2, 0.1, 0.2], "thrusts": [2.3, 2.6]}'
# {"next_state": [...6 values...], "state_names": ["px", ...], "dt": 0.05, "model_run": "nominal-s0"}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `state` (6 numbers), `thrusts` (2); `wind` (2) only for wind-input models. Bad shapes or NaN give HTTP 422, as does a wind component the model never saw vary in training (e.g. `wz` for models trained with `--wind-max 1.0 0.0`) |
| `GET /health` | which model is loaded |
| `POST /reload` | re-read `MODEL_DIR` (used after automatic retraining); keeps the old model if the new one fails to load |

`MODEL_DIR` selects the folder (default `models/current`). History models are served too:
send the same `flight_id` on every step of a flight and the API keeps that flight's last
steps (across `/reload`s) and feeds the last K to the model; the response's `history_steps`
says whether it used them (K) or the default context (0: the first K steps of a flight, or
no `flight_id`).

Ensembles are served the same way (see below); their responses also carry `uncertainty`.

### Model Registry

Run names are fine for experiments; for deployment, models go into the MLflow Model
Registry under one name, `drone-dynamics`, with aliases for their roles (`src.registry`):

```bash
python -m src.registry register hybrid-residual-s0          # new version from a training run
python -m src.ensemble hybrid-residual --alias champion     # ensembles are logged as runs too
python -m src.registry alias champion 3                     # promote another version
python -m src.registry list
python -m src.export_model @champion                        # what the Docker image is built from
```

```
v  1  ensemble-hybrid-residual-s0-1-2-3-4 @champion              model_type=ensemble
v  2  hybrid-residual-s0
v  3  W0-nominal
v  4  live-retrain-163057                                     source=live retrain
v  5  live-retrain-164414              @live                  source=live retrain
```

- **@champion** is the model to ship. CI registers the model it trains as champion and
  builds the image from `@champion`.
- **@live** is what the live loop serves: `src.autoretrain --register` (or `src.live_demo
  --register`) registers each model it serves and moves the alias on every promotion and
  switch, so the registry records what was served and when. Versions 4 and 5 above are
  the retrains from two runs of the ensemble live loop (`src.live_demo` below, then the
  Grafana stack); @live moved from version 1 to each as it was promoted.
- A version points at its run's `model/` artifacts, so registering copies nothing. Extra
  facts the API needs (an ensemble's uncertainty threshold) are logged with the run in
  `model/meta.json` and carried into `meta.json` on export, together with the version.
- The models are not MLflow-format models (no `MLmodel` file), so versions are created with
  `MlflowClient.create_model_version`; `mlflow.register_model` refuses them.

### ONNX: serving without torch

Every model folder also holds an ONNX export (`src.onnx_export`, written by
`src.export_model` and on every promotion): `model.onnx` for one step (with the
ensemble's uncertainty as a second output), `context.onnx` for history models, and
`onnx.json` with what the API needs besides the graphs and the hash of the `model.pt` it
came from. The API runs on onnxruntime when the export matches the weights and falls back
to torch otherwise (`MODEL_BACKEND=auto`; `onnx` or `torch` forces one); `/health` says
which. A stale export is never served. Folders from before this: `python -m
src.onnx_export models/<name>`.

Both backends give the same answers (max difference ~1e-7, tested for every model type and
through the API). What it buys:

| | torch | onnxruntime |
|---|---|---|
| Docker image | 1.4 GB | **452 MB** |
| container memory, serving | 168 MiB | **66 MiB** |
| time inside `predict()`: plain MLP / hybrid history / 5-member ensemble | 0.33 / 0.72 / 3.2 ms | **0.12 / 0.29 / 0.50 ms** |
| `/predict` over HTTP to the container (`src.check_api`, plain MLP) | 4.8 ms | 4.3 ms |

Over HTTP the model is no longer what takes the time. The image holds onnxruntime, numpy,
FastAPI and pydantic, and only the API's own modules; `tests/test_onnx.py` runs the API with
torch and MLflow blocked from importing, and CI checks that the container has no torch.

## Ensemble and uncertainty

Five `hybrid-residual` runs that differ only in their seed, averaged: the prediction is the
members' mean, and how much they disagree is the **uncertainty**. Where training data was
dense the members agree; outside it each extrapolates its own way.

```bash
python -m src.experiments run hybrid-residual --seeds 0 1 2 3 4
python -m src.ensemble hybrid-residual --seeds 0 1 2 3 4 --out models/ensemble
python -m src.uncertainty models/ensemble       # -> results/uncertainty.md, results/uncertainty.png
```

`src.ensemble` also calibrates an alarm threshold and stores it in `meta.json`
(`uncertainty_threshold`): the highest per-flight uncertainty among 300 noisy flights
with mass and wind drawn across the training range (0.4-0.7 kg, |wind| <= 1 N). So "above
the threshold" means "more uncertain than any flight like the training data". A tighter
threshold does not work: uncertainty rises smoothly towards the edges of the range, and the
99th percentile flagged 57% of flights at exactly 0.7 kg.

Does it know when it is wrong? [results/uncertainty.md](results/uncertainty.md), 30 noisy
flights per condition:

| condition | in training range | uncertainty | rollout error @ 1 s (cm) | flights flagged |
|---|---|---|---|---|
| nominal / 0.5 N / 1 N | yes | 0.005-0.006 | 0.55-0.56 | 0% |
| 0.7 kg / 0.6 kg + 0.3 N | yes | 0.005-0.007 | 1.0-1.2 | 0% |
| 1.25 N | no | 0.007 | 1.5 | 70% |
| 1.5 N / 2 N / 3 N | no | 0.009 / 0.021 / 0.088 | 5.3 / 23 / 90 | 100% |
| 0.75 kg / 0.85 kg / 1 kg | no | 0.014 / 0.050 / 0.093 | 3.3 / 21 / 68 | 100% |
| updraft 0.5 N / 1 N | no | 0.005 / 0.006 | 3.4 / 9.7 | 0% |

![Uncertainty vs error](results/uncertainty.png)

- Uncertainty follows the actual error: the correlation of their logs over 420 flights is
  0.92, and the more conditions leave the training range, the larger both get.
- Every case of too much wind or mass is caught, without false alarms inside the range.
  Just past the edge (1.25 N, error still only 1.5 cm) it is caught on 70% of flights.
- **Blind spot: updrafts.** The training data never had vertical wind, yet the ensemble is
  confident there, and wrong by up to 10 cm at 1 s. In hover an upward push looks exactly
  like a lighter drone, which the members did learn (down to 0.4 kg), so they agree on the
  same wrong explanation. Disagreement only flags conditions that the members interpret
  differently, not every condition that is new.

Accuracy comes as a bonus: averaging is a little better than a single member (mean of
seeds 0-2), mostly over longer horizons. At 1 s: 0.56 vs 0.60 cm in still air, 0.55 vs
0.61 cm at 1 N. At 2.5 s: 7.4 vs 8.5 cm in still air, 10.3 vs 13.6 cm at 1 N (`ensemble` in
[results/experiments.md](results/experiments.md)).

### Uncertainty in the live loop

The API returns `uncertainty` with every ensemble prediction, and the monitor runs a second
alarm on it, next to the drift alarm: same blocks and patience, threshold from `meta.json`
(or calibrated on the first blocks if there is none). It needs no observed outcome, so it
covers every request, with or without `flight_id`, and works the moment a prediction is
made. `/monitor` reports it under `uncertainty`, `/metrics` as
`drone_prediction_uncertainty`, `drone_uncertainty_threshold`, `drone_unfamiliar_alarm` and
`drone_unfamiliar_alarms_total`.

The alarm only reports; retraining still reacts to the drift alarm, which says the model is
wrong rather than unsure. Unlike the drift threshold, the uncertainty threshold belongs to
the model: how much members disagree differs between ensembles. A retrained ensemble gets
its own in `meta.json` (its parent's threshold, or the highest uncertainty on the flights it
was fine-tuned on if that is higher), and `/reload` swaps it in. Members are fine-tuned in
parallel threads, each on its own loss so they keep disagreeing: 2.5x faster than one after
another.

Live run with drift past the training range (2 N instead of 0.3 N), kept at 2 N to the end
so the retrained model can be seen serving:

```bash
python -m src.live_demo --source models/ensemble --drift-wind 2.0 --no-revert --flights 220 --settle 5 --ft-lr 3e-3     --plot data/live_monitor_ensemble.png --log data/traffic_ensemble.jsonl
```

![Live monitor with uncertainty](results/live_monitor_ensemble.png)

| flight | what happened |
|---|---|
| 0-63 | both alarms quiet, including the drift inside the training range (up to 1 N, flights 30-55): the model was still accurate |
| 64 | both alarms at once (1.36 N); no stored model fits, wait for the drift to settle |
| 85 | settled (score 0.173 -> 0.186 over 2 x 5 blocks); collect 10 blocks |
| 189 | retrain promoted: held-out score 0.419 -> 0.055, under the drift threshold (0.091); new uncertainty threshold 0.0070 -> 0.035 |
| 190-220 | score ~0.05, both alarms clear |

What it shows:

- **The uncertainty is the cleaner signal**: far smoother than the error score, and armed from
  the first request (threshold from `meta.json`) while the drift alarm spent 20 flights
  calibrating. It did not fire earlier than the drift alarm, though.
- **Fine-tuning made the ensemble accurate, not confident.** The error fell to below the
  nominal level, but the members still disagree as much as before (~0.02, 4x nominal), so the
  retrained ensemble needs its own, much higher threshold (0.035, from the flights it was
  tuned on). Kept at 0.007, the alarm would have stayed on for good. 8 flights at one
  condition teach the members the same correction only partly.
- **Learning rate.** With the default fine-tuning rate (1e-4, set for the plain model) the
  retrain was rejected: 15% better on held-out flights, short of the 20% gain or the
  threshold. Offline, on the same 10 blocks: 1e-3 gives 45%, 3e-3 gives 87%.
- **Settling** (`--settle 5`) mattered less than the rate here. In an earlier run without it
  the retrain used the ramp (1.4-1.8 N) and was rejected too, but that run also used 1e-4.
- **Speed.** All 5 members fine-tune in 90-140 s while traffic runs (one after another, an
  earlier run had not finished when the traffic ended). The retrain took most of the time
  between flight 95 and 189 because it competes with the API and the traffic for the CPU.

### Docker

```bash
python -m src.export_model @champion           # the image bakes in models/current
docker build -t drone-dynamics-api .
docker run -p 8000:8000 drone-dynamics-api
# serve another model without rebuilding:
docker run -p 8000:8000 -v "$PWD/models/current:/app/models/current:ro" drone-dynamics-api
```

The image installs only `requirements-api.txt` (onnxruntime, no torch, no MLflow) and serves
the folder's ONNX export; a mounted folder needs one too (`python -m src.onnx_export`).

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
   model on 8, compare with the current model on the other 2, and promote only if it is clearly
   better: back under the threshold, or at least 20% lower error (`--min-gain`). Smaller gains
   on two flights are within noise.
5. **Promote**: swap the new model into `--out-dir` (default: the model folder) and, with
   `--api-url`, call `/reload` so the API serves it immediately. A folder cannot be replaced
   atomically on every OS, so `src/model_store.py` swaps it with two renames
   (`<dir>` → `<dir>.old`, `<dir>.tmp` → `<dir>`), and readers fall back to `<dir>.old` while
   a swap is in progress. A complete model is always readable, even if the promoter crashes
   between the renames.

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
one: `python -m src.export_model nominal-s0`.

## Live monitoring of API traffic

`src.drift` simulates its own flights. The same loop also runs on real `/predict` traffic:

```bash
python -m src.live_demo        # API + retrainer + 150 drifting flights, then stops (~3 min)
```

or the three parts separately, in three terminals:

```bash
# 1. API with monitoring and a traffic log (MODEL_DIR is replaced on promotion: use a copy)
cp -r models/current models/live
TRAFFIC_LOG=data/traffic.jsonl MODEL_DIR=models/live uvicorn src.api:app --port 8000
# 2. retrainer: watches /monitor, retrains from the traffic log, calls /reload
python -m src.autoretrain --url http://127.0.0.1:8000 --log data/traffic.jsonl --model-dir models/live
# 3. drones using the API (same drift schedule as src.drift)
python -m src.traffic --url http://127.0.0.1:8000 --flights 150
```

How the API scores predictions it cannot check at the time: a drone calls `/predict` every
control step, so if it sends a `flight_id`, its next request carries the observed state the
previous prediction was about. The API scores each prediction one step late (same score as
`src.drift`), averages blocks of 100 steps, calibrates a threshold on the first 20 blocks
(or reads `drift_threshold` from the model's `meta.json`), and raises an alarm after 3
blocks in a row above it. Requests without a `flight_id` are served but not monitored.

| Endpoint | |
|---|---|
| `GET /monitor` | status (`calibrating` / `ok` / `drift`), threshold, alarms, recent block scores |
| `GET /metrics` | Prometheus format: predictions, latency histogram, drift score, threshold, alarm flag, model |

Monitoring settings are environment variables (`TRAFFIC_LOG`, `MONITOR_BLOCK`,
`MONITOR_REF_BLOCKS`, `MONITOR_K_STD`, `MONITOR_PATIENCE`; see `src/api.py`). In Docker,
mount the whole models folder, not the model folder itself, because promotion replaces the
folder:

```bash
docker run -p 8000:8000 -v "$PWD/models:/app/models" -v "$PWD/data:/app/data"   -e MODEL_DIR=/app/models/live -e TRAFFIC_LOG=/app/data/traffic.jsonl drone-dynamics-api
```

The retrainer (`src.autoretrain`) does what `src.drift` does on an alarm (switch to a stored
model from the pool in `models/live-pool/` if one fits, otherwise collect 10 blocks, fine-tune,
promote only if clearly better on 2 held-out flights), optionally
waiting for the drift to settle first (`--settle 5`: mean score of the last 5 blocks within
10% of the 5 before, at most 45 blocks; if it settles back under the threshold, nothing is
retrained). An alarm usually fires partway through a change, and a model fine-tuned on the
ramp is out of date when it is done (flight 78 below). But the stale model serves while the
retrainer waits, so it is off by default: on the run below, with a 50-flight ramp and 35
drifted flights after it, waiting meant a bad model until flight 82 and a retrain that only
finished after conditions had reverted. It pays off when a change ends in long stable
conditions, as in the ensemble run above. It logs each retrain to MLflow as
`live-retrain-<time>`, and writes the threshold into the promoted model's `meta.json`. It
follows the traffic log incrementally (only new lines are read on each poll).

Operational notes:

- **One worker.** The monitor and the per-flight histories live in the API process. Run
  uvicorn with one worker (its default, and what the Docker image does); several workers
  would each calibrate their own threshold and write overlapping `n` values to the log.
- **Traffic log.** Written by a background thread, so `/predict` never waits for the disk,
  and rotated to `traffic.jsonl.1` at `TRAFFIC_LOG_MAX_MB` (default 100; one old file kept).
  Records that could not be queued are counted in `drone_traffic_log_dropped_total`.
- **Security.** This is a demo service. Set `RELOAD_TOKEN` on anything others can reach:
  `/reload` then needs `Authorization: Bearer <token>` (the retrainer sends it from its own
  environment). Any client that sends a `flight_id` feeds the data retraining learns from,
  and the promotion check uses that same traffic, so do not expose `/predict` to untrusted
  clients while `src.autoretrain` runs.

Result of `python -m src.live_demo` (150 flights, 15,150 predictions, ~2 min;
plot in `data/live_monitor.png`). Exact flight numbers vary a little between runs, because
retraining competes with the traffic for the CPU:

| flight | what happened |
|---|---|
| 0-19 | API calibrates: threshold 0.0166 (nominal scores ~0.012) |
| 37 | alarm (drift began at 30); no stored model fits, collect 10 flights |
| 76 | first retrain promoted and reloaded (held-out score 0.047 -> 0.016) |
| 78 | alarm again (score 0.13): the physics kept drifting while it collected and trained, so the new model was already out of date |
| 109 | second retrain (drift finished at 80) promoted: back under the threshold (~0.012) |
| 118 | conditions back to nominal at 115, alarm at 118; the original model fits, switched back at flight 119 with no retraining |

### Adaptive model instead of retraining

The same traffic against the `adaptive` history model (`python -m src.live_demo --source
models/adaptive --plot data/live_monitor_adaptive.png --log data/traffic_adaptive.jsonl`,
after `python -m src.export_model adaptive-s0 --out models/adaptive`): **0 alarms, 0
retrains, 0 model changes**. It infers mass and wind from each flight's last 10 steps, so
the drift is just another condition it has learned.

The two runs' monitor scores are in different units (each model's own delta std), so
`src.compare_live` compares them on one physical scale, the one-step velocity error (the
API now logs each prediction):

```bash
python -m src.compare_live data/traffic.jsonl data/traffic_adaptive.jsonl data/traffic_hybrid.jsonl     --labels "plain + retraining" "adaptive history model" "hybrid (physics + residual)"     --plot results/live_compare.png
```

| velocity error per step (mm/s) | nominal (0-29) | drifting (30-79) | drifted (80-114) | reverted (115-149) | model changes |
|---|---|---|---|---|---|
| plain model + automatic retraining | 19.7 | 56.6 | 61.1 | 35.0 | 3 |
| adaptive history model | 27.4 | 22.7 | 22.9 | 27.5 | 0 |
| hybrid, physics + residual (`hybrid-residual-s0`) | 26.7 | 22.6 | 23.4 | 26.8 | 0 |

![Live comparison](results/live_compare.png)

Sensor noise alone puts the floor at about 20 mm/s, which the plain model reaches in
nominal conditions. The trade-off: the specialised plain model is ~40% better while
conditions are the ones it was trained for, and up to ~4x worse while they drift, with
alarms, retrains and lag. The adaptive model never matches the specialist on its home
ground, but it is never bad either. Retraining remains the fallback for conditions outside its
training range.

The hybrid model (`models/hybrid`, same command with `--source models/hybrid --log
data/traffic_hybrid.jsonl --plot data/live_monitor_hybrid.png`) also needed no alarm or
retrain, and is tied with the adaptive model live (within 1 mm/s in every phase). Its
offline advantage (15-30% lower position error after 1 s) is in multi-step rollouts, where
small per-step errors add up; a single noisy step does not show it.

The API never stopped answering: retraining runs in its own process and `/reload` swaps the
model between requests.

## Dashboards and alerts: Prometheus, Alertmanager and Grafana

`docker-compose.yml` runs the API with Prometheus (scraping `/metrics` every 5 s, with
alert rules), Alertmanager (sends the alerts) and Grafana (a provisioned dashboard,
anonymous read-only access). All ports are bound to 127.0.0.1; if Windows has reserved
port 8000 (Hyper-V does, in some ranges), set `API_PORT=18000`.

```bash
docker compose up -d --build                         # serves models/current
SERVE_MODEL=ensemble docker compose up -d            # or another folder under models/
python -m src.traffic --url http://127.0.0.1:8000 --drift-wind 2.0 --no-revert --flights 220
python -m src.autoretrain --url http://127.0.0.1:8000 --log data/traffic_compose.jsonl \
    --model-dir models/<SERVE_MODEL> --settle 5 --ft-lr 3e-3 --register   # optional, on the host
```

Grafana at http://127.0.0.1:3000 (dashboard "Drone dynamics: live model"), Prometheus at
http://127.0.0.1:9090 (alerts at `/alerts`). The model folder and `data/` are mounted from
the host, so a retrainer on the host can promote into the served folder and `/reload` it.

![Grafana dashboard](results/grafana_dashboard.png)

The run above: a copy of the ensemble served from the stack, the retrainer on the host, wind
drifting to 2 N. Both alarms fire at 16:44 (red markers: drift alarms). The retrained
ensemble is loaded at 16:46 (green markers: model reloads). Its error drops below the
threshold, and the uncertainty threshold jumps to the new model's own. Time inside
`/predict` rose from 0.5 to 2.5 ms while the retrainer shared the CPU with the API.

Alert rules (`monitoring/alerts.yml`, checked by `promtool` in CI):

| alert | when |
|---|---|
| `DroneApiDown` | the API has not answered scrapes for 30 s |
| `DroneModelDrift` | the drift alarm is on (the API already applies its patience) |
| `DroneUnfamiliarConditions` | the ensemble's uncertainty alarm is on |
| `DroneTrafficLogDropping` | traffic log records were lost in the last 5 min (retraining data) |
| `DronePredictSlow` | 95th percentile time inside `/predict` above 25 ms for 2 min |

In the run, `DroneModelDrift` and `DroneUnfamiliarConditions` fired and resolved.
`tests/test_monitoring_config.py` checks that every metric the dashboard and the rules use is
one the API exposes.

**Notifications.** Alertmanager (`monitoring/alertmanager.yml`, http://127.0.0.1:9093)
groups the alerts by name and sends them, firing and resolved, to a local webhook receiver
(`src/alert_sink.py`, standard library only, run from the API image). It appends each alert to
`data/alerts.jsonl` and prints it (`docker compose logs alert-sink`). While the API is down,
`DroneApiDown` holds back the alerts that depend on its gauges (an inhibit rule). A run of the
stack, with 45 flights of drifting traffic (the CI run) and then the API stopped for 70 s:

```
22:07:56  FIRING   DroneModelDrift (warning): Prediction error above the calibrated threshold
22:08:51  FIRING   DroneApiDown (critical): The /predict API is not answering scrapes
22:09:51  RESOLVED DroneApiDown (critical): The /predict API is not answering scrapes
22:09:56  RESOLVED DroneModelDrift (warning): Prediction error above the calibrated threshold
```

The drift alert reached the receiver 10 s after the API raised its alarm (the batching wait),
the outage 44 s after the stop (30 s `for:` plus scrapes). The restarted API has a fresh
monitor, so the drift alert resolved with it.

To get them in Slack: put an incoming-webhook URL in `monitoring/secrets/slack_webhook`
(gitignored, mounted read-only) and uncomment the `slack` receiver and its two routes in
`monitoring/alertmanager.yml`. `amtool config routes test` then sends warnings and critical
alerts to both Slack and the local receiver. Email is the same, with an `email_configs`
receiver and `auth_password_file: /etc/alertmanager/secrets/smtp_password`. CI checks the
configuration with `amtool check-config`; `tests/test_alert_sink.py` tests the receiver and
`tests/test_monitoring_config.py` that the alerts are routed to it.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

1. **Unit tests**: `pytest` with CPU-only torch, with the C++ module built (its tests must run, not skip).
2. **C++ unit tests**: the planner's GoogleTest suite (`ilqr_cpp/tests/`), built with CMake twice:
   GCC Release, and Clang Debug with AddressSanitizer and UndefinedBehaviorSanitizer; warnings are errors.
3. **Docker**: validates the monitoring stack (`docker compose config`, `promtool check
   config` with the alert rules, `amtool check-config`), trains a small model (`configs/ci.json`, ~1 min), registers it as
   `@champion`, exports `@champion`, builds the image (printing its size), starts the
   container, checks that it serves with onnxruntime and has no torch, then checks the
   running service: `src.check_api` (predictions match the
   simulator, bad input is rejected), then 45 flights of `src.traffic` against it, which must
   calibrate the monitor and raise a drift alarm once the physics change. The monitor plot
   is uploaded as a build artifact.
4. **Docs site**: `mkdocs build --strict` (fails on any broken link), uploaded as the
   `docs-site` artifact.

## Docs site

The README, the model card and the result reports as a browsable site (Material for
MkDocs). Nothing is written twice: `docs/gen_pages.py` builds the pages at build time,
splitting this README into one page per section and pointing links to code and configs at
GitHub.

```bash
pip install -r requirements-docs.txt
mkdocs serve            # http://127.0.0.1:9000
mkdocs build --strict   # static site in site/
```

## Layout

| Path | Purpose |
|---|---|
| `src/simulator.py` | physical constants, dynamics, RK4 step |
| `src/controller.py` | PD hover controller and `fly()` helper |
| `src/generate_data.py` | uniform samples + controller trajectories → `data/nominal.npz` |
| `src/model.py` | MLP, normalization, linear and physics baselines, history and hybrid models, `predict_flight` |
| `src/train.py` | training (one-step + multi-step loss) and MLflow logging |
| `src/evaluate.py` | one-step and rollout metrics, plots |
| `src/baseline.py` | linear baseline run |
| `src/finetune.py` | fine-tune a saved model on new data |
| `src/compare.py` | evaluate saved models side by side on identical test flights |
| `src/experiments.py`, `configs/experiments/` | every experiment, reproducible over seeds |
| `results/experiments.md` | multi-seed results table |
| `src/export_model.py` | copy a model from MLflow or the registry into a plain folder for serving |
| `src/registry.py` | MLflow Model Registry: versions, `@champion` and `@live` aliases |
| `src/onnx_export.py` | ONNX export of a model folder |
| `src/serving.py` | onnxruntime and torch backends for the API |
| `src/api.py` | FastAPI `/predict`, `/health`, `/reload`, `/monitor`, `/metrics` |
| `src/check_api.py` | check a running API against the simulator |
| `src/drift.py` | drift stream, detection, automatic retraining and promotion |
| `src/monitor.py` | live drift monitor and Prometheus metrics used by the API |
| `src/traffic.py` | simulated drones calling the API, with drifting physics |
| `src/autoretrain.py` | watch the API's monitor, retrain from logged traffic, reload |
| `src/live_demo.py` | run API + retrainer + traffic together |
| `src/compare_live.py` | compare live-demo runs on one physical error scale |
| `src/ensemble.py` | build an ensemble from finished runs, calibrate its uncertainty alarm |
| `src/uncertainty.py`, `results/uncertainty.md` | does the ensemble's uncertainty track its error? |
| `src/model_store.py` | swap a served model folder so a complete model is always readable |
| `.github/workflows/ci.yml`, `configs/ci.json` | CI: tests, image build, checks on the running container |
| `Dockerfile`, `requirements-api.txt` | API container (onnxruntime, no torch) |
| `docker-compose.yml`, `monitoring/` | API + Prometheus (alert rules) + Alertmanager + Grafana (dashboard) |
| `src/alert_sink.py` | local receiver for Alertmanager's notifications (`data/alerts.jsonl`) |
| `src/mpc.py`, `results/mpc.md` | model-predictive control with the learned models vs. PID |
| `benchmarks/safe_control_gym/`, `results/safe_control_gym.md` | external benchmark: data, training, real-time iLQR planner, RL baselines, evaluation against the benchmark's controllers (container) |
| `benchmarks/safe_control_gym_3d/`, `results/safe_control_gym_3d.md` | the same benchmark on the 3D quadrotor (12 states, 4 rotors) |
| `src/ilqr.py`, `ilqr_cpp/` | the iLQR planner (2D and 3D): Python reference, and its C++ port (Eigen, pybind11) that the benchmarks run |
| `docs/model_card.md` | model card for the adaptive hybrid: intended use, data, results, limits |
| `mkdocs.yml`, `docs/gen_pages.py`, `requirements-docs.txt` | docs site built from the README, model card and reports |
| `dvc.yaml`, `dvc.lock`, `src/score.py`, `results/metrics.json` | DVC pipeline for the shipped model: data, training, test metrics |
| `tests/` | simulator, model, training, API, drift and live-monitor tests |
