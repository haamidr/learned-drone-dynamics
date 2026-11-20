# Model card: adaptive hybrid drone dynamics (`hybrid-residual`)

The model this repository serves, monitors and retrains: a learned one-step dynamics model of
a planar (2D) quadrotor that infers the drone's unknown mass and wind from its recent flight.
Format after [Mitchell et al., "Model Cards for Model Reporting" (2019)](https://arxiv.org/abs/1810.03993).
Numbers are from [results/experiments.md](../results/experiments.md),
[results/mpc.md](../results/mpc.md) and [results/safe_control_gym.md](../results/safe_control_gym.md).

## Model details

- **What it predicts.** The next state `[px, pz, vx, vz, phi, omega]` of the drone, 0.05 s ahead
  (one simulator step), from the current state, the two rotor thrusts and the last 10 observed steps.
- **Architecture.** A *physics prior* (one explicit Euler step of the rigid-body equations
  with the nominal mass and no wind, `src.model.physics_step`) plus a learned *residual*: an MLP
  (3 layers of 128) predicts what the prior gets wrong. A *history encoder* reads the last 10
  steps, as differences between what happened and what the prior predicted, and summarises
  them as a 4-number context vector (in effect, its estimate of mass and wind). The residual
  network gets that context as input. Position is not an input, so the model is exactly
  translation-invariant.
- **Training.** Adam with cosine decay, 30 epochs, batch 256; one-step loss plus 0.01 times a
  10-step rollout loss (0.01 beat 0, 0.1 and 1). Config:
  [configs/experiments/hybrid_residual.json](../configs/experiments/hybrid_residual.json).
- **Versions.** MLflow Model Registry `drone-dynamics`, aliases `@champion` (what the image is
  built from) and `@live` (what the API serves now, moved by automatic retraining). Also as an
  ensemble of 5 seeds (`ensemble`), which adds an uncertainty estimate.
- **Formats.** PyTorch (`model.pt`) and ONNX (`model.onnx`; the API image runs onnxruntime, no
  torch). The ONNX export records the PyTorch file's hash and is refused if they disagree.

## Intended use

- **For:** predicting a drone's motion for planning and control (model-predictive control),
  and as a monitored, retrained model in an MLOps demonstration: API, drift detection,
  automatic retraining, registry, dashboards.
- **Users:** people studying learned dynamics, model-based control or ML operations.
- **Not for:** flying a real aircraft. It has only ever seen simulated drones; there has been no
  flight test, no safety assessment and no certification.

## Factors

What changes how well it works:

- **Mass and wind.** The main factors, and the reason the model has a history encoder.
  Training covers mass 0.4-0.7 kg (nominal 0.5 kg) and constant sideways wind up to 1 N
  (weight 4.9 N).
- **Vertical wind (updrafts).** Never in the training data (see caveats).
- **Start of a flight.** For the first 10 steps there is no history; the model uses a default
  context (the average over training windows), so it predicts as for average conditions.
- **Sensor noise.** Training observations carry sensor noise, as the API's live traffic does.

## Metrics

- **Position error** of open-loop predictions: the model is given the recorded thrusts and
  only its own predictions for 1 s (20 steps) or 2.5 s (50 steps), after a 10-step warm-up.
  Mean over 50 test flights, then mean ± std over 3 training seeds.
- **Closed-loop tracking** when a planner flies with the model: hold error (own simulator)
  or position RMSE along a reference (safe-control-gym).
- **Operations:** one-step score of live traffic against a drift threshold, ensemble
  uncertainty against a calibrated threshold.

## Evaluation data

- **Test flights:** 50 flights per condition, seed 2027, never used for a design choice
  (validation used seed 123).
- **Conditions:** still air, 0.5 and 1 N wind, 0.6 kg with 0.3 N, wide start states, and 1.5 N
  (outside the training range).
- **External:** safe-control-gym's 2D quadrotor figure-8 task, in another simulator
  (PyBullet at 1000 Hz) with another drone (a 27 g Crazyflie), retrained on that simulator's data.

## Training data

- 2000 simulated 5 s flights under a noisy PD hover controller, each with its own mass
  (0.4-0.7 kg) and sideways wind (0-1 N), with sensor noise (`data/mass_wind_noisy.npz`,
  regenerated from a fixed seed; each MLflow run records the data's hash).
- The model is never told the mass or the wind.
- The simulator: RK4 at 0.05 s with the true mass and wind; the prior is deliberately cruder
  (Euler, nominal mass, no wind).

## Quantitative analyses

Position error at 1 s, cm (mean ± std over 3 seeds; full table with 2.5 s in results/experiments.md):

| model | still air | 0.5 N | 1 N | 0.6 kg, 0.3 N | wide starts | 1.5 N (outside) |
|---|---|---|---|---|---|---|
| physics prior alone | 1.48 | 47.8 | 95.6 | 90.6 | 4.58 | 143.5 |
| nominal MLP (no wind or mass in training) | **0.12** ± 0.02 | 50.0 | 100.1 | 93.6 | **0.19** | 150.1 |
| adaptive (history model, no physics) | 0.81 ± 0.20 | 0.69 | 0.89 | 1.33 | 1.40 | **3.65** |
| **hybrid-residual (this model)** | 0.60 ± 0.05 | 0.58 ± 0.04 | 0.61 ± 0.06 | 1.10 ± 0.16 | 1.24 | 5.63 ± 0.68 |
| ensemble of 5 hybrid-residual seeds | 0.56 | **0.55** | **0.55** | **1.02** | 1.21 | 5.34 |

- Inside its training range it is the most accurate single model, and the steadiest across seeds.
- In still air a specialist trained only on still air is 5x better (0.12 cm); that is the price of adapting.
- Outside the range (1.5 N) it degrades but does not break (5.6 cm, against 150 cm for the
  nominal model), and the plain adaptive model degrades less (3.7 cm).

**In control.** With a sampling MPC on this repo's simulator (hold error, cm, mean of 5 episodes):
1.3 in still air, 1.4-1.9 inside the training range, 2.6 at 1.5 N and 8.9 at 2 N. An oracle
with the true model holds 1.2-1.5; MPC with the physics prior alone holds 25-75 under any
disturbance (results/mpc.md).

**On an external benchmark.** Retrained on safe-control-gym's simulator and flown by
box-constrained iLQR, position RMSE on its figure-8 task, cm, 10 episodes
(results/safe_control_gym.md):

| controller | nominal | wind 0.05 N | mass +15% | mass +15%, wind 0.03 N | wind 0.08 N (outside training) |
|---|---|---|---|---|---|
| benchmark's nonlinear MPC (nominal model) | **12.9** | 22.3 | **13.2** | **16.6** | 29.9 |
| benchmark's PPO, retrained, randomized mass and force | 19.1 | 22.2 | 23.3 | 24.5 | 26.6 |
| same planner, physics prior only | 13.9 | 24.7 | 14.2 | 18.2 | 33.5 |
| **same planner, this model** | 14.4 | **16.5** | 15.0 | 17.0 | **18.2** |

Under side force it is the best controller in the benchmark (26-39% better than the
benchmark's MPC, 26-32% better than the best RL policy); without it, level with the MPC.
PID, LQR, Linear MPC and SAC are in the full table.

**In 3D.** The same config with `"system": "quadrotor3d"` (12 states, 4 rotors), trained on
the benchmark's 3D simulator, on its 3D figure-8 task (results/safe_control_gym_3d.md): 23-38%
better than the benchmark's nonlinear MPC under horizontal wind (19.9 vs 26.0 cm along x, 22.0
vs 28.8 along y, 20.6 vs 33.4 at 0.08 N, outside training), 10% with extra mass and light
wind, level without wind; 19-22 cm in every condition, no failed episode.

## Ethical considerations

- Simulation only, no personal data. The risk is misuse as if it were validated for real
  aircraft: a dynamics model that is wrong in an unfamiliar condition can make a controller
  fly a drone into the ground or people.
- It does report when it is unsure: the ensemble's uncertainty alarm, and the API's drift alarm
  that compares predictions with what happened. The uncertainty alarm misses some unfamiliar
  conditions (updrafts, below).

## Caveats and recommendations

- **Updrafts are a blind spot.** Vertical wind was never in training. The ensemble members
  agree on the same wrong explanation (0% of updraft flights alarmed), so its uncertainty does
  not reveal the problem; the drift alarm (prediction vs outcome) does.
- **The first 10 steps** of a flight use average conditions. Plan conservatively until the
  context is filled.
- **Outside the training range** accuracy falls with distance (1.5 N: 5.6 cm at 1 s). Retrain
  or fine-tune on data from the new conditions: fine-tuning on 20 flights beat training from
  scratch on them by 9x.
- **For planning, use the prior's derivatives.** The network's predictions are accurate, but its
  Jacobians are noisy; iLQR planned on them tracked worse than on the physics prior alone.
  The benchmark planner uses the model to predict and the prior to linearise.
- **3D: stay inside the flight envelope.** The 3D model uses Euler angles, which are singular
  at 90 degrees of pitch. It was trained on windows with tilt under 1 rad and body rates under
  10 rad/s (a first model trained with crash states collapsed); far outside that, do not trust it.
- **Constants are part of the model.** A different drone needs its own physics constants
  (`"physics"` in the config) and data from it; the safe-control-gym model is a separate
  training run, not this model transferred.
- **Real time** needs a compiled planner. In plain PyTorch, iLQR with this model took 30-40 ms
  per 20 ms control step; with the backward pass in NumPy and the model's forward pass
  compiled to ONNX, 6.4-6.6 ms; ported to C++ (`ilqr_cpp`, the network included), 0.82-0.87 ms
  (median; 99th percentile under 2 ms) on one CPU thread, with the same tracking. The sampling MPC on this repo's simulator (`src.mpc`) is not real time
  (0.1-0.4 s per 0.05 s step).
