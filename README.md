# Uno Sim2Real RL: Obstacle Avoidance with a Tiny int8 Policy

This project aims to train an obstacle-avoidance policy with reinforcement learning for a low-cost differential-drive robot (Arduino Uno, L298N, HC-SR04 ultrasonic sensor, one 20-slot wheel encoder), quantize that policy to int8, and run it on the Uno itself. The current v1 is a simulation only: a 2D simulator and Gymnasium environment, a rule-based baseline, and a short Stable-Baselines3 PPO training run. It uses placeholder physical parameters, and int8 quantization and on-Uno deployment have not been implemented yet.

Work in progress, targeting IROS 2027.

## Smoke run (placeholder-model results, NOT paper results)

**Status: v1. Every physical parameter is a PLACEHOLDER until motor system ID and sensor measurements are in.
Nothing produced by this code is a paper result yet.**

20k PPO steps (all DR on, 4 envs, 8-32-32-2 tanh actor = 1410 params), 50 episodes per arena, nominal model.

| Policy | open | sparse | cluttered | corridor | doorways | ALL |
|---|---|---|---|---|---|---|
| Rule-based, collision rate | 0.00 | 0.38 | 0.80 | 0.64 | 0.38 | 0.44 |
| Rule-based, mean distance (m) | 10.13 | 7.37 | 4.92 | 4.91 | 7.48 | 6.96 |
| PPO 20k steps, collision rate | 0.08 | 0.96 | 0.98 | 1.00 | 0.34 | 0.67 |
| PPO 20k steps, mean distance (m) | 9.63 | 1.84 | 1.69 | 0.55 | 6.39 | 4.02 |

PPO at 20k steps has only learned to drive forward; it does not beat the rule-based baseline yet. The run only shows
the training pipeline works end to end. Real training needs 1-5M steps.

Recorded data: [smoke results (JSON)](results/smoke/smoke_results.json), [training curve (CSV)](results/smoke/train_curve.csv), and [full log](results/smoke/smoke_log.txt). The PPO checkpoint from this run is not included in the repository.

Related: [nav2-with-college-lab-parts](https://github.com/Punyajain-cmd/nav2-with-college-lab-parts) (same robot, ROS 2 / Nav2 stack).

## Method

Training currently runs in [scripts/smoke_run.py](scripts/smoke_run.py), which evaluates the rule-based baseline, trains a short Stable-Baselines3 PPO policy on CPU in four parallel environments with all domain randomization enabled, and then evaluates the PPO policy, both on the nominal model and with full randomization.

- **Actor:** an 8-32-32-2 MLP with tanh activations and **1,410 parameters**, including biases: (8 × 32 + 32) + (32 × 32 + 32) + (32 × 2 + 2). The value network used during training has two hidden layers of 64 units.
- **PPO settings:** 512 steps per rollout per environment, batch size 256, 5 epochs, learning rate 3e-4, discount 0.98, and entropy coefficient 0.005.

### Environment contract

* Control / sonar rate 10 Hz; physics 50 Hz (5 substeps). Episode: 500 steps (50 s) max.
* **Observation (8, in [-1, 1], newest first):** sonar t, t-1, t-2, t-3 (cm, clipped at 200) | encoder rpm t, t-1 (from ticks per 100 ms, clipped at 150 rpm) | last action (L, R).
* **Action (2, in [-1, 1]):** signed PWM = round(a * 255) per side.
* **Reward:** w_progress * forward_speed / v_max  -  w_smooth * ||a_t - a_{t-1}||^2  -  10 on collision.
  Default weights: w_progress = 1.0, w_smooth = 0.05. Terminated on collision, truncated on timeout.
* **Domain randomization** (all default OFF; each independent, e.g. overrides={"dr": {"slip": True}}):
  sampled per episode in [sim/randomization.py](sim/randomization.py), with ranges in [configs/default.yaml](configs/default.yaml).
  - sonar_noise: noise scale 0.5–2.0, dropout probability 0–0.06, bias between -2 and 2 cm
  - beam_width: half-angle 10–20 degrees
  - motor_lag: time constant scaled by 0.6–1.8
  - motor_deadband: change of -20–20 PWM
  - slip: per-wheel traction loss up to 0.15 plus jitter of 0.03, invisible to the encoder
  - gain_mismatch: per-side gain scaled by 0.88–1.12
* Ground-truth pose is exposed as env.pose for debugging only, never in the observation.
* Encoder resolution is deliberately harsh and intended: 1 tick per 100 ms = 30 rpm (about 7% of the placeholder max speed per tick).

## Quick start

~~~bash
git clone https://github.com/Punyajain-cmd/uno-sim2real-rl.git
cd uno-sim2real-rl
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest                                   # 44 tests, ~5 s
python -m scripts.smoke_run --steps 20000 --episodes 50   # ~6 min on 8 CPU cores
python -m sysid.synthetic /tmp/synth                       # synthetic CSVs in the real log format
python -m sysid.fit_motor_model /tmp/synth/synthetic_floor_*.csv
~~~

## Layout

| Path | What |
|---|---|
| sim/config.py, configs/default.yaml | all parameters (dataclasses; YAML mirrors defaults, a test keeps them in sync) |
| sim/kinematics.py, motor.py, encoder.py | diff-drive kinematics; deadband + first-order lag + gain motor; single direction-blind encoder |
| sim/world.py, arenas.py | segment world (walls + oriented boxes), 5 arenas: open, sparse, cluttered (12 boxes), corridor (0.5 m ring), doorways (slalom) |
| sim/sonar.py | HC-SR04: 5 rays across the beam (min distance), Gaussian noise, dropouts to max range, specular/grazing loss, integer-cm quantisation |
| sim/randomization.py | per-episode domain randomization, one boolean per component in config |
| env/diffdrive_env.py | Gymnasium env (8-dim obs, 2-dim action) |
| baselines/rule_based.py, evaluate.py | rule-based avoider; per-arena evaluator |
| sysid/fit_motor_model.py, synthetic.py | motor-fit STUB + synthetic CSV generator |
| scripts/smoke_run.py | current training script: rule-based eval + short PPO training + eval of the PPO policy |
| results/smoke/ | recorded smoke-run log, JSON results and training curve |
| tests/ | pytest suite |
| train/ | empty (only .gitkeep); reserved for PPO training, which currently runs in scripts/smoke_run.py |
| export/ | empty (only .gitkeep); reserved for planned int8 quantization and export to C for the Uno |
| firmware/logger/ | empty (only .gitkeep); reserved for planned Arduino logging firmware (sensor and encoder logs for system ID) |

## Placeholder vs real

| Item | Status | Notes |
|---|---|---|
| Wheel diameter 65 mm, track 130 mm, footprint 150 x 120 mm, wheel width 26 mm | **PLACEHOLDER** | measure with calipers. Note: track + wheel width (156 mm) > chassis width (120 mm), so collisions use the 156 mm width (geometry.collision_width_m). |
| Motor max_rpm 120, deadband 70 PWM, tau 0.15 s, gains 1.0 / 0.93 | **PLACEHOLDER** | to be replaced by sysid/fit_motor_model.py output (needs your 6 CSVs). |
| Encoder: 20 slots, left wheel | slots **real** (from your build); side **PLACEHOLDER** | which wheel carries it is a guess. |
| Sonar: 15 deg half-angle, 2-400 cm, 10 Hz | **real** (HC-SR04 datasheet-typical) | 5 rays, noise sigma (0.3 cm + 1% of range), 2% dropout, 1 cm quantisation, 60 deg specular cut-off, 7 cm mount offset: **PLACEHOLDER** until measured against a known wall. |
| DR ranges | **PLACEHOLDER** | should be set from system-ID spread. |
| Arena layouts | design choice | sizes (3 x 2 m ... 4 x 2.4 m) are guesses; match them to the real test arenas before real trials. |
| Kinematics, raycasting, collision, Gymnasium API, tests | **real** (implemented and tested) | |
| Rule-based baseline thresholds (35 cm, 0.7 cruise, 0.6 turn) | **PLACEHOLDER** | not tuned. |
| Smoke-run numbers | **placeholder-model results** | not paper results. |

## Motor fit (stub)

sysid/fit_motor_model.py reads CSVs `t_ms,pwm,ticks,rpm,dist_cm` (50 Hz, PWM steps 0,80,120,160,200,255,160,0,-160,0, 3 s each)
and fits max_rpm, deadband_pwm, tau_s by least squares on windowed cumulative tick counts (the rpm column is too
coarse, 150 rpm per tick at 20 ms, and is not used). Verified on synthetic data only. Known gaps: one encoder
means only one wheel's gain x max_rpm is identified (swap the encoder and pass --other-side for the gain ratio);
no dead-time, load curve or battery sag; air-vs-floor runs are fit separately and the floor fit should be used.

## Not done in v1

No int8 quantisation / C export, no sonar latency or ping-pong echo / cross-talk, no encoder missed or double ticks,
no battery sag, no rotational scrub model for slip, no rendering, no comparison against real trial data.
