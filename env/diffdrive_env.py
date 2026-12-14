"""Gymnasium env: 8-dim observation / 2-dim action, matching the 8-32-32-2 MLP.

Observation (all in [-1, 1], float32), newest first:
  0..3  sonar readings at t, t-1, t-2, t-3      (cm, clipped to obs.sonar_norm_cm)
  4..5  encoder speed at t, t-1                  (rpm from ticks per control period, direction-blind)
  6..7  last action (left, right)
Action: 2 floats in [-1, 1] -> signed PWM = round(a * 255) per side.
Episode ends (terminated) on collision; truncated at timing.max_steps.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim.arenas import ARENA_NAMES, make_arena, sample_start_pose
from sim.config import SimConfig, load_config
from sim.encoder import ticks_to_rpm
from sim.randomization import sample_episode_params
from sim.robot import DiffDriveRobot
from sim.sonar import Sonar

OBS_DIM = 8
ACT_DIM = 2


def denorm_sonar_cm(o, cfg: SimConfig):
    return (np.asarray(o) + 1.0) * 0.5 * cfg.obs.sonar_norm_cm


class UnoDiffDriveEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, arenas=None, overrides=None):
        super().__init__()
        self.cfg = load_config(config, overrides)
        if arenas is None:
            arenas = ARENA_NAMES
        self.arena_names = [arenas] if isinstance(arenas, str) else list(arenas)
        for n in self.arena_names:
            make_arena(n)   # fail early on typos
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.robot = DiffDriveRobot(self.cfg)
        self.sonar = Sonar(self.cfg.sonar)
        self._sonar_hist = deque(maxlen=4)
        self._rpm_hist = deque(maxlen=2)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.world = None
        self.t = 0

    # ---- helpers -----------------------------------------------------------
    def _norm_sonar(self, cm):
        c = self.cfg.obs.sonar_norm_cm
        return 2.0 * min(cm, c) / c - 1.0

    def _norm_rpm(self, rpm):
        c = self.cfg.obs.rpm_norm
        return 2.0 * min(max(rpm, 0.0), c) / c - 1.0

    def _obs(self):
        o = np.array(list(self._sonar_hist) + list(self._rpm_hist) + list(self.last_action), dtype=np.float32)
        return np.clip(o, -1.0, 1.0)

    def _read_sonar(self):
        r = self.robot
        return self.sonar.measure(self.world, r.x, r.y, r.theta, self.np_random, r.params.sonar)

    # ---- gym API -----------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        name = options.get("arena") or self.arena_names[int(self.np_random.integers(len(self.arena_names)))]
        self.world = make_arena(name)
        g = self.cfg.geometry
        pose = options.get("pose") or sample_start_pose(
            self.world, self.np_random, g.footprint_length_m, g.collision_width_m, g.footprint_center_offset_m)
        params = sample_episode_params(self.cfg, self.np_random)
        self.robot.reset(self.world, pose, params, self.np_random)
        self.params = params
        self.t = 0
        self.last_action = np.zeros(2, dtype=np.float32)
        s0 = self._norm_sonar(self._read_sonar())
        self._sonar_hist.extend([s0] * 4)
        self._rpm_hist.extend([self._norm_rpm(0.0)] * 2)
        info = dict(arena=name, distance_m=0.0, collided=False, params=params.summary())
        return self._obs(), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        pwm = np.rint(a * self.cfg.motor.pwm_max).astype(int)
        res = self.robot.step(int(pwm[0]), int(pwm[1]), self.np_random)
        self.t += 1

        rpm = ticks_to_rpm(res["dticks"], self.cfg.timing.control_dt_s, self.cfg.encoder.slots)
        self._rpm_hist.appendleft(self._norm_rpm(rpm))
        self._sonar_hist.appendleft(self._norm_sonar(self._read_sonar()))

        rw = self.cfg.reward
        v_norm = res["forward_m"] / (self.cfg.v_max_mps * self.cfg.timing.control_dt_s)
        reward = rw.w_progress * v_norm - rw.w_smooth * float(np.sum((a - self.last_action) ** 2))
        terminated = bool(res["collided"])
        if terminated:
            reward -= rw.collision_penalty
        truncated = (not terminated) and self.t >= self.cfg.timing.max_steps
        self.last_action = a
        info = dict(arena=self.world.name, distance_m=res["path_m"], collided=terminated,
                    ticks=res["ticks"], rpm=rpm)
        return self._obs(), float(reward), terminated, truncated, info

    # ---- ground truth, for debugging / plots only (never in the observation) ----
    @property
    def pose(self):
        return self.robot.x, self.robot.y, self.robot.theta
