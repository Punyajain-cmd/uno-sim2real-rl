"""Rule-based avoider: cruise forward; spin away when the sonar reads below a threshold.

Uses only what the learned policy sees (the sonar entries of the observation).
A turn direction is picked at random when a turn starts and held until the reading
clears threshold + hysteresis (a single forward sonar gives no left/right information).
"""
import numpy as np


class RuleBasedAvoider:
    def __init__(self, cfg, threshold_cm=35.0, hysteresis_cm=10.0, cruise=0.7, turn=0.6,
                 median_filter=True, seed=0):
        self.cfg = cfg
        self.threshold_cm, self.hysteresis_cm = threshold_cm, hysteresis_cm
        self.cruise, self.turn = cruise, turn
        self.median_filter = median_filter
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.turning = False
        self.direction = 1.0

    def _sonar_cm(self, obs):
        s = (np.asarray(obs[:4], dtype=float) + 1.0) * 0.5 * self.cfg.obs.sonar_norm_cm
        return float(np.median(s[:3])) if self.median_filter else float(s[0])

    def act(self, obs, deterministic=True):
        d = self._sonar_cm(obs)
        if self.turning and d > self.threshold_cm + self.hysteresis_cm:
            self.turning = False
        elif not self.turning and d < self.threshold_cm:
            self.turning = True
            self.direction = 1.0 if self.rng.random() < 0.5 else -1.0
        if self.turning:
            return np.array([-self.direction * self.turn, self.direction * self.turn], dtype=np.float32)
        return np.array([self.cruise, self.cruise], dtype=np.float32)

    # SB3-style interface
    def predict(self, obs, deterministic=True):
        return self.act(obs), None
