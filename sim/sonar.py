"""HC-SR04 model: multi-ray min-distance, Gaussian noise, dropouts, integer-cm quantisation."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SonarParams:
    half_angle_rad: float
    noise_scale: float = 1.0
    dropout_prob: float = 0.0
    bias_cm: float = 0.0


class Sonar:
    def __init__(self, cfg):
        self.cfg = cfg

    def nominal_params(self) -> SonarParams:
        c = self.cfg
        return SonarParams(math.radians(c.half_angle_deg), 1.0, c.dropout_prob, c.bias_cm)

    def ray_offsets(self, half_angle_rad):
        n = self.cfg.n_rays
        return np.zeros(1) if n == 1 else np.linspace(-half_angle_rad, half_angle_rad, n)

    def true_distance_cm(self, world, x, y, theta, half_angle_rad):
        """Noise-free: min over rays of the first hit; rays hitting at a grazing angle are lost.
        Returns inf when no echo returns."""
        c = self.cfg
        ox = x + c.mount_offset_m * math.cos(theta)
        oy = y + c.mount_offset_m * math.sin(theta)
        dist, cosinc = world.raycast((ox, oy), theta + self.ray_offsets(half_angle_rad))
        ok = cosinc >= math.cos(math.radians(c.max_incidence_deg))
        dist = np.where(ok, dist, np.inf)
        return float(dist.min()) * 100.0

    def measure(self, world, x, y, theta, rng, params: SonarParams = None) -> float:
        """One firmware-style reading in cm (what pulseIn()-based code would report)."""
        c = self.cfg
        p = params or self.nominal_params()
        d = self.true_distance_cm(world, x, y, theta, p.half_angle_rad)
        if not math.isfinite(d) or d > c.max_range_cm:
            return float(c.max_range_cm)           # no echo -> timeout -> max range
        if rng.random() < p.dropout_prob:
            return float(c.max_range_cm)
        d = max(d, c.min_range_cm)
        sigma = (c.noise_sigma_cm + c.noise_sigma_frac * d) * p.noise_scale
        d = d + p.bias_cm + rng.normal(0.0, sigma)
        if c.quantization_cm > 0:
            d = round(d / c.quantization_cm) * c.quantization_cm
        return float(min(max(d, c.min_range_cm), c.max_range_cm))
