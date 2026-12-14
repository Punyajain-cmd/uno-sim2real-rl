"""Per-episode parameter sampling. Each DR component is independently toggled in cfg.dr."""
from dataclasses import dataclass

import math

from .motor import MotorModel
from .sonar import SonarParams


@dataclass
class EpisodeParams:
    motor: MotorModel
    sonar: SonarParams
    slip_left: float = 0.0
    slip_right: float = 0.0
    slip_jitter: float = 0.0

    def summary(self) -> dict:
        return dict(tau_s=self.motor.tau_s, deadband_pwm=self.motor.deadband_pwm,
                    gain_left=float(self.motor.gains[0]), gain_right=float(self.motor.gains[1]),
                    slip_left=self.slip_left, slip_right=self.slip_right,
                    half_angle_deg=math.degrees(self.sonar.half_angle_rad),
                    noise_scale=self.sonar.noise_scale, dropout_prob=self.sonar.dropout_prob,
                    bias_cm=self.sonar.bias_cm)


def sample_episode_params(cfg, rng) -> EpisodeParams:
    m, s, dr = cfg.motor, cfg.sonar, cfg.dr
    u = lambda lo_hi: rng.uniform(*lo_hi)

    tau = m.tau_s * (u(dr.tau_scale_range) if dr.motor_lag else 1.0)
    db = m.deadband_pwm + (u(dr.deadband_delta_range_pwm) if dr.motor_deadband else 0.0)
    db = min(max(db, 0.0), m.pwm_max - 10.0)
    gl, gr = m.gain_left, m.gain_right
    if dr.gain_mismatch:
        gl, gr = gl * u(dr.gain_scale_range), gr * u(dr.gain_scale_range)
    motor = MotorModel(m.max_rpm, db, tau, gl, gr, m.pwm_max)

    half = math.radians(u(dr.half_angle_range_deg)) if dr.beam_width else math.radians(s.half_angle_deg)
    if dr.sonar_noise:
        sp = SonarParams(half, u(dr.sonar_noise_scale_range), u(dr.dropout_prob_range), u(dr.sonar_bias_range_cm))
    else:
        sp = SonarParams(half, 1.0, s.dropout_prob, s.bias_cm)

    if dr.slip:
        return EpisodeParams(motor, sp, rng.uniform(0, dr.slip_max), rng.uniform(0, dr.slip_max), dr.slip_jitter)
    return EpisodeParams(motor, sp)
