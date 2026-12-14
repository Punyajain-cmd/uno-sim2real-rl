"""Config-driven motor model: deadband + max RPM + first-order lag + per-side gain.

steady_state_rpm(pwm) = sign(pwm) * gain * max_rpm * max(|pwm| - deadband, 0) / (pwm_max - deadband)
d(rpm)/dt = (steady_state_rpm - rpm) / tau        (exact discretisation)

The same functions are used by sysid/fit_motor_model.py, so the fit and the
simulator can't disagree about the model structure.
"""
import math

import numpy as np


def steady_state_rpm(pwm, max_rpm, deadband_pwm, pwm_max=255.0, gain=1.0):
    pwm = np.asarray(pwm, dtype=float)
    span = max(pwm_max - deadband_pwm, 1e-6)
    return np.sign(pwm) * gain * max_rpm * np.clip(np.abs(pwm) - deadband_pwm, 0.0, None) / span


def first_order_response(pwm_seq, dt, max_rpm, deadband_pwm, tau_s, gain=1.0, w0=0.0, pwm_max=255.0):
    """Signed wheel rpm at each sample *before* the pwm of that sample takes effect."""
    pwm_seq = np.asarray(pwm_seq, dtype=float)
    target = steady_state_rpm(pwm_seq, max_rpm, deadband_pwm, pwm_max, gain)
    alpha = 1.0 - math.exp(-dt / max(tau_s, 1e-6))
    out = np.empty_like(target)
    w = w0
    for i, tgt in enumerate(target):
        out[i] = w
        w = w + alpha * (tgt - w)
    return out


class MotorModel:
    """Two motors (left, right) sharing max_rpm / deadband / tau, with per-side gain."""

    def __init__(self, max_rpm, deadband_pwm, tau_s, gain_left=1.0, gain_right=1.0, pwm_max=255):
        self.max_rpm = float(max_rpm)
        self.deadband_pwm = float(deadband_pwm)
        self.tau_s = float(tau_s)
        self.gains = np.array([gain_left, gain_right], dtype=float)
        self.pwm_max = float(pwm_max)
        self.rpm = np.zeros(2)

    @classmethod
    def from_cfg(cls, m):
        return cls(m.max_rpm, m.deadband_pwm, m.tau_s, m.gain_left, m.gain_right, m.pwm_max)

    def reset(self):
        self.rpm = np.zeros(2)

    def target_rpm(self, pwm_left, pwm_right):
        return steady_state_rpm(np.array([pwm_left, pwm_right]), self.max_rpm,
                                self.deadband_pwm, self.pwm_max, self.gains)

    def step(self, pwm_left, pwm_right, dt):
        alpha = 1.0 - math.exp(-dt / max(self.tau_s, 1e-6))
        self.rpm = self.rpm + alpha * (self.target_rpm(pwm_left, pwm_right) - self.rpm)
        return self.rpm
