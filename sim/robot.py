"""Robot plant: motors -> wheel speeds (with slip) -> pose, collision, single encoder."""
import math

import numpy as np

from .encoder import SingleEncoder
from .kinematics import footprint_polygon, integrate_pose, rpm_to_mps, wheel_to_body


class DiffDriveRobot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.encoder = SingleEncoder(cfg.encoder.slots)
        self.enc_idx = 0 if cfg.encoder.side == "left" else 1

    def reset(self, world, pose, params, rng):
        self.world = world
        self.x, self.y, self.theta = pose
        self.params = params
        self.motor = params.motor
        self.motor.reset()
        self.encoder.reset(rng)
        self.collided = False
        self.path_m = 0.0

    def footprint(self):
        g = self.cfg.geometry
        return footprint_polygon(self.x, self.y, self.theta, g.footprint_length_m,
                                 g.collision_width_m, g.footprint_center_offset_m)

    def step(self, pwm_left: int, pwm_right: int, rng) -> dict:
        """Advance one control period (n physics substeps). Stops integrating on collision."""
        g, t, p = self.cfg.geometry, self.cfg.timing, self.params
        dt = t.physics_dt_s
        pwm_max = self.cfg.motor.pwm_max
        pwm_left = int(np.clip(pwm_left, -pwm_max, pwm_max))
        pwm_right = int(np.clip(pwm_right, -pwm_max, pwm_max))
        dticks = 0
        forward_m = 0.0
        yaw0 = self.theta
        for _ in range(self.cfg.substeps):
            rpm = self.motor.step(pwm_left, pwm_right, dt)
            dticks += self.encoder.advance(rpm[self.enc_idx], dt)     # encoder sees wheel rotation, not slip
            v = rpm_to_mps(rpm, g.wheel_diameter_m)
            sl = p.slip_left + (rng.normal(0.0, p.slip_jitter) if p.slip_jitter else 0.0)
            sr = p.slip_right + (rng.normal(0.0, p.slip_jitter) if p.slip_jitter else 0.0)
            v_l = v[0] * (1.0 - min(max(sl, 0.0), 0.9))
            v_r = v[1] * (1.0 - min(max(sr, 0.0), 0.9))
            vb, wb = wheel_to_body(v_l, v_r, g.track_m)
            nx, ny, nth = integrate_pose(self.x, self.y, self.theta, vb, wb, dt)
            self.path_m += math.hypot(nx - self.x, ny - self.y)
            forward_m += vb * dt
            self.x, self.y, self.theta = nx, ny, nth
            if self.world.collides(self.footprint()):
                self.collided = True
                break
        return dict(dticks=dticks, forward_m=forward_m, collided=self.collided,
                    yaw_delta=self.theta - yaw0, path_m=self.path_m, ticks=self.encoder.ticks)
