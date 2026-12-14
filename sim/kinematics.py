"""Differential-drive kinematics. Heading theta is CCW-positive; +y is the left side."""
import math

import numpy as np


def rpm_to_mps(rpm, wheel_diameter_m):
    return rpm * math.pi * wheel_diameter_m / 60.0


def mps_to_rpm(v, wheel_diameter_m):
    return v * 60.0 / (math.pi * wheel_diameter_m)


def wheel_to_body(v_left, v_right, track_m):
    """Wheel ground speeds [m/s] -> (forward speed v, yaw rate w)."""
    return 0.5 * (v_left + v_right), (v_right - v_left) / track_m


def body_to_wheel(v, w, track_m):
    return v - 0.5 * w * track_m, v + 0.5 * w * track_m


def integrate_pose(x, y, theta, v, w, dt):
    """Exact constant-twist integration over dt (arc, or line when w ~ 0)."""
    if abs(w) < 1e-9:
        return x + v * math.cos(theta) * dt, y + v * math.sin(theta) * dt, theta
    th2 = theta + w * dt
    r = v / w
    return x + r * (math.sin(th2) - math.sin(theta)), y + r * (math.cos(theta) - math.cos(th2)), th2


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def footprint_polygon(x, y, theta, length, width, center_offset=0.0):
    """4x2 corner array (CCW) of the chassis rectangle; pose is the axle midpoint."""
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[center_offset + hl, -hw], [center_offset + hl, hw],
                      [center_offset - hl, hw], [center_offset - hl, -hw]])
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])
