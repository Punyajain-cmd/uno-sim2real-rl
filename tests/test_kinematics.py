import math

import numpy as np
import pytest

from sim.encoder import SingleEncoder, ticks_to_rpm
from sim.kinematics import (body_to_wheel, footprint_polygon, integrate_pose, mps_to_rpm, rpm_to_mps,
                            wheel_to_body, wrap_angle)
from sim.motor import MotorModel, first_order_response, steady_state_rpm


def test_straight_line():
    x, y, th = integrate_pose(0, 0, 0.0, 0.2, 0.0, 1.0)
    assert (x, y, th) == pytest.approx((0.2, 0.0, 0.0))
    x, y, th = integrate_pose(0, 0, math.pi / 2, 0.2, 0.0, 1.0)
    assert (x, y) == pytest.approx((0.0, 0.2), abs=1e-12)


def test_spin_in_place():
    v, w = wheel_to_body(-0.1, 0.1, 0.13)
    assert v == 0 and w == pytest.approx(0.2 / 0.13)
    x, y, th = integrate_pose(1, 2, 0, v, w, 0.5)
    assert (x, y) == pytest.approx((1, 2)) and th == pytest.approx(0.5 * w)


def test_quarter_circle_arc():
    # v=1, w=1 for pi/2 s -> quarter circle of radius 1: ends at (1, 1) heading pi/2
    x, y, th = integrate_pose(0, 0, 0, 1.0, 1.0, math.pi / 2)
    assert (x, y, th) == pytest.approx((1.0, 1.0, math.pi / 2))


def test_right_wheel_faster_turns_left():
    _, w = wheel_to_body(0.1, 0.2, 0.13)
    assert w > 0


def test_wheel_body_roundtrip_and_units():
    vl, vr = body_to_wheel(0.3, -0.7, 0.13)
    assert wheel_to_body(vl, vr, 0.13) == pytest.approx((0.3, -0.7))
    assert mps_to_rpm(rpm_to_mps(100.0, 0.065), 0.065) == pytest.approx(100.0)
    assert rpm_to_mps(60.0, 0.065) == pytest.approx(math.pi * 0.065)   # one rev per second
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi) or wrap_angle(3 * math.pi) == pytest.approx(math.pi)


def test_footprint_polygon():
    p = footprint_polygon(1.0, 2.0, 0.0, 0.15, 0.12)
    assert p.shape == (4, 2)
    assert p[:, 0].min() == pytest.approx(1.0 - 0.075) and p[:, 0].max() == pytest.approx(1.075)
    assert p[:, 1].min() == pytest.approx(2.0 - 0.06) and p[:, 1].max() == pytest.approx(2.06)
    p90 = footprint_polygon(0, 0, math.pi / 2, 0.15, 0.12)
    assert p90[:, 1].max() == pytest.approx(0.075)


def test_motor_deadband_and_max():
    assert steady_state_rpm(60, 120, 70) == 0.0
    assert steady_state_rpm(255, 120, 70) == pytest.approx(120.0)
    assert steady_state_rpm(-255, 120, 70, gain=0.9) == pytest.approx(-108.0)
    assert steady_state_rpm(162.5, 120, 70) == pytest.approx(60.0)


def test_motor_first_order_time_constant():
    m = MotorModel(120, 70, 0.15, 1.0, 1.0)
    for _ in range(int(0.15 / 0.001)):
        m.step(255, 255, 0.001)
    assert m.rpm[0] == pytest.approx(120 * (1 - math.exp(-1)), rel=0.01)
    for _ in range(3000):
        m.step(255, 255, 0.001)
    assert m.rpm[0] == pytest.approx(120, rel=0.01)


def test_motor_gain_mismatch_and_discretization_independent():
    m = MotorModel(120, 70, 0.15, 1.0, 0.9)
    for _ in range(500):
        m.step(200, 200, 0.02)
    assert m.rpm[1] / m.rpm[0] == pytest.approx(0.9, rel=1e-6)
    a = first_order_response(np.full(100, 255.0), 0.02, 120, 70, 0.15)
    b = first_order_response(np.full(1000, 255.0), 0.002, 120, 70, 0.15)
    assert a[50] == pytest.approx(b[500], rel=1e-6)    # exact discretisation


def test_single_encoder_counts_direction_blind():
    enc = SingleEncoder(20)
    enc.reset(None)  # phase 0
    n = sum(enc.advance(60.0, 0.01) for _ in range(100))     # 1 rev forward in 1 s
    assert n == 20
    n = sum(enc.advance(-60.0, 0.01) for _ in range(100))    # 1 rev backward counts as +20 too
    assert n == 20 and enc.ticks == 40
    assert enc.advance(0.0, 0.1) == 0


def test_ticks_to_rpm_matches_firmware_formula():
    # rpm = dticks*60000/(20*dt_ms); one tick in 100 ms = 30 rpm (the sim's resolution)
    assert ticks_to_rpm(1, 0.1, 20) == pytest.approx(30.0)
    assert ticks_to_rpm(1, 0.02, 20) == pytest.approx(150.0)
