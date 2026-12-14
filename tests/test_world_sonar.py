import math

import numpy as np
import pytest

from sim.arenas import ARENA_NAMES, make_arena, sample_start_pose
from sim.config import SonarCfg
from sim.kinematics import footprint_polygon
from sim.sonar import Sonar, SonarParams
from sim.world import World


def test_raycast_hits_wall_and_box():
    w = World("t", 3.0, 2.0, [(2.0, 1.0, 0.2, 0.2, 0.0)])
    d, c = w.raycast((0.5, 1.0), [0.0, math.pi, math.pi / 2])
    assert d[0] == pytest.approx(1.4)            # box face at x=1.9
    assert d[1] == pytest.approx(0.5)            # left wall
    assert d[2] == pytest.approx(1.0)            # top wall
    assert c == pytest.approx([1.0, 1.0, 1.0])   # normal incidence


def test_raycast_incidence_and_miss():
    w = World("t", 3.0, 2.0)
    d, c = w.raycast((1.5, 1.0), [math.radians(45)])
    assert c[0] == pytest.approx(math.cos(math.radians(45)))
    w2 = World("t", 3.0, 2.0, [(2.0, 1.0, 0.2, 0.2, 0.0)])
    d, _ = w2.raycast((0.5, 1.0), [math.radians(20)])   # passes above/below the box? hits wall at x=3
    assert np.isfinite(d[0])


def test_collision_detection():
    w = World("t", 3.0, 2.0, [(2.0, 1.0, 0.2, 0.2, 0.0)])
    free = footprint_polygon(1.0, 1.0, 0.0, 0.15, 0.12)
    assert not w.collides(free)
    touching_wall = footprint_polygon(0.05, 1.0, 0.0, 0.15, 0.12)   # sticks out through x=0
    assert w.collides(touching_wall)
    into_box = footprint_polygon(1.88, 1.0, 0.0, 0.15, 0.12)         # nose at 1.955 > 1.9
    assert w.collides(into_box)
    inside_box = footprint_polygon(2.0, 1.0, 0.0, 0.05, 0.05)        # fully inside the box
    assert w.collides(inside_box)


def test_tiny_obstacle_inside_footprint_is_a_collision():
    w = World("t", 3.0, 2.0, [(1.0, 1.0, 0.04, 0.04, 0.0)])
    assert w.collides(footprint_polygon(1.0, 1.0, 0.3, 0.15, 0.12))
    assert not w.collides(footprint_polygon(1.5, 1.0, 0.3, 0.15, 0.12))


def _cfg(**kw):
    base = dict(noise_sigma_cm=0.0, noise_sigma_frac=0.0, dropout_prob=0.0, quantization_cm=0.0)
    base.update(kw)
    return SonarCfg(**base)


def test_sonar_ideal_reading_and_mount_offset():
    s = Sonar(_cfg())
    w = World("t", 3.0, 2.0)
    rng = np.random.default_rng(0)
    # axle at x=1.0, sensor 7 cm ahead -> wall at 3.0 is 1.93 m away
    assert s.measure(w, 1.0, 1.0, 0.0, rng) == pytest.approx(193.0)


def test_sonar_min_over_rays_sees_off_axis_obstacle():
    w = World("t", 3.0, 2.0, [(1.5, 1.0 + 0.3, 0.1, 0.2, 0.0)])     # box edge ~ at y=1.2..1.4, x=1.45..1.55
    rng = np.random.default_rng(0)
    one = Sonar(_cfg(n_rays=1)).measure(w, 0.5, 1.0, 0.0, rng)
    five = Sonar(_cfg(n_rays=5)).measure(w, 0.5, 1.0, 0.0, rng)
    assert one > 200 and five < one      # centre ray misses; side rays catch the box
    # narrower beam misses it
    narrow = Sonar(_cfg(n_rays=5)).measure(w, 0.5, 1.0, 0.0, rng, SonarParams(math.radians(2.0)))
    assert narrow == pytest.approx(one)


def test_sonar_max_range_min_range_and_grazing():
    s = Sonar(_cfg(max_range_cm=100.0))
    rng = np.random.default_rng(0)
    assert s.measure(World("t", 5.0, 2.0), 1.0, 1.0, 0.0, rng) == 100.0       # beyond max -> max range
    assert Sonar(_cfg()).measure(World("t", 3.0, 2.0), 2.92, 1.0, 0.0, rng) == pytest.approx(2.0)  # 1 cm -> clipped
    # grazing incidence (80 deg to the wall normal) -> echo lost -> max range
    g = Sonar(_cfg(n_rays=1, max_incidence_deg=60.0))
    w = World("t", 3.0, 2.0)
    assert g.measure(w, 2.8, 0.2, math.radians(80), rng) == 400.0     # hits right wall at 80 deg off-normal
    assert Sonar(_cfg(n_rays=1, max_incidence_deg=85.0)).measure(w, 2.8, 0.2, math.radians(80), rng) < 400.0


def test_sonar_noise_dropout_quantization_statistics():
    w = World("t", 3.0, 2.0)
    rng = np.random.default_rng(1)
    s = Sonar(_cfg(noise_sigma_cm=2.0, quantization_cm=0.0))
    xs = np.array([s.measure(w, 1.0, 1.0, 0.0, rng) for _ in range(4000)])
    assert xs.mean() == pytest.approx(193.0, abs=0.2) and xs.std() == pytest.approx(2.0, rel=0.1)
    sd = Sonar(_cfg(dropout_prob=0.1))
    ys = np.array([sd.measure(w, 1.0, 1.0, 0.0, rng) for _ in range(4000)])
    assert (ys == 400.0).mean() == pytest.approx(0.1, abs=0.02)
    sq = Sonar(_cfg(noise_sigma_cm=2.0, quantization_cm=1.0))
    zs = np.array([sq.measure(w, 1.0, 1.0, 0.0, rng) for _ in range(200)])
    assert np.all(zs == np.round(zs))
    # noise_scale param scales the std
    z2 = np.array([s.measure(w, 1.0, 1.0, 0.0, rng, SonarParams(math.radians(15), noise_scale=2.0)) for _ in range(4000)])
    assert z2.std() == pytest.approx(4.0, rel=0.1)


def test_arenas_build_and_start_poses_are_free():
    assert len(ARENA_NAMES) == 5 and {"cluttered", "corridor"} <= set(ARENA_NAMES)
    rng = np.random.default_rng(0)
    for n in ARENA_NAMES:
        world = make_arena(n)
        for _ in range(20):
            x, y, th = sample_start_pose(world, rng, 0.15, 0.156)
            assert not world.collides(footprint_polygon(x, y, th, 0.15, 0.156))
    assert len(make_arena("cluttered").boxes) >= 10
