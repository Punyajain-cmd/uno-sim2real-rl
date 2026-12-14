"""Five fixed arena layouts. All metres; arena spans [0,W] x [0,H]."""
import functools

import numpy as np

from .kinematics import footprint_polygon
from .world import World


def _open():
    return World("open", 3.0, 2.0)


def _sparse():
    return World("sparse", 3.0, 2.0, [
        (0.9, 0.7, 0.25, 0.25, 0.3), (1.6, 1.4, 0.30, 0.20, -0.5),
        (2.2, 0.6, 0.20, 0.35, 0.0), (1.2, 1.65, 0.20, 0.20, 0.8)])


def _cluttered():
    """12 boxes, fixed seed, >= ~0.28 m gaps so the 0.16 m wide robot can always pass."""
    rng = np.random.default_rng(1234)
    W, H = 3.5, 2.5
    gap = 0.28
    placed = []  # (cx, cy, radius)
    boxes = []
    tries = 0
    while len(boxes) < 12 and tries < 5000:
        tries += 1
        bw, bh = rng.uniform(0.12, 0.28, 2)
        ang = rng.uniform(0, np.pi)
        r = 0.5 * np.hypot(bw, bh)
        cx, cy = rng.uniform(r + gap, W - r - gap), rng.uniform(r + gap, H - r - gap)
        if all(np.hypot(cx - px, cy - py) >= r + pr + gap for px, py, pr in placed):
            placed.append((cx, cy, r))
            boxes.append((cx, cy, bw, bh, ang))
    return World("cluttered", W, H, boxes)


def _corridor():
    """Ring corridor, 0.5 m wide: outer 4.0 x 2.4, inner block 3.0 x 1.4."""
    return World("corridor", 4.0, 2.4, [(2.0, 1.2, 3.0, 1.4, 0.0)])


def _doorways():
    """Two partition walls with 0.45 m doorways at opposite ends (slalom) + one pillar."""
    t, gap, H = 0.05, 0.45, 2.0
    solid = H - gap
    return World("doorways", 4.0, H, [
        (1.333, gap + solid / 2, t, solid, 0.0),   # solid y in [0.45, 2.0] -> doorway at bottom
        (2.667, solid / 2, t, solid, 0.0),         # solid y in [0, 1.55]   -> doorway at top
        (3.4, 1.0, 0.25, 0.25, 0.4)])


_BUILDERS = {"open": _open, "sparse": _sparse, "cluttered": _cluttered,
             "corridor": _corridor, "doorways": _doorways}
ARENA_NAMES = list(_BUILDERS)


@functools.lru_cache(maxsize=None)
def make_arena(name: str) -> World:
    if name not in _BUILDERS:
        raise KeyError(f"unknown arena {name!r}; choose from {ARENA_NAMES}")
    return _BUILDERS[name]()


def sample_start_pose(world: World, rng, length, width, center_offset=0.0, margin=0.10, max_tries=500):
    """Uniform random free pose whose footprint inflated by margin doesn't touch anything."""
    for _ in range(max_tries):
        x, y = rng.uniform(0, world.width), rng.uniform(0, world.height)
        th = rng.uniform(-np.pi, np.pi)
        poly = footprint_polygon(x, y, th, length + 2 * margin, width + 2 * margin, center_offset)
        if not world.collides(poly):
            return float(x), float(y), float(th)
    raise RuntimeError(f"no free start pose found in arena {world.name}")
