"""2D world made of line segments: boundary walls + (oriented) box obstacles."""
import math

import numpy as np


def box_corners(cx, cy, w, h, angle=0.0):
    hw, hh = w / 2.0, h / 2.0
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    c, s = math.cos(angle), math.sin(angle)
    return local @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def point_in_convex(pt, poly):
    """poly CCW corners (N,2)."""
    e = np.roll(poly, -1, axis=0) - poly
    r = pt[None, :] - poly
    return bool(np.all(_cross(e, r) >= 0.0))


class World:
    def __init__(self, name, width, height, boxes=()):
        """boxes: iterable of (cx, cy, w, h, angle). Arena spans [0,width] x [0,height]."""
        self.name = name
        self.width, self.height = float(width), float(height)
        self.boxes = [tuple(map(float, b)) + ((0.0,) if len(b) == 4 else ()) for b in boxes]
        self.box_polys = [box_corners(*b) for b in self.boxes]
        wall = box_corners(width / 2, height / 2, width, height)
        segs = [(wall[i], wall[(i + 1) % 4]) for i in range(4)]
        for poly in self.box_polys:
            segs += [(poly[i], poly[(i + 1) % 4]) for i in range(4)]
        self.segments = np.array(segs, dtype=float)       # (S,2,2)
        self.p0 = self.segments[:, 0, :]
        self.e = self.segments[:, 1, :] - self.segments[:, 0, :]
        self.e_len = np.linalg.norm(self.e, axis=1)

    # ---- queries -----------------------------------------------------------
    def in_bounds(self, x, y):
        return 0.0 < x < self.width and 0.0 < y < self.height

    def point_in_obstacle(self, pt):
        return any(point_in_convex(np.asarray(pt, float), p) for p in self.box_polys)

    def collides(self, poly: np.ndarray) -> bool:
        """True if the convex polygon (N,2) touches any wall/obstacle edge or lies inside one."""
        center = poly.mean(axis=0)
        if not self.in_bounds(*center) or self.point_in_obstacle(center):
            return True
        a = poly                                  # edge starts (N,2)
        b = np.roll(poly, -1, axis=0)             # edge ends
        ab = (b - a)[:, None, :]                  # (N,1,2)
        p = self.p0[None, :, :]                   # (1,S,2)
        q = (self.p0 + self.e)[None, :, :]
        d1 = _cross(ab, p - a[:, None, :])
        d2 = _cross(ab, q - a[:, None, :])
        pq = self.e[None, :, :]
        d3 = _cross(pq, a[:, None, :] - p)
        d4 = _cross(pq, b[:, None, :] - p)
        if np.any((d1 * d2 <= 0.0) & (d3 * d4 <= 0.0)):
            return True
        # an obstacle small enough to sit entirely inside the polygon crosses none of its edges
        inside = np.all(_cross(ab, self.p0[None, :, :] - a[:, None, :]) >= 0.0, axis=0)
        return bool(np.any(inside))

    def raycast(self, origin, angles):
        """Cast rays. Returns (distance_m (R,), cos_incidence (R,)); inf where nothing is hit."""
        angles = np.asarray(angles, dtype=float)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)       # (R,2)
        denom = d[:, None, 0] * self.e[None, :, 1] - d[:, None, 1] * self.e[None, :, 0]   # (R,S)
        op = self.p0 - np.asarray(origin, float)[None, :]                                  # (S,2)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (op[None, :, 0] * self.e[None, :, 1] - op[None, :, 1] * self.e[None, :, 0]) / denom
            u = (op[None, :, 0] * d[:, None, 1] - op[None, :, 1] * d[:, None, 0]) / denom
        ok = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t = np.where(ok, t, np.inf)
        idx = np.argmin(t, axis=1)
        r = np.arange(len(angles))
        dist = t[r, idx]
        cosinc = np.abs(denom[r, idx]) / self.e_len[idx]
        return dist, cosinc
