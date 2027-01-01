"""Shared data types and geometry. Units: metres, seconds, radians."""
from dataclasses import dataclass, field

import numpy as np

# Ego vehicle: Lincoln MKZ. The reference point is the centre of the rear axle.
WHEELBASE = 2.85
FRONT = 3.96         # rear axle -> front bumper
REAR = 1.22          # rear axle -> rear bumper
WIDTH = 2.15         # including mirrors
MAX_STEER = 0.52     # at the front wheels
LIDAR_HEIGHT = 1.8
FUTURE_STEP = 0.5    # seconds between the points of a predicted path


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0


@dataclass
class Box:
    """Object footprint. (x, y) is the centre; the frame depends on context."""

    x: float
    y: float
    yaw: float
    length: float
    width: float
    height: float = 1.6
    vx: float = 0.0
    vy: float = 0.0
    id: int = -1
    z: float = 0.0            # height of the centre
    label: str = 'unknown'
    score: float = 1.0
    future: np.ndarray = field(default=None, compare=False, repr=False)   # see modules/prediction.py

    def motion(self, t):
        """Predicted x, y, vx, vy, yaw at the times t (seconds from now)."""
        t = np.asarray(t, float)
        if self.future is None:
            one = np.ones_like(t)
            return (self.x + self.vx * t, self.y + self.vy * t, self.vx * one, self.vy * one,
                    self.yaw * one)
        times = np.arange(len(self.future)) * FUTURE_STEP
        v = np.gradient(self.future, FUTURE_STEP, axis=0)
        turn = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        x, y, vx, vy = (np.interp(t, times, a) for a in (*self.future.T, *v.T))
        beyond = np.maximum(t - times[-1], 0)              # later: straight on
        return (x + vx * beyond, y + vy * beyond, vx, vy,
                self.yaw + np.interp(t, times, turn) - turn[0])

    def corners(self):
        a, b = self.length / 2, self.width / 2
        local = np.array([[a, b], [-a, b], [-a, -b], [a, -b]])
        return local @ rot(self.yaw).T + [self.x, self.y]


def ego_box(s):
    off = (FRONT - REAR) / 2
    return Box(s.x + off * np.cos(s.yaw), s.y + off * np.sin(s.yaw), s.yaw, FRONT + REAR, WIDTH)


def box_distance(a, b):
    """Gap between two rectangles; 0 when they overlap (separating axis test)."""
    ca, cb = a.corners(), b.corners()
    axes = np.vstack([rot(a.yaw).T, rot(b.yaw).T])
    pa, pb = ca @ axes.T, cb @ axes.T
    if np.all((pa.max(0) >= pb.min(0)) & (pb.max(0) >= pa.min(0))):
        return 0.0

    def point_to_edges(pts, poly):
        p, q = poly, np.roll(poly, -1, axis=0)
        e = q - p
        w = pts[:, None] - p[None]
        t = np.clip((w * e).sum(-1) / (e * e).sum(-1), 0, 1)
        return np.linalg.norm(w - t[..., None] * e, axis=-1).min()
    return float(min(point_to_edges(ca, cb), point_to_edges(cb, ca)))


class Path:
    """Polyline with heading and curvature, addressable in Frenet (s, d); d > 0 is left."""

    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]
        dx, dy = np.gradient(self.xy[:, 0], self.s), np.gradient(self.xy[:, 1], self.s)
        self.yaw = np.unwrap(np.arctan2(dy, dx))
        self.kappa = np.gradient(self.yaw, self.s)

    @classmethod
    def from_segments(cls, segments, step=0.5, blend=12.0):
        """Build a road from [length, curvature] pairs; curvature steps are blended."""
        k = np.concatenate([np.full(int(length / step), c) for length, c in segments])
        n = int(blend / step) | 1
        k = np.convolve(np.pad(k, n // 2, mode='edge'), np.ones(n) / n, 'valid')
        yaw = np.r_[0, np.cumsum(k * step)]
        mid = (yaw[1:] + yaw[:-1]) / 2
        steps = np.c_[np.cos(mid), np.sin(mid)] * step
        return cls(np.vstack([[0, 0], np.cumsum(steps, axis=0)]))

    @property
    def length(self):
        return self.s[-1]

    def project(self, x, y):
        """World point -> (s, d)."""
        delta = np.array([x, y]) - self.xy
        i = int(np.argmin((delta ** 2).sum(1)))
        c, s = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        along = delta[i, 0] * c + delta[i, 1] * s
        return float(self.s[i] + along), float(-delta[i, 0] * s + delta[i, 1] * c)

    def at(self, s):
        """Return x, y, yaw, kappa at arc length s (clamped to the path)."""
        return (np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1]),
                np.interp(s, self.s, self.yaw), np.interp(s, self.s, self.kappa))

    def to_xy(self, s, d):
        x, y, yaw, _ = self.at(s)
        return np.stack([x - d * np.sin(yaw), y + d * np.cos(yaw)], axis=-1)
