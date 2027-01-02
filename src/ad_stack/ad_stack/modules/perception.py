"""Classical LiDAR perception: ground removal -> clustering -> box fitting -> tracking.

ground_removal: segment(points[N, 3]) -> bool mask, True = ground
clustering:     cluster(points[N, 3]) -> list of index arrays
association:    match(cost[T, D], gate) -> list of (track, detection)
tracker:        update(boxes, dt) -> list of Box with id and velocity
"""
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry import Box, FRONT, LIDAR_HEIGHT
from ..registry import build, register


# ---------------------------------------------------------------- ground removal
@register('ground_removal', 'height_threshold')
class HeightThreshold:
    """Everything below a fixed height is ground. Fails on slopes."""

    def __init__(self, sensor_height=LIDAR_HEIGHT, margin=0.25):
        self.z = -sensor_height + margin

    def segment(self, pts):
        return pts[:, 2] < self.z


@register('ground_removal', 'ransac')
class Ransac:
    """Fits one plane to random triplets (Fischler and Bolles, 1981), then refines it."""

    def __init__(self, iterations=60, threshold=0.2, max_slope_deg=15.0, seed=0):
        self.n, self.th = iterations, threshold
        self.min_nz = np.cos(np.radians(max_slope_deg))
        self.rng = np.random.default_rng(seed)

    def segment(self, pts):
        if len(pts) < 3:
            return np.zeros(len(pts), bool)
        # Scoring a subset is enough to rank hypotheses and keeps the cost bounded.
        sub = pts[self.rng.choice(len(pts), min(len(pts), 3000), replace=False)]
        a, b, c = sub[self.rng.integers(len(sub), size=(3, self.n))]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal, axis=1)
        ok = norm > 1e-6
        normal, a = normal[ok] / norm[ok, None], a[ok]
        ok = np.abs(normal[:, 2]) > self.min_nz
        normal, a = normal[ok], a[ok]
        if not len(normal):
            return np.zeros(len(pts), bool)
        dist = np.abs(sub @ normal.T - (normal * a).sum(1))
        best = int((dist < self.th).sum(0).argmax())
        inliers = sub[dist[:, best] < self.th]
        # Least-squares refinement: z = p0 x + p1 y + p2
        A = np.c_[inliers[:, :2], np.ones(len(inliers))]
        p = np.linalg.lstsq(A, inliers[:, 2], rcond=None)[0]
        # Points below the plane are reflections or noise, so drop them as well.
        return pts[:, 2] - (pts[:, :2] @ p[:2] + p[2]) < self.th


# -------------------------------------------------------------------- clustering
def _group(labels, min_points, max_points):
    order = np.argsort(labels, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1) if len(order) else []
    return [g for g in groups if min_points <= len(g) <= max_points]


@register('clustering', 'euclidean')
class Euclidean:
    """Connected components of the graph linking points closer than `tolerance`.

    Points are first merged into small voxels: nearby surfaces are so dense that the number
    of point pairs would otherwise explode.
    """

    def __init__(self, tolerance=1.0, voxel=0.2, min_points=5, max_points=20000):
        self.tol, self.voxel, self.lim = tolerance, voxel, (min_points, max_points)

    def cluster(self, pts):
        if not len(pts):
            return []
        cells, member = np.unique(np.floor(pts[:, :2] / self.voxel), axis=0, return_inverse=True)
        n = len(cells)
        pairs = cKDTree(cells * self.voxel).query_pairs(self.tol, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        return _group(connected_components(graph, directed=False)[1][member.ravel()], *self.lim)


@register('clustering', 'grid')
class Grid:
    """Labels connected cells of a bird's-eye-view occupancy grid. Cost is near constant."""

    def __init__(self, cell=0.5, extent=60.0, min_points=5, max_points=20000):
        self.cell, self.ext, self.lim = cell, extent, (min_points, max_points)

    def cluster(self, pts):
        keep = np.flatnonzero((np.abs(pts[:, :2]) < self.ext).all(1))
        if not len(keep):
            return []
        n = int(np.ceil(2 * self.ext / self.cell))
        ij = np.minimum(((pts[keep, :2] + self.ext) / self.cell).astype(int), n - 1)
        occupied = np.zeros((n, n), bool)
        occupied[ij[:, 0], ij[:, 1]] = True
        labels, _ = ndimage.label(occupied, structure=np.ones((3, 3)))
        return [keep[g] for g in _group(labels[ij[:, 0], ij[:, 1]], *self.lim)]


def fit_box(pts):
    """Search-based L-shape fitting with the closeness criterion (Zhang et al., IV 2017).

    A LiDAR sees one or two sides of a car. Minimum area cannot tell the sides of such an
    "L" from its diagonal, so prefer the heading that puts the points close to the edges.
    """
    ang = np.radians(np.arange(0, 90, 3))
    c, s = np.cos(ang), np.sin(ang)
    u = pts[:, :1] * c + pts[:, 1:2] * s
    w = -pts[:, :1] * s + pts[:, 1:2] * c
    lu, lw = np.ptp(u, axis=0), np.ptp(w, axis=0)
    du = np.minimum(u - u.min(0), u.max(0) - u)
    dw = np.minimum(w - w.min(0), w.max(0) - w)
    i = int(np.argmax((1 / np.maximum(np.minimum(du, dw), 0.05)).sum(0)))
    cu, cw = (u[:, i].max() + u[:, i].min()) / 2, (w[:, i].max() + w[:, i].min()) / 2
    x, y = cu * c[i] - cw * s[i], cu * s[i] + cw * c[i]
    length, width, yaw = lu[i], lw[i], ang[i]
    if width > length:
        length, width, yaw = width, length, yaw + np.pi / 2
    return Box(x, y, yaw, max(length, 0.3), max(width, 0.3), max(float(np.ptp(pts[:, 2])), 0.3),
               z=float(pts[:, 2].max() + pts[:, 2].min()) / 2)


def complete_car(b, length=4.5, width=1.8):
    """Extend a partly visible car to a typical size, away from the sensor at the origin.

    Far away only the rear is visible; the side appears later. Without a size prior the box
    centre then jumps by about 2 m, which the tracker mistakes for motion.
    """
    if not 1.2 <= b.length <= 6.0 or b.width > 2.6 or b.height < 0.5:
        return b                                          # not car sized
    along = np.array([np.cos(b.yaw), np.sin(b.yaw)])
    across = np.array([-along[1], along[0]])
    centre = np.array([b.x, b.y])
    ray = centre / max(np.linalg.norm(centre), 1e-6)
    size, yaw = [b.length, b.width], b.yaw
    # A short face seen head-on is the front or rear, so the car extends behind it.
    if b.length < 2.4 and abs(ray @ across) > 0.7:
        along, across, size, yaw = across, -along, size[::-1], yaw + np.pi / 2
    for axis, seen, full in ((along, size[0], length), (across, size[1], width)):
        if seen < full:
            centre = centre + axis * np.sign(ray @ axis) * (full - seen) / 2
    return replace(b, x=centre[0], y=centre[1], yaw=yaw, length=max(size[0], length),
                   width=max(size[1], width))


class LidarDetector:
    """Runs the three detection stages configured in YAML. Boxes are in the sensor frame."""

    def __init__(self, stack, max_size=12.0):
        self.ground = build('ground_removal', stack['ground_removal'])
        self.clustering = build('clustering', stack['clustering'])
        self.max_size = max_size

    def detect(self, pts):
        obstacles = pts[~self.ground.segment(pts)]
        boxes = [complete_car(fit_box(obstacles[i])) for i in self.clustering.cluster(obstacles)]
        return [b for b in boxes if b.length < self.max_size]


# ---------------------------------------------------------- association, tracking
@register('association', 'nearest')
class Nearest:
    """Greedy: repeatedly take the closest remaining pair."""

    def match(self, cost, gate):
        out, cost = [], cost.copy()
        while cost.size and cost.min() < gate:
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            out.append((int(i), int(j)))
            cost[i, :] = cost[:, j] = np.inf
        return out


@register('association', 'hungarian')
class Hungarian:
    """Globally optimal assignment (Kuhn-Munkres)."""

    def match(self, cost, gate):
        if not cost.size:
            return []
        rows, cols = linear_sum_assignment(np.minimum(cost, gate * 10))
        return [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < gate]


@register('tracker', 'none')
class NoTracker:
    """Passes detections through: no ids, no velocity."""

    def update(self, boxes, dt):
        return boxes


@register('tracker', 'kalman')
class KalmanTracker:
    """One constant-velocity Kalman filter per object, state [x, y, vx, vy]."""

    def __init__(self, association='hungarian', gate=2.5, min_hits=3, max_misses=5,
                 sigma_accel=1.5, sigma_pos=0.4, min_speed=0.6):
        self.assoc = build('association', association)
        self.gate, self.min_hits, self.max_misses = gate, min_hits, max_misses
        self.qa, self.R = sigma_accel ** 2, np.eye(2) * sigma_pos ** 2
        self.min_speed = min_speed        # slower objects are reported as static
        self.tracks, self.next_id = [], 0

    def update(self, boxes, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.vstack([np.eye(2) * dt ** 2 / 2, np.eye(2) * dt])
        for t in self.tracks:
            t['x'] = F @ t['x']
            t['P'] = F @ t['P'] @ F.T + G @ G.T * self.qa

        z = np.array([[b.x, b.y] for b in boxes]).reshape(-1, 2)
        pred = np.array([t['x'][:2] for t in self.tracks]).reshape(-1, 2)
        pairs = self.assoc.match(np.linalg.norm(pred[:, None] - z[None], axis=-1), self.gate)

        H = np.eye(2, 4)
        for i, j in pairs:
            t = self.tracks[i]
            K = t['P'] @ H.T @ np.linalg.inv(H @ t['P'] @ H.T + self.R)
            t['x'] = t['x'] + K @ (z[j] - t['x'][:2])
            t['P'] = (np.eye(4) - K @ H) @ t['P']
            t['box'], t['hits'], t['misses'] = boxes[j], t['hits'] + 1, 0
        matched_t, matched_d = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t['misses'] += 1
        self.tracks = [t for t in self.tracks if t['misses'] <= self.max_misses]
        for j, b in enumerate(boxes):
            if j not in matched_d:
                self.tracks.append({'x': np.array([b.x, b.y, 0, 0], float),
                                    'P': np.diag([0.5, 0.5, 25, 25]), 'box': b,
                                    'hits': 1, 'misses': 0, 'id': self.next_id})
                self.next_id += 1

        out = []
        for t in self.tracks:
            if t['hits'] >= self.min_hits:
                b, (x, y, vx, vy) = t['box'], t['x']
                if np.hypot(vx, vy) < self.min_speed:
                    vx = vy = 0.0
                out.append(replace(b, x=x, y=y, vx=vx, vy=vy, id=t['id']))
        return out


class CorridorGuard:
    """Something stands in the way, whatever it is. Networks only find what looks like their training data; the flat
    back of a truck that fills the view may not. This looks for LiDAR points above the road where the car is going, and
    adds a box for those that belong to no detection. Heights count from the road, which may rise ahead: the
    lowest points of each metre give its height, as long as it climbs no faster than `slope`."""

    def __init__(self, half_width=1.1, reach=30.0, low=0.35, high=2.5, min_points=8, step=0.5,
                 slope=0.06):
        self.slope = slope
        self.half_width, self.reach, self.low, self.high = half_width, reach, low, high
        self.min_points, self.step = min_points, step

    def add(self, points, boxes, path=None):
        """points [N, 3+] in the axes of the car, heights above the road. path [M, 2]: where the car is going, in the
        same axes; straight ahead without it. Returns boxes, and one more if needed."""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        ahead = (x > FRONT + 0.2) & (x < self.reach) & (z < self.high + self.slope * self.reach)
        x, y, z = x[ahead], y[ahead], z[ahead]
        if path is not None and len(path) > 1 and len(x):
            off, _ = cKDTree(path).query(np.c_[x, y], distance_upper_bound=self.half_width)
            on = np.isfinite(off)
        else:
            on = np.abs(y) < self.half_width
        x, y, z = x[on], y[on], z[on]
        z = z - self._road(x, z)
        high = (z > self.low) & (z < self.high)
        x, y = x[high], y[high]
        for b in boxes:
            c, s = np.cos(b.yaw), np.sin(b.yaw)
            along, across = (x - b.x) * c + (y - b.y) * s, (y - b.y) * c - (x - b.x) * s
            free = (np.abs(along) > b.length / 2 + 0.7) | (np.abs(across) > b.width / 2 + 0.5)
            x, y = x[free], y[free]
        if len(x) < self.min_points:
            return boxes
        cell = (x / self.step).astype(int)
        count = np.bincount(cell)
        full = np.flatnonzero(count + np.r_[count[1:], 0] >= self.min_points)
        if not len(full):
            return boxes
        mine = (cell == full[0]) | (cell == full[0] + 1)
        near, side = float(x[mine].min()), y[mine]
        return list(boxes) + [Box(near + 1.0, float(side.min() + side.max()) / 2, 0.0, 2.0,
                                  float(max(np.ptp(side), 0.5)), 1.6, z=0.8)]

    def _road(self, x, z):
        """Height of the road at each x. A wall has no low points, and a road does not climb like one."""
        height, last, out = 0.0, FRONT, np.zeros(len(x))
        metre = x.astype(int)
        for m in np.unique(metre):
            mine = metre == m
            limit = self.slope * (m + 0.5 - last)
            height += float(np.clip(np.percentile(z[mine], 10) - height, -limit, limit))
            out[mine], last = height, m + 0.5
        return out
