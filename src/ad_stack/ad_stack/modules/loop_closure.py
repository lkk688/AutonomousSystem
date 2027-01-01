"""Loop closure: which earlier keyframe shows the same place?

loop_closure: add(points, pose), then find() -> list of (index, yaw guess in radians)
"""
import numpy as np

from ..registry import register


@register('loop_closure', 'none')
class NoLoops:
    def add(self, points, pose):
        pass

    def find(self):
        return []


@register('loop_closure', 'distance')
class Distance:
    """Nearest earlier keyframe according to odometry. Fails once drift exceeds `radius`."""

    def __init__(self, radius=12.0, min_gap=50):
        self.radius, self.min_gap, self.poses = radius, min_gap, []

    def add(self, points, pose):
        self.poses.append(pose)

    def find(self):
        old = self.poses[:-self.min_gap]
        if not old:
            return []
        now = self.poses[-1]
        d = np.linalg.norm([(p[:3, 3] - now[:3, 3])[:2] for p in old], axis=1)
        i = int(d.argmin())
        if d[i] > self.radius:
            return []
        R = old[i][:3, :3].T @ now[:3, :3]
        return [(i, float(np.arctan2(R[1, 0], R[0, 0])))]


@register('loop_closure', 'scan_context')
class ScanContext:
    """Recognises places by appearance (Kim and Kim, IROS 2018), independent of drift.

    The descriptor is the maximum height in each ring and sector around the vehicle; turning
    the vehicle only shifts its columns.
    """

    def __init__(self, rings=20, sectors=60, max_range=80.0, threshold=0.25, candidates=10,
                 min_gap=50, height_offset=2.0):
        self.shape, self.range, self.th = (rings, sectors), max_range, threshold
        self.n, self.min_gap, self.z0 = candidates, min_gap, height_offset
        self.desc, self.keys = [], []

    def add(self, points, pose):
        nr, ns = self.shape
        r = np.hypot(points[:, 0], points[:, 1])
        ok = r < self.range
        ring = (r[ok] / self.range * nr).astype(int)
        sector = ((np.arctan2(points[ok, 1], points[ok, 0]) / (2 * np.pi) + 0.5) * ns).astype(int)
        d = np.zeros(self.shape)
        np.maximum.at(d, (ring, sector % ns), points[ok, 2] + self.z0)
        self.desc.append(d)
        self.keys.append((d > 0).mean(1))

    def find(self):
        n_old = len(self.desc) - self.min_gap
        if n_old <= 0:
            return []
        cur = self.desc[-1]
        near = np.argsort(np.linalg.norm(np.array(self.keys[:n_old]) - self.keys[-1], axis=1))
        found = []
        for i in near[:self.n]:
            dist = [self._distance(np.roll(cur, k, axis=1), self.desc[i])
                    for k in range(self.shape[1])]
            k = int(np.argmin(dist))
            found.append((dist[k], int(i), k * 2 * np.pi / self.shape[1]))
        dist, i, yaw = min(found)
        return [(i, float((yaw + np.pi) % (2 * np.pi) - np.pi))] if dist < self.th else []

    @staticmethod
    def _distance(a, b):
        na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
        ok = (na > 0) & (nb > 0)
        return 1 - ((a * b).sum(0)[ok] / (na * nb)[ok]).mean() if ok.any() else 1.0
