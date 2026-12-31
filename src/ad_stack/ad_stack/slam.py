"""LiDAR odometry, loop closure and pose-graph optimisation built from registry modules."""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from . import modules  # noqa: F401
from . import se3
from .modules.registration import PointMap, downsample
from .registry import build

DEFAULTS = {
    'registration': 'icp_plane',
    'loop_closure': 'none',
    'deskew': True,               # undo motion distortion within one sweep
    'map_resolution': 0.4,        # m, density of the local map
    'scan_resolution': 1.2,       # m, density of the points being matched
    'min_range': 3.0,
    'max_range': 80.0,
    'keyframe_distance': 2.0,     # m
    'max_drift': 0.05,            # loops implying more drift than this are rejected
}


def options(cfg):
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown slam entries {sorted(unknown)}; expected {sorted(DEFAULTS)}')
    return {**DEFAULTS, **cfg}


def deskew(pts, times, motion):
    """Move every point to the middle of the sweep, assuming constant velocity.

    times: 0 at the start of the sweep and 1 at the end; motion: pose change per sweep.
    """
    xi = se3.log(motion)
    bins = np.linspace(0, 1, 21)
    which = np.clip(np.digitize(times, bins) - 1, 0, 19)
    T = np.stack([se3.exp(xi * (b + 0.025 - 0.5)) for b in bins[:-1]])
    return np.einsum('nij,nj->ni', T[which, :3, :3], pts) + T[which, :3, 3]


class PoseGraph:
    """Gauss-Newton on SE(3). Edges are (i, j, measured T_i^-1 T_j, information weight)."""

    def __init__(self):
        self.edges = []

    def add(self, i, j, T, weight, robust=False):
        self.edges.append((i, j, T, weight, robust))

    def optimize(self, poses, iterations=15):
        poses, n = [p.copy() for p in poses], len(poses)
        for _ in range(iterations):
            rows, cols, vals, b = [], [], [], np.zeros(6 * n)
            for i, j, Z, weight, robust in self.edges:
                Tij = se3.inv(poses[i]) @ poses[j]
                e = se3.log(se3.inv(Z) @ Tij)
                if robust:                # Cauchy kernel: soften loops that disagree
                    weight = weight / (1 + weight * (e @ e) / 100)
                Ji, Jj = -se3.adjoint(se3.inv(Tij)), np.eye(6)
                for a, Ja in ((i, Ji), (j, Jj)):
                    b[6 * a:6 * a + 6] -= weight * Ja.T @ e
                    for c, Jc in ((i, Ji), (j, Jj)):
                        r, k = np.mgrid[6 * a:6 * a + 6, 6 * c:6 * c + 6]
                        rows.append(r.ravel())
                        cols.append(k.ravel())
                        vals.append((weight * Ja.T @ Jc).ravel())
            anchor = np.arange(6)         # the first pose is fixed
            H = coo_matrix((np.r_[np.concatenate(vals), np.full(6, 1e9)],
                            (np.r_[np.concatenate(rows), anchor],
                             np.r_[np.concatenate(cols), anchor])), shape=(6 * n, 6 * n))
            dx = spsolve(H.tocsc(), b).reshape(n, 6)
            poses = [se3.normalize(p @ se3.exp(d)) for p, d in zip(poses, dx)]
            if np.abs(dx).max() < 1e-4:
                break
        return poses


class Slam:
    """Call process() once per sweep; trajectory() returns the current best poses."""

    def __init__(self, cfg=None):
        self.cfg = options(cfg or {})
        self.reg = build('registration', self.cfg['registration'])
        self.verify = build('registration', 'icp_plane')
        self.loops = build('loop_closure', self.cfg['loop_closure'])
        self.map = PointMap(self.cfg['map_resolution'], self.cfg['max_range'] + 10)
        self.odom, self.runtime = [], []
        self.keys, self.key_points, self.key_poses = [], [], []
        self.graph, self.accepted = PoseGraph(), []
        self.sq_dev, self.n_dev = 1.0, 1
        self.last_loop = -10

    def process(self, pts, times=None):
        """pts: [N, 3] in the sensor or vehicle frame. Returns the odometry pose."""
        t0, c = time.perf_counter(), self.cfg
        motion = se3.inv(self.odom[-2]) @ self.odom[-1] if len(self.odom) > 1 else np.eye(4)
        r2 = (pts ** 2).sum(1)
        ok = (r2 > c['min_range'] ** 2) & (r2 < c['max_range'] ** 2)
        pts = pts[ok]
        if c['deskew'] and times is not None:
            pts = deskew(pts, times[ok], motion)
        dense = downsample(pts, c['map_resolution'])
        pose = np.eye(4)
        if self.odom:
            guess = self.odom[-1] @ motion
            # Search radius follows the recent prediction error (idea from KISS-ICP).
            max_dist = float(np.clip(3 * np.sqrt(self.sq_dev / self.n_dev), 0.6, 3.0))
            pose = self.reg.align(downsample(dense, c['scan_resolution']), self.map, guess,
                                  max_dist)
            err = se3.inv(guess) @ pose
            dev = np.linalg.norm(err[:3, 3]) + 2 * 50 * np.sin(se3.angle(err) / 2)
            self.sq_dev, self.n_dev = self.sq_dev + dev ** 2, self.n_dev + 1
        self.odom.append(pose)
        self.map.add(se3.apply(pose, dense), pose[:3, 3])
        self._keyframe(dense, pose)
        self.runtime.append((time.perf_counter() - t0) * 1e3)
        return pose

    def _keyframe(self, dense, pose):
        if self.keys:
            step = se3.inv(self.odom[self.keys[-1]]) @ pose
            if np.linalg.norm(step[:3, 3]) < self.cfg['keyframe_distance']:
                return
            self.graph.add(len(self.keys) - 1, len(self.keys), step, 100.0)
            self.key_poses.append(se3.normalize(self.key_poses[-1] @ step))
        else:
            self.key_poses.append(pose)
        self.keys.append(len(self.odom) - 1)
        self.key_points.append(dense)
        self.loops.add(dense, self.key_poses[-1])
        k = len(self.keys) - 1
        if k - self.last_loop < 5:
            return
        for i, yaw in self.loops.find():
            T = self._verify(i, k, yaw)
            if T is not None and self._consistent(i, k, T):
                self.graph.add(i, k, T, 50.0, robust=True)
                self.accepted.append((self.keys[i], self.keys[k]))
                self.key_poses = self.graph.optimize(self.key_poses)
                self.last_loop = k

    def _verify(self, i, k, yaw):
        """Register keyframe k against the submap around i; None when they do not fit."""
        target = PointMap(self.cfg['map_resolution'])
        for j in range(max(0, i - 5), min(k, i + 6)):
            rel = se3.inv(self.key_poses[i]) @ self.key_poses[j]
            target.add(se3.apply(rel, self.key_points[j]))
        src = downsample(self.key_points[k], 1.0)
        T = se3.from_rpy(0, 0, 0, 0, 0, np.degrees(yaw))
        for max_dist in (6.0, 2.0, 0.7):
            T = self.verify.align(src, target, T, max_dist)
        d, _ = target.tree.query(se3.apply(T, src), distance_upper_bound=0.6)
        return T if np.isfinite(d).mean() > 0.6 and np.linalg.norm(T[:3, 3]) < 20 else None

    def _consistent(self, i, k, T):
        """Would this loop imply more drift than odometry can have since keyframe i?

        Similar-looking places pass the scan match, and one wrong loop ruins the map.
        """
        gap = se3.inv(T) @ se3.inv(self.key_poses[i]) @ self.key_poses[k]
        travelled = (k - i) * self.cfg['keyframe_distance']
        return np.linalg.norm(gap[:3, 3]) < 2.0 + self.cfg['max_drift'] * travelled

    def trajectory(self):
        """All poses, with loop corrections carried over from the nearest earlier keyframe."""
        out, k = [], 0
        for i, T in enumerate(self.odom):
            while k + 1 < len(self.keys) and self.keys[k + 1] <= i:
                k += 1
            out.append(self.key_poses[k] @ se3.inv(self.odom[self.keys[k]]) @ T)
        return out

    def global_map(self, resolution=0.5):
        m = PointMap(resolution)
        m.add(np.vstack([se3.apply(T, downsample(p, resolution))
                         for T, p in zip(self.key_poses, self.key_points)]))
        return m
