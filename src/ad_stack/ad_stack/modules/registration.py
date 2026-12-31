"""Point cloud registration.

registration: align(source[N, 3], target: PointMap, guess, max_dist) -> 4x4 pose in the map

All methods share one Gauss-Newton loop and differ only in the residual they minimise.
"""
import numpy as np
from scipy.spatial import cKDTree

from .. import se3
from ..registry import register

WORKERS = 1      # threads for nearest-neighbour search; -1 uses all cores


def voxel_keys(pts, size):
    ijk = np.floor(pts / size).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def downsample(pts, size):
    """Keep the first point of every voxel."""
    return pts[np.unique(voxel_keys(pts, size), return_index=True)[1]]


class PointMap:
    """Points at a fixed density with lazily built search structures."""

    def __init__(self, resolution=0.4, radius=None):
        self.res, self.radius = resolution, radius
        self.pts = np.empty((0, 3))
        self._clear()

    def _clear(self):
        self._tree, self._cells = None, {}

    def add(self, pts, centre=None):
        self.pts = downsample(np.vstack([self.pts, pts]), self.res)
        if self.radius is not None and centre is not None:
            self.pts = self.pts[((self.pts - centre) ** 2).sum(1) < self.radius ** 2]
        self._clear()

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.pts)
        return self._tree

    def gaussians(self, size, min_points=5):
        """NDT cells: (tree of means, means, whitening matrices W with W.T W = inv(cov))."""
        if size not in self._cells:
            _, idx, n = np.unique(voxel_keys(self.pts, size), return_inverse=True,
                                  return_counts=True)
            idx = idx.ravel()
            mean = np.stack([np.bincount(idx, self.pts[:, k]) for k in range(3)], 1) / n[:, None]
            d = self.pts - mean[idx]
            cov = np.empty((len(n), 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    cov[:, a, b] = cov[:, b, a] = np.bincount(idx, d[:, a] * d[:, b]) / n
            keep = n >= min_points
            mean, (val, vec) = mean[keep], np.linalg.eigh(cov[keep])
            # Flat cells are singular: keep at least 1 % of the largest spread, and 5 cm.
            val = np.maximum(val, np.maximum(val[:, -1:] * 0.01, 0.05 ** 2))
            W = np.swapaxes(vec, 1, 2) / np.sqrt(val)[..., None]
            self._cells[size] = (cKDTree(mean), mean, W)
        return self._cells[size]


class GaussNewton:
    """Shared solver. Subclasses return residuals [M, k] and Jacobians [M, k, 6].

    Rotations are taken about the vehicle, not the map origin; otherwise the problem becomes
    ill-conditioned as the vehicle drives away from the origin.
    """

    def __init__(self, iterations=20, tolerance=1e-3):
        self.iterations, self.tol = iterations, tolerance
        self.fitness = 0.0                    # share of source points matched last time

    def linearize(self, p, target, max_dist, centre):
        raise NotImplementedError

    def align(self, source, target, guess, max_dist=2.0):
        T, scale = guess.copy(), max_dist / 3
        for _ in range(self.iterations):
            p = se3.apply(T, source)
            centre = T[:3, 3].copy()
            r, J = self.linearize(p, target, max_dist, centre)
            self.fitness = len(r) / max(len(source), 1)
            if len(r) < 20:
                break
            # Geman-McClure weights: far matches are probably wrong or moving objects.
            w = (scale ** 2 / (scale ** 2 + (r ** 2).sum(1))) ** 2
            Jw = J * w[:, None, None]
            H = np.einsum('nki,nkj->ij', Jw, J)
            g = np.einsum('nki,nk->i', Jw, r)
            dx = -np.linalg.solve(H + 1e-6 * np.trace(H) * np.eye(6), g)
            step = se3.exp(dx)
            T = se3.make(step[:3, :3] @ T[:3, :3], centre + step[:3, 3])
            if np.linalg.norm(dx) < self.tol:
                break
        return se3.normalize(T)


def _point_jacobian(p):
    """Derivative of a point w.r.t. a small motion about the origin of p, shape [N, 3, 6]."""
    return np.concatenate([np.broadcast_to(np.eye(3), (len(p), 3, 3)), -se3.skew(p)], 2)


@register('registration', 'icp_point')
class IcpPoint(GaussNewton):
    """Point-to-point ICP (Besl and McKay, 1992) with a robust kernel."""

    def linearize(self, p, target, max_dist, centre):
        d, i = target.tree.query(p, distance_upper_bound=max_dist, workers=WORKERS)
        ok = np.isfinite(d)
        return p[ok] - target.pts[i[ok]], _point_jacobian(p[ok] - centre)


@register('registration', 'icp_plane')
class IcpPlane(GaussNewton):
    """Point-to-plane ICP: the plane is fitted to the nearest map points, as in LOAM."""

    def __init__(self, neighbours=6, max_thickness=0.15, **kw):
        super().__init__(**kw)
        self.k, self.thick = neighbours, max_thickness

    def linearize(self, p, target, max_dist, centre):
        d, i = target.tree.query(p, k=self.k, distance_upper_bound=max(max_dist, 1.5), workers=WORKERS)
        ok = np.isfinite(d).all(1) & (d[:, 0] < max_dist)
        p, near = p[ok], target.pts[i[ok]]
        mean = near.mean(1)
        q = near - mean[:, None]
        val, vec = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q) / self.k)
        # A plane is thin, and spread in two directions rather than one.
        flat = (np.sqrt(np.maximum(val[:, 0], 0)) < self.thick) & (val[:, 1] > 4 * val[:, 0])
        p, n = p[flat], vec[flat, :, 0]
        r = ((p - mean[flat]) * n).sum(1)
        return r[:, None], np.einsum('ni,nij->nj', n, _point_jacobian(p - centre))[:, None]


@register('registration', 'ndt')
class Ndt(GaussNewton):
    """Normal Distributions Transform: matches points to one Gaussian per map cell
    (Biber and Strasser, 2003; Magnusson, 2009).
    """

    def __init__(self, cell=1.6, **kw):
        super().__init__(**kw)
        self.cell = cell

    def linearize(self, p, target, max_dist, centre):
        tree, mean, W = target.gaussians(self.cell)
        d, i = tree.query(p, distance_upper_bound=max(max_dist, self.cell), workers=WORKERS)
        ok = np.isfinite(d)
        p, i = p[ok], i[ok]
        # Scale so that residuals are comparable to metres for the robust kernel.
        w = W[i] * 0.1
        return np.einsum('nij,nj->ni', w, p - mean[i]), w @ _point_jacobian(p - centre)
