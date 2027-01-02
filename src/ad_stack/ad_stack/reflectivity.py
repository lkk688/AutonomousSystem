"""How strongly things reflect a LiDAR, for simulated points.

CARLA gives nearly the same intensity to everything. Networks have learnt that it differs: car paint sends most of the
light away, clothes and signs send it back. Without this, a network trained on nuScenes misses most cars in CARLA.

The tables are percentiles of real points: 400 k to 1.3 M on roads, 138 k and 328 k on vehicles in nuScenes (0..255) and
KITTI (0..1). A surface has its own brightness, and its points vary around it.
"""
import numpy as np
from scipy.special import ndtr

SHARE = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
TABLES = {
    'nuscenes': {'vehicle': (0, 0, 2, 5, 35, 81, 100, 120), 'pedestrian': (0, 4, 25, 50, 71, 97, 100, 120),
                 'cyclist': (0, 1, 3, 5, 12, 53, 72, 90), 'road': (0, 1, 3, 6, 13, 41, 76, 100),
                 'other': (0, 2, 9, 21, 38, 76, 100, 120)},
    'kitti': {'vehicle': (0, 0, 0, 0.07, 0.29, 0.5, 0.86, 0.99), 'pedestrian': (0, 0, 0.24, 0.34, 0.43, 0.6, 0.69, 0.8),
              'cyclist': (0, 0, 0.13, 0.26, 0.37, 0.59, 0.73, 0.8), 'road': (0, 0, 0.17, 0.26, 0.31, 0.39, 0.49, 0.7),
              'other': (0, 0, 0.15, 0.28, 0.37, 0.52, 0.69, 0.9)},
}
ALIKE = 0.7                                                # how much the points of one object have in common
ROAD = 0.2                                                 # lower than this is road, m


def reflect(points, objects, like='nuscenes', seed=0):
    """points [N, 3] and objects [(x, y, z, length, width, height, yaw, kind, id)] in the axes of the car -> [N]."""
    if like not in TABLES:
        raise ValueError(f'Unknown reflectivity "{like}"; expected one of {sorted(TABLES)}')
    table, rng = TABLES[like], np.random.default_rng(seed)
    out, free = np.zeros(len(points)), np.ones(len(points), bool)
    noise = rng.normal(size=len(points))
    for x, y, z, length, width, height, yaw, kind, number in objects:
        d = points[:, :2] - [x, y]
        near = np.flatnonzero(free & (np.abs(d).max(1) < (length + width) / 2 + 0.2))
        if not len(near):
            continue
        c, s, d, h = np.cos(yaw), np.sin(yaw), d[near], points[near, 2]
        hit = near[(np.abs(d[:, 0] * c + d[:, 1] * s) < length / 2 + 0.1)
                   & (np.abs(d[:, 1] * c - d[:, 0] * s) < width / 2 + 0.1)
                   & (h > max(z - height / 2, 0) + ROAD) & (h < z + height / 2 + 0.1)]
        own = np.random.default_rng(int(number) % 2 ** 32).normal()
        out[hit] = np.interp(ndtr(ALIKE * own + np.sqrt(1 - ALIKE ** 2) * noise[hit]), SHARE, table[kind])
        free[hit] = False
    low = points[:, 2] < ROAD
    for part, kind in ((free & low, 'road'), (free & ~low, 'other')):
        out[part] = np.interp(ndtr(noise[part]), SHARE, table[kind])
    return out
