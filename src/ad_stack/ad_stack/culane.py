"""CULane test set and its official metric.

Folder: driver_37_30frame, driver_100_30frame, driver_193_90frame and list/ from
https://xingangpan.github.io/projects/CULane.html (for research only).
"""
import os

import numpy as np

SCENES = {'normal': 'test0_normal', 'crowd': 'test1_crowd', 'dazzle': 'test2_hlight',
          'shadow': 'test3_shadow', 'no_line': 'test4_noline', 'arrow': 'test5_arrow',
          'curve': 'test6_curve', 'crossroad': 'test7_cross', 'night': 'test8_night'}
SHAPE, WIDTH, MIN_IOU = (590, 1640), 30, 0.5


class CuLane:
    """Images, labelled lines and the kind of scene."""

    def __init__(self, root=None, frames=None):
        root = root or os.environ.get('CULANE_ROOT', '~/CULane')
        self.root = os.path.expanduser(root)
        self.items = []
        for scene, name in SCENES.items():
            path = os.path.join(self.root, 'list', 'test_split', f'{name}.txt')
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path} not found; set CULANE_ROOT')
            with open(path) as f:
                self.items += [(scene, line.split()[0].lstrip('/')) for line in f if line.strip()]
        if frames:                                         # spread over all scenes
            self.items = self.items[::max(1, len(self.items) // frames)][:frames]

    def __len__(self):
        return len(self.items)

    def image(self, i):
        import cv2
        path = os.path.join(self.root, self.items[i][1])
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        return image[..., ::-1]

    def lanes(self, i):
        with open(os.path.join(self.root, self.items[i][1][:-3] + 'lines.txt')) as f:
            rows = [np.array(line.split(), float).reshape(-1, 2) for line in f]
        return [r for r in rows if len(r) >= 2]


def _draw(points):
    """The line as a 30 pixel wide band, smoothed by a cubic spline."""
    import cv2
    from scipy.interpolate import splev, splprep
    keep = np.r_[True, np.abs(np.diff(points, axis=0)).sum(1) > 0]
    points = points[keep]
    mask = np.zeros(SHAPE, np.uint8)
    if len(points) < 2:
        return mask > 0
    curve, u = splprep(points.T, s=0, k=min(3, len(points) - 1))
    fine = np.array(splev(np.linspace(0, 1, (len(u) - 1) * 5 + 1), curve)).T
    for a, b in zip(*(fine[s].astype(np.int32) for s in (slice(None, -1), slice(1, None)))):
        cv2.line(mask, tuple(map(int, a)), tuple(map(int, b)), 1, WIDTH)
    return mask > 0


def compare(found, labels):
    """(true positives, false positives, missed) for one image."""
    from scipy.optimize import linear_sum_assignment
    if not found or not labels:
        return 0, len(found), len(labels)
    a, b = [_draw(x) for x in found], [_draw(x) for x in labels]
    iou = np.array([[(x & y).sum() / max((x | y).sum(), 1) for y in b] for x in a])
    hit = int((iou[linear_sum_assignment(-iou)] > MIN_IOU).sum())
    return hit, len(found) - hit, len(labels) - hit


def every_20_rows(points):
    """Resample a line at the rows that CULane labels use."""
    from scipy.interpolate import InterpolatedUnivariateSpline
    p = points[np.argsort(points[:, 1], kind='stable')]
    p = p[np.r_[True, np.diff(p[:, 1]) > 1e-6]]
    if len(p) < 2:
        return p
    rows = np.arange(589, 230, -20)
    reach = 0.01 * SHAPE[0]                                # the authors of CLRNet extend both ends
    rows = rows[(rows >= p[0, 1] - reach) & (rows <= p[-1, 1] + reach)]
    x = InterpolatedUnivariateSpline(p[:, 1], p[:, 0], k=min(3, len(p) - 1))(rows)
    ok = (x >= 0) & (x < SHAPE[1])
    return np.c_[x[ok], rows[ok]]


def f1(counts):
    tp, fp, fn = np.sum(counts, 0)
    return 2 * tp / max(2 * tp + fp + fn, 1)


def summary(scenes, counts):
    """F1 per scene. Crossroads have no lines, so the number of false ones is given there."""
    counts, scenes = np.array(counts), np.array(scenes)
    out = {'F1': f1(counts), 'precision': counts[:, 0].sum() / max(counts[:, :2].sum(), 1),
           'recall': counts[:, 0].sum() / max(counts[:, [0, 2]].sum(), 1)}
    for s in SCENES:
        c = counts[scenes == s]
        if len(c):
            out[s] = float(c[:, 1].sum()) if s == 'crossroad' else f1(c)
    return out
