"""Overlap of rotated rectangles in bird's-eye view, vectorised over pairs.

Boxes are arrays with columns [x, y, length, width, yaw].
"""
import numpy as np


def corners(b):
    c, s = np.cos(b[:, 4]), np.sin(b[:, 4])
    dx = np.stack([b[:, 2], -b[:, 2], -b[:, 2], b[:, 2]], 1) / 2
    dy = np.stack([b[:, 3], b[:, 3], -b[:, 3], -b[:, 3]], 1) / 2
    return np.stack([b[:, :1] + dx * c[:, None] - dy * s[:, None],
                     b[:, 1:2] + dx * s[:, None] + dy * c[:, None]], -1)


def _inside(pts, b):
    c, s = np.cos(b[:, None, 4]), np.sin(b[:, None, 4])
    d = pts - b[:, None, :2]
    u, v = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
    return (np.abs(u) <= b[:, None, 2] / 2 + 1e-9) & (np.abs(v) <= b[:, None, 3] / 2 + 1e-9)


def intersection(a, b):
    """Overlap area of box a[k] with box b[k]."""
    if not len(a):
        return np.zeros(0)
    pa, pb = corners(a), corners(b)
    ea, eb = np.roll(pa, -1, 1) - pa, np.roll(pb, -1, 1) - pb
    cross = ea[:, :, None, 0] * eb[:, None, :, 1] - ea[:, :, None, 1] * eb[:, None, :, 0]
    d = pb[:, None] - pa[:, :, None]
    safe = np.where(np.abs(cross) < 1e-12, 1.0, cross)
    t = (d[..., 0] * eb[:, None, :, 1] - d[..., 1] * eb[:, None, :, 0]) / safe
    u = (d[..., 0] * ea[:, :, None, 1] - d[..., 1] * ea[:, :, None, 0]) / safe
    hit = (np.abs(cross) >= 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    edge = pa[:, :, None] + t[..., None] * ea[:, :, None]
    # The overlap polygon's vertices are contained corners and edge crossings.
    pts = np.concatenate([pa, pb, edge.reshape(len(a), 16, 2)], 1)
    ok = np.concatenate([_inside(pa, b), _inside(pb, a), hit.reshape(len(a), 16)], 1)
    n = ok.sum(1)
    centre = (pts * ok[..., None]).sum(1) / np.maximum(n, 1)[:, None]
    # Replace unused points by the first valid vertex; they then add no area.
    order = np.arctan2(pts[..., 1] - centre[:, None, 1], pts[..., 0] - centre[:, None, 0])
    idx = np.argsort(np.where(ok, order, np.inf), 1)
    pts = np.take_along_axis(pts, idx[..., None], 1)
    valid = np.arange(24)[None] < n[:, None]
    pts = np.where(valid[..., None], pts, pts[:, :1]) - pts[:, :1]
    nxt = np.roll(pts, -1, 1)
    area = np.abs((pts[..., 0] * nxt[..., 1] - pts[..., 1] * nxt[..., 0]).sum(1)) / 2
    return np.where(n >= 3, area, 0.0)


def overlap_matrix(a, b):
    """[len(a), len(b)] intersection areas; distant pairs are skipped."""
    out = np.zeros((len(a), len(b)))
    if len(a) and len(b):
        reach = np.hypot(a[:, 2], a[:, 3])[:, None] / 2 + np.hypot(b[:, 2], b[:, 3])[None] / 2
        i, j = np.nonzero(np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=-1) < reach)
        out[i, j] = intersection(a[i], b[j])
    return out


def nms(boxes, scores, threshold, group=16):
    """Indices kept by greedy non-maximum suppression.

    The best boxes remove most others, so overlaps are computed for a few of them at a time.
    """
    order = np.argsort(-scores)
    b = boxes[order]
    area, keep, left = b[:, 2] * b[:, 3], [], np.arange(len(b))
    while len(left):
        best = left[:group]
        inter = overlap_matrix(b[best], b[left])
        near = inter > threshold * (area[best, None] + area[left] - inter)
        dropped = np.zeros(len(left), bool)
        for k, i in enumerate(best):
            if not dropped[k]:
                keep.append(int(order[i]))
                dropped |= near[k]
        left = left[len(best):][~dropped[len(best):]]
    return np.array(keep, int)
