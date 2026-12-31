"""KITTI average precision for 3D and bird's-eye-view boxes, following the official rules."""
import numpy as np

from .kitti_object import image_box
from .rotated import overlap_matrix

CLASSES = {'Car': 0.7, 'Pedestrian': 0.5, 'Cyclist': 0.5}          # required IoU
NEIGHBOUR = {'Car': 'Van', 'Pedestrian': 'Person_sitting'}         # neither right nor wrong
LEVELS = {'easy': (40, 0, 0.15), 'moderate': (25, 1, 0.30), 'hard': (25, 2, 0.50)}


def _bev(boxes):
    return np.array([[b.x, b.y, b.length, b.width, b.yaw] for b in boxes]).reshape(-1, 5)


def ious(dets, gts):
    """Return (BEV IoU, 3D IoU) matrices [dets, gts]."""
    a, b = _bev(dets), _bev(gts)
    inter = overlap_matrix(a, b)
    area_a, area_b = (a[:, 2] * a[:, 3])[:, None], (b[:, 2] * b[:, 3])[None]
    bev = inter / np.maximum(area_a + area_b - inter, 1e-9)
    za, ha = (np.array([[x.z, x.height] for x in dets]).reshape(-1, 2).T)[:, :, None]
    zb, hb = (np.array([[x.z, x.height] for x in gts]).reshape(-1, 2).T)[:, None, :]
    dz = np.minimum(za + ha / 2, zb + hb / 2) - np.maximum(za - ha / 2, zb - hb / 2)
    vol = inter * np.maximum(dz, 0)
    return bev, vol / np.maximum(area_a * ha + area_b * hb - vol, 1e-9)


def prepare(dets, labels, calib, shape):
    """Per-frame data shared by all classes and difficulty levels."""
    seen = [(d, image_box(d, calib, shape)) for d in dets]
    seen = [(d, r) for d, r in seen if r is not None]
    dets = [d for d, _ in seen]
    labels = [x for x in labels if x.type != 'DontCare']
    bev, vol = ious(dets, [x.box for x in labels])
    return {'label': np.array([d.label for d in dets], object),
            'score': np.array([d.score for d in dets], float),
            'height': np.array([r[3] - r[1] for _, r in seen], float),
            'gt': labels, 'bev': bev, '3d': vol}


def _select(frame, cls, level, metric):
    """Keep the relevant boxes and mark the ones that count neither way."""
    min_h, max_occ, max_trunc = LEVELS[level]
    gi, g_ignore = [], []
    for k, g in enumerate(frame['gt']):
        if g.type not in (cls, NEIGHBOUR.get(cls)):
            continue
        hard = (g.bbox[3] - g.bbox[1] <= min_h or g.occluded > max_occ
                or g.truncated > max_trunc)
        gi.append(k)
        g_ignore.append(g.type != cls or hard)
    di = np.flatnonzero(frame['label'] == cls)
    iou = frame[metric][np.ix_(di, gi)] if len(di) and gi else np.zeros((len(di), len(gi)))
    cand = [np.flatnonzero(iou[:, k] > CLASSES[cls]) for k in range(len(gi))]
    return frame['score'][di], frame['height'][di] < min_h, g_ignore, iou, cand


def average_precision(frames, cls, level, metric='3d'):
    """AP in percent as (AP40, AP11)."""
    data = [_select(f, cls, level, metric) for f in frames]
    n_gt = sum(sum(not i for i in d[2]) for d in data)
    if not n_gt:
        return float('nan'), float('nan')
    # Pass 1: scores of all true positives, matched by highest score.
    tp_scores = []
    for score, d_ignore, g_ignore, _, cand in data:
        used = set()
        for k, c in enumerate(cand):
            c = [j for j in c if j not in used]
            if c:
                j = max(c, key=lambda j: score[j])
                used.add(j)
                if not g_ignore[k] and not d_ignore[j]:
                    tp_scores.append(score[j])
    # Score thresholds giving recall steps of 1/40.
    tp_scores = np.sort(tp_scores)[::-1]
    thresholds, recall = [], 0.0
    for i, s in enumerate(tp_scores):
        left = (i + 1) / n_gt
        right = (i + 2) / n_gt if i < len(tp_scores) - 1 else left
        if right - recall < recall - left and i < len(tp_scores) - 1:
            continue
        thresholds.append(s)
        recall += 1 / 40
    # Pass 2: precision at every threshold, matched by highest overlap.
    tp, fp = np.zeros(len(thresholds)), np.zeros(len(thresholds))
    for score, d_ignore, g_ignore, iou, cand in data:
        if not len(score):
            continue
        counted = np.sort(score[~d_ignore])
        fp += len(counted) - np.searchsorted(counted, thresholds)
        for t, th in enumerate(thresholds):
            used = set()
            for k, c in enumerate(cand):
                c = [j for j in c if score[j] >= th and j not in used]
                if not c:
                    continue
                good = [j for j in c if not d_ignore[j]]
                j = max(good, key=lambda j: iou[j, k]) if good else c[0]
                used.add(j)
                if not d_ignore[j]:
                    fp[t] -= 1                      # matched, so not a false positive
                    tp[t] += not g_ignore[k]
    precision = np.zeros(41)
    precision[:len(thresholds)] = (tp / np.maximum(tp + fp, 1))[:41]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(precision[1:].mean() * 100), float(precision[::4].mean() * 100)
