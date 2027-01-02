"""One table for every 3D detector we have, on drives recorded in CARLA with the sensors of our own car.

  AD_CARLA_DATA=... python -m ad_stack.evaluate_carla carla_detection.yaml [--only NAME ...] [--drives 3]

Average precision as in nuScenes: a detection is right if its centre is within 0.5, 1, 2 or 4 m of a true one. All
models are measured against the same objects, whatever sensors they use.
"""
import argparse
import csv
import os
import time

import numpy as np

from . import modules  # noqa: F401
from . import se3
from .carla_data import GROUPS, LIDAR_TO_EGO, CarlaDrive, drives
from .evaluate import _beside, format_table, load_config_file
from .external import build_detector, build_model
from .modules.surround import CLASSES
from .registry import load_plugins

KINDS = ('vehicle', 'pedestrian', 'cyclist')
KITTI_HEIGHT = 1.73                                            # of the LiDAR above the ground


def average_precision(frames, kind, distance):
    """frames: [(detections [N, 4] x, y, score, kind index; truth [M, 4] x, y, counts, kind index)]. Objects that do not
    count (too far, or hit by too few points) neither help nor harm."""
    index, rows, total = KINDS.index(kind), [], 0
    for n, (det, true) in enumerate(frames):
        t = true[true[:, 3] == index]
        total += int((t[:, 2] > 0).sum())
        rows += [(s, n, x, y) for x, y, s, k in det if k == index]
    if not total:
        return float('nan')
    rows.sort(reverse=True)
    used, right = [set() for _ in frames], []
    for s, n, x, y in rows:
        t = frames[n][1]
        d = np.where(t[:, 3] == index, np.hypot(t[:, 0] - x, t[:, 1] - y), np.inf)
        d[list(used[n])] = np.inf
        j = int(d.argmin()) if len(d) else -1
        if j < 0 or d[j] > distance:
            if np.hypot(x, y) < 50:
                right.append(0)
        else:
            used[n].add(j)
            if t[j, 2] > 0:
                right.append(1)
    right = np.array(right, float)
    found = np.cumsum(right)
    recall, precision = found / total, found / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(right) else precision
    grid = np.linspace(0, 1, 101)
    p = np.interp(grid, recall, precision, left=precision[0] if len(right) else 0, right=0) if len(right) else 0 * grid
    return float(np.maximum(p[11:] - 0.1, 0).mean() / 0.9)     # as nuScenes: recall and precision above 0.1


class Around:
    """A detector that only looks ahead, as those trained on KITTI do: run it once ahead and once behind."""

    def __init__(self, detector):
        self.detector = detector

    def detect(self, points):
        out = []
        for turn in (0, np.pi):
            c = -1.0 if turn else 1.0
            p = points.copy()
            p[:, 0], p[:, 1], p[:, 2] = c * p[:, 0], c * p[:, 1], p[:, 2] - KITTI_HEIGHT
            for b in self.detector.detect(p):
                if b.x > 0:
                    kind = KINDS.index(GROUPS[b.label])
                    out.append((c * b.x, c * b.y, b.score, kind, b.yaw + turn, b.length, b.width))
        return out


def boxes_of(result):
    """Output of a surround_model -> the same tuples."""
    out = []
    for b, s, label in zip(result['boxes'], result['scores'], result['labels']):
        kind = GROUPS.get(CLASSES[int(label)])
        if kind:
            x, y = se3.apply(LIDAR_TO_EGO, np.asarray(b[:3], float)[None])[0, :2]
            out.append((x, y, float(s), KINDS.index(kind), b[6] - np.pi / 2, b[3], b[4]))
    return out


def run_entry(entry, folders, models, plugins=(), keep=None, name=''):
    """Returns {drive: [(detections, truth)]} and the median time per frame in ms."""
    lidar_only = 'detector3d' in entry
    if lidar_only:
        spec = entry['detector3d']
        detector = build_detector('detector3d', spec, plugins)
        detector = Around(detector)
    else:
        spec = models[entry['model']] if isinstance(entry['model'], str) else entry['model']
        model = build_model({k: v for k, v in spec.items()
                             if k not in ('cameras', 'lidar', 'sweeps', 'merge')}, plugins)
    out, ms = {}, []
    for folder in folders:
        drive, rows = CarlaDrive(folder, entry.get('rig'), entry.get('lidars'), **entry.get('data', {})), []
        for k in drive.pictures():
            if lidar_only:
                data = drive.points(k)
                begin = time.perf_counter()
                det = detector.detect(data)
            else:
                data = drive.surround(k, entry.get('sweeps', 5), spec.get('cameras', True))
                begin = time.perf_counter()
                det = boxes_of(model.run(data))
            ms.append((time.perf_counter() - begin) * 1e3)
            truth = [(b.x, b.y, b.score, KINDS.index(b.label)) for b in drive.objects(k)]
            rows.append((np.array([d[:4] for d in det], float).reshape(-1, 4), np.array(truth, float).reshape(-1, 4)))
            if keep:
                os.makedirs(f'{keep}/{name}', exist_ok=True)
                np.savez(f'{keep}/{name}/{drive.name}_{k:05d}.npz', det=np.array(det, float).reshape(-1, 7))
        out[drive.name] = rows
    return out, float(np.median(ms))


def score(frames):
    row = {k: 100 * float(np.mean([average_precision(frames, k, d) for d in (0.5, 1.0, 2.0, 4.0)])) for k in KINDS}
    return {'mean': float(np.nanmean(list(row.values()))), **row}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--drives', type=int, help='use only the first ones')
    ap.add_argument('--by', choices=('weather', 'town'), help='one more table, split by this')
    ap.add_argument('--keep', help='folder for the detections')
    ap.add_argument('--csv')
    a = ap.parse_args()
    cfg = load_config_file(a.config)
    load_plugins(cfg.get('plugins'))
    folders = drives(cfg['data'])[:a.drives]
    models = load_config_file(_beside(a.config, cfg['models']))['models'] if cfg.get('models') else {}
    unknown = set(a.only or ()) - set(cfg['entries'])
    if unknown:
        raise SystemExit(f'Unknown entries {sorted(unknown)}; expected {sorted(cfg["entries"])}')
    rows, parts = [], []
    for name, entry in cfg['entries'].items():
        if a.only and name not in a.only or not a.only and entry.get('enabled') is False:
            continue
        out, ms = run_entry(entry, folders, models, cfg.get('plugins') or (), a.keep, name)
        rows.append({'name': name, 'sensors': entry.get('rig', ''),
                     **score([f for v in out.values() for f in v]), 'ms': ms})
        print(rows[-1], flush=True)
        if a.by:
            kinds = {os.path.basename(f): CarlaDrive(f).meta[a.by] for f in folders}
            parts.append({'name': name, **{k: score([f for d, v in out.items() if kinds[d] == k for f in v])['mean']
                                           for k in sorted(set(kinds.values()))}})
    print(format_table(rows))
    if parts:
        print(format_table(parts))
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
