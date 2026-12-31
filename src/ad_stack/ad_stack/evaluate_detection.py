"""Compare 3D object detectors on the KITTI validation set.

  KITTI_ROOT=~/kitti MODEL_ROOT=~/models \\
      ros2 run ad_stack evaluate_detection detection_kitti.yaml --frames 500 [--jobs 2]

Prints the official KITTI average precision (AP40, moderate difficulty) per class.
"""
import argparse
import csv
import multiprocessing as mp
import time

import numpy as np

from . import modules  # noqa: F401
from .evaluate import _name, combinations, format_table, load_config_file
from .external import build_detector
from .kitti_eval import CLASSES, LEVELS, average_precision, prepare
from .kitti_object import KittiObject
from .registry import build, load_plugins

DEFAULTS = {'detector3d': 'pointpillars', 'camera_detector': 'none', 'fusion': 'none'}


def _shard(args):
    """Run every configuration on one part of the frames."""
    cfg, combos, frames, part, parts = args
    load_plugins(cfg.get('plugins'))
    data = KittiObject(split=cfg.get('split', 'val'), frames=frames, beams=cfg.get('beams', 64),
                       images=any(_name(c['camera_detector']) != 'none' for c in combos))
    built = {}

    def module(category, spec):            # share networks between configurations
        key = (category, repr(spec))
        if key not in built:
            built[key] = (build(category, spec) if category == 'fusion' else
                          build_detector(category, spec, cfg.get('plugins')))
        return built[key]
    # Build everything first, so that a typo is reported before the long run.
    stages = [[module(k, c[k]) for k in DEFAULTS] for c in combos]
    results, ms = [[] for _ in combos], [[] for _ in combos]
    for i in range(part, len(data), parts):
        frame, labels, shape = data.frame(i), data.labels(i), data.image_shape(i)
        cache = {}

        def timed(stage, fn, *a):
            if id(stage) not in cache:
                t0 = time.perf_counter()
                out = fn(*a)
                cache[id(stage)] = out, (time.perf_counter() - t0) * 1e3
            return cache[id(stage)]
        for n, (lidar, camera, fusion) in enumerate(stages):
            boxes, t1 = timed(lidar, lidar.detect, frame.points)
            dets, t2 = timed(camera, camera.detect, frame.image)
            boxes = fusion.fuse(boxes, dets, frame.calib, shape)
            results[n].append(prepare(boxes, labels, frame.calib, shape))
            ms[n].append((t1, t2))
    return results, ms


def _ap(args):
    return average_precision(*args)


def evaluate(cfg, frames=None, jobs=1, full=False):
    """cfg['beams'] may be a list: the comparison is then repeated for every value."""
    if isinstance(cfg.get('beams'), list):
        return [{'beams': b, **row} for b in cfg['beams']
                for row in evaluate({**cfg, 'beams': b}, frames, jobs, full)]
    load_plugins(cfg.get('plugins'))
    combos = []
    for changed, c in combinations({'stack': cfg.get('detection'), 'sweep': cfg.get('sweep')}):
        if set(c) - set(DEFAULTS):
            raise ValueError(f'Unknown detection entries {sorted(set(c) - set(DEFAULTS))}; '
                             f'expected {sorted(DEFAULTS)}')
        combos.append((changed, {**DEFAULTS, **c}))
    for item in cfg.get('compare') or []:  # explicit list instead of a full product
        combos.append((item, {**DEFAULTS, **(cfg.get('detection') or {}), **item}))
    if cfg.get('compare') and not cfg.get('sweep'):
        combos = combos[1:]
    ctx = mp.get_context('spawn')          # CUDA does not survive fork
    work = [(cfg, [c for _, c in combos], frames, k, jobs) for k in range(jobs)]
    if jobs == 1:
        shards = [_shard(work[0])]
    else:
        with ctx.Pool(jobs) as pool:
            shards = pool.map(_shard, work)

    levels = list(LEVELS) if full else ['moderate']
    keys = [(cls, lv, m) for m in ('3d', 'bev') for cls in CLASSES for lv in levels]
    rows, tasks = [], []
    for n, (changed, c) in enumerate(combos):
        merged = [f for results, _ in shards for f in results[n]]
        tasks += [(merged, *k) for k in keys]
        t = np.concatenate([ms[n] for _, ms in shards])[3:]      # skip the warm-up
        rows.append(({k: _name(c[k]) for k in DEFAULTS},
                     {'lidar_ms': float(np.median(t[:, 0])), 'camera_ms': float(np.median(t[:, 1]))}))
    with ctx.Pool(min(8, mp.cpu_count(), len(tasks))) as pool:
        ap = pool.map(_ap, tasks, chunksize=1)
    out = []
    for n, (names, times) in enumerate(rows):
        row = dict(names)
        for k, (cls, lv, m) in enumerate(keys):
            ap40, ap11 = ap[n * len(keys) + k]
            tag = f'{cls[:3]}_{m}' + (f'_{lv}' if full else '')
            row[tag] = ap40
            if full:
                row[tag + '_R11'] = ap11
        out.append({**row, **times})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--frames', type=int, default=500, help='0 uses all 3769 frames')
    ap.add_argument('--jobs', type=int, default=1, help='processes (distorts timings)')
    ap.add_argument('--full', action='store_true', help='all difficulty levels, AP40 and AP11')
    ap.add_argument('--csv')
    args = ap.parse_args()
    rows = evaluate(load_config_file(args.config), args.frames or None, max(1, args.jobs),
                    args.full)
    if args.full:                          # too wide for one table
        for r in rows:
            print(' + '.join(str(v) for v in r.values() if not isinstance(v, float)))
            for k, v in r.items():
                if isinstance(v, float):
                    print(f'  {k:26s} {v:7.2f}')
    else:
        print(format_table(rows))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
