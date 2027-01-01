"""Compare lane detectors on the CULane test set.

  CULANE_ROOT=~/CULane MODEL_ROOT=~/models \\
      ros2 run ad_stack evaluate_lanes lanes_culane.yaml --frames 2000 [--jobs 4]

Prints the official F1 score (overlap of 30 pixel wide lines above 0.5) per kind of scene.
"""
import argparse
import csv
import multiprocessing as mp
import time

import numpy as np

from . import modules  # noqa: F401
from .culane import CuLane, compare, every_20_rows, summary
from .evaluate import format_table, load_config_file
from .external import expand
from .registry import build, load_plugins


def _shard(args):
    cfg, frames, part, parts = args
    load_plugins(cfg.get('plugins'))
    data = CuLane(frames=frames)
    detectors = {k: build('lane_detector', v) for k, v in cfg['detectors'].items()}
    scenes, out, ms = [], {k: [] for k in detectors}, {k: [] for k in detectors}
    for i in range(part, len(data), parts):
        image, labels = data.image(i), data.lanes(i)
        scenes.append(data.items[i][0])
        for name, detector in detectors.items():
            t0 = time.perf_counter()
            lanes = detector.detect(image)
            ms[name].append((time.perf_counter() - t0) * 1e3)
            points = [lane.points for lane in lanes]
            if cfg.get('resample', {}).get(name, True):
                points = [every_20_rows(p) for p in points]
            out[name].append(compare([p for p in points if len(p) > 1], labels))
        if part == 0 and len(scenes) % 500 == 0:
            print(f'{len(scenes) * parts}/{len(data)} images', flush=True)
    return scenes, out, ms


def evaluate(cfg, frames=None, jobs=1):
    cfg = expand(cfg)
    work = [(cfg, frames, k, jobs) for k in range(jobs)]
    if jobs == 1:
        shards = [_shard(work[0])]
    else:
        with mp.get_context('spawn').Pool(jobs) as pool:   # CUDA does not survive fork
            shards = pool.map(_shard, work)
    scenes = [s for part in shards for s in part[0]]
    return [{'detector': name, **summary(scenes, [c for part in shards for c in part[1][name]]),
             'ms': float(np.median(np.concatenate([part[2][name][5:] for part in shards])))}
            for name in cfg['detectors']]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--frames', type=int, default=2000, help='0 uses all 34680 images')
    ap.add_argument('--jobs', type=int, default=1, help='processes (distorts timings)')
    ap.add_argument('--only', nargs='+', help='run only these detectors of the config')
    ap.add_argument('--csv')
    args = ap.parse_args()
    cfg = load_config_file(args.config)
    if args.only:
        cfg['detectors'] = {k: cfg['detectors'][k] for k in args.only}
    rows = evaluate(cfg, args.frames or None, max(1, args.jobs))
    print(format_table([{k: round(v, 4) if isinstance(v, float) and k != 'ms' else v
                         for k, v in r.items()} for r in rows]))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
