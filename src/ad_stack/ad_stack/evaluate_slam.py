"""Compare LiDAR odometry, SLAM and map-localization settings on a dataset.

  ros2 run ad_stack evaluate_slam slam_sim.yaml [--jobs 3] [--csv out.csv] [--save-map map.npy]
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import datasets, se3
from .evaluate import _name, combinations, format_table, load_config_file
from .modules import registration
from .modules.registration import PointMap, downsample
from .registry import build, load_plugins
from .slam import Slam, deskew, options


def align(est, true):
    """Best rigid transform from estimated to true positions (Umeyama, no scale)."""
    a, b = est.mean(0), true.mean(0)
    U, _, Vt = np.linalg.svd((true - b).T @ (est - a))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return se3.make(R, b - R @ a)


def relative_error(est, true, lengths=(50, 100, 200, 300, 400, 500, 600, 700, 800)):
    """KITTI metric: mean drift in % and deg/100 m over all sub-sequences."""
    pos = np.array([T[:3, 3] for T in true])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    trans, rot = [], []
    for i in range(0, len(true), 10):
        for length in lengths:
            j = int(np.searchsorted(dist, dist[i] + length))
            if j >= len(true):
                break
            e = se3.inv(se3.inv(true[i]) @ true[j]) @ se3.inv(est[i]) @ est[j]
            trans.append(np.linalg.norm(e[:3, 3]) / length * 100)
            rot.append(np.degrees(se3.angle(e)) / length * 100)
    return (float(np.mean(trans)), float(np.mean(rot))) if trans else (np.nan, np.nan)


def run_slam(cfg, slam_cfg, save_map=None):
    data = datasets.load_dataset(cfg['dataset'])
    slam = Slam(slam_cfg)
    for pts, times, _ in data:
        slam.process(pts, times)
    est, true = slam.trajectory(), data.poses
    p, q = (np.array([T[:3, 3] for T in x]) for x in (est, true))
    err = np.linalg.norm(se3.apply(align(p, q), p) - q, axis=1)
    drift, turn = relative_error(est, true)
    if save_map:
        np.save(save_map, slam.global_map().pts.astype(np.float32))
    return {'ate_rms_m': float(np.sqrt((err ** 2).mean())), 'ate_max_m': float(err.max()),
            'drift_%': drift, 'rot_deg/100m': turn, 'loops': len(slam.accepted),
            'ms_mean': float(np.mean(slam.runtime)), 'ms_p95': float(np.percentile(slam.runtime, 95))}


def run_localization(cfg, slam_cfg, save_map=None):
    import time
    opt = options(slam_cfg)
    prior = PointMap(opt['map_resolution'])
    batch, prev = [], None
    for pts, times, T in datasets.load_dataset(cfg['map_dataset']):
        motion = np.eye(4) if prev is None else se3.inv(prev) @ T
        batch.append(downsample(se3.apply(T, deskew(pts, times, motion)), opt['map_resolution']))
        prev = T
    prior.add(np.vstack(batch))
    if save_map:
        np.save(save_map, prior.pts.astype(np.float32))

    data, reg = datasets.load_dataset(cfg['dataset']), build('registration', opt['registration'])
    pose = data.poses[0] @ se3.from_rpy(*cfg.get('initial_error', [0] * 6))
    motion, err, turn, ms = np.eye(4), [], [], []
    for k, (pts, times, T) in enumerate(data):
        t0 = time.perf_counter()
        r2 = (pts ** 2).sum(1)
        ok = (r2 > opt['min_range'] ** 2) & (r2 < opt['max_range'] ** 2)
        src = deskew(pts[ok], times[ok], motion) if opt['deskew'] else pts[ok]
        new = reg.align(downsample(src, opt['scan_resolution']), prior, pose @ motion,
                        4.0 if k < 5 else 1.5)
        # The first corrections contain the initial error, which is not vehicle motion.
        motion = se3.inv(pose) @ new if k >= 5 else np.eye(4)
        pose = new
        ms.append((time.perf_counter() - t0) * 1e3)
        e = se3.inv(T) @ pose
        err.append(np.linalg.norm(e[:3, 3]))
        turn.append(np.degrees(se3.angle(e)))
    steady = np.array(err[10:])
    return {'converged': bool(steady.max() < 1.0), 'rms_m': float(np.sqrt((steady ** 2).mean())),
            'max_m': float(steady.max()), 'heading_deg': float(np.mean(turn[10:])),
            'ms_mean': float(np.mean(ms)), 'ms_p95': float(np.percentile(ms, 95))}


TASKS = {'slam': run_slam, 'localization': run_localization}


def _job(args):
    cfg, changed, slam_cfg, workers, save_map = args
    load_plugins(cfg.get('plugins'))
    registration.WORKERS = workers
    row = TASKS[cfg['task']](cfg, slam_cfg, save_map)
    return {**{k: _name(v) for k, v in changed.items()}, **row}


def evaluate(cfg, jobs=1, save_map=None):
    if cfg.get('task') not in TASKS:
        raise ValueError(f'"task" must be one of {sorted(TASKS)}')
    load_plugins(cfg.get('plugins'))
    combos = list(combinations({'stack': cfg.get('slam'), 'sweep': cfg.get('sweep')}))
    for _, c in combos:
        options(c)                                        # report typos before the long run
    if save_map and len(combos) > 1:
        raise ValueError('--save-map needs a config without a sweep')
    workers = max(1, min(8, (os.cpu_count() or 1) // jobs))
    work = [(cfg, changed, c, workers, save_map) for changed, c in combos]
    if jobs == 1:
        return [_job(w) for w in work]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(_job, work))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--csv')
    ap.add_argument('--jobs', type=int, default=1, help='runs in parallel (distorts timings)')
    ap.add_argument('--save-map', help='write the map as an [N, 3] .npy file')
    args = ap.parse_args()
    rows = evaluate(load_config_file(args.config), max(1, args.jobs), args.save_map)
    print(format_table(rows))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
