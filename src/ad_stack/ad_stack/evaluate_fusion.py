"""Compare sensor combinations for localization with IMU, wheels, GNSS and LiDAR on a simulated drive.

  ros2 run ad_stack evaluate_fusion fusion_sim.yaml [--jobs 4] [--csv out.csv]

Only what has arrived counts: each error is that of the newest pose at the time, not of a later, better one.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import se3
from .evaluate import format_table, load_config_file
from .fusion import Localizer, options
from .modules import registration
from .modules.registration import downsample
from .registry import load_plugins
from .sensor_sim import SensorDrive
from .slam import deskew


def build_map(dataset, resolution=0.4):
    """A map from another drive with known poses."""
    from .datasets import load_dataset
    parts, last = [], None
    for pts, times, T in load_dataset(dataset):
        motion = np.eye(4) if last is None else se3.inv(last) @ T
        parts.append(downsample(se3.apply(T, deskew(pts, times, motion)), resolution))
        last = T
    return downsample(np.vstack(parts), resolution)


def run_case(cfg, name, case, workers=2):
    registration.WORKERS = workers
    sensors = {**(cfg.get('sensors') or {}), **(case.get('sensors') or {})}
    drive = SensorDrive(cfg['dataset'], sensors)
    given = {**(cfg.get('fusion') or {})}
    for k, v in (case.get('fusion') or {}).items():
        given[k] = {**given.get(k, {}), **v} if isinstance(v, dict) else v
    given['imu'] = {'position': drive.cfg['imu_position'], **given.get('imu', {})}
    given['gnss'] = {'antenna': drive.cfg['gnss_antenna'], **given.get('gnss', {})}
    given['lidar'] = {'use': drive.cfg['lidar'], **given.get('lidar', {})}
    loc = Localizer(given, build_map(cfg['map_dataset']) if case.get('map') else None)
    start = cfg.get('start')                                   # error of a first pose from outside, or none at all
    rows, ms, first = [], [], None
    for now, kind, data in drive:
        if kind == 'imu':
            if start and now > drive.t[0] + 1.0:
                loc.start(data[0], drive.true(data[0]) @ se3.from_rpy(*start), (0.7, 3.0))
                start = None
            loc.add_imu(*data)
            pose = loc.at()
            if pose is not None:
                first = first or now
                t = loc.filter.latest.t
                e = se3.inv(drive.true(t)) @ pose
                rows.append((t, np.hypot(*e[:2, 3]), abs(np.degrees(np.arctan2(e[1, 0], e[0, 0]))),
                             loc.filter.latest.x.v @ loc.filter.latest.x.R[:, 0] - drive.true_speed(t)))
        elif kind == 'wheels':
            loc.add_speed(*data)
        elif kind == 'gnss':
            loc.add_position(*data)
        else:
            loc.add_sweep(data[1], data[0])
            ms.append(loc.lidar.ms)
    if not rows:
        return {'case': name, 'started_s': np.nan}
    e = np.array(rows)
    e = e[e[:, 0] > first + cfg.get('settle', 3.0)]
    return {'case': name, 'started_s': first - drive.t[0], 'rms_m': float(np.sqrt((e[:, 1] ** 2).mean())),
            'max_m': float(e[:, 1].max()), 'end_m': float(e[-1, 1]),
            'heading_deg': float(np.sqrt((e[:, 2] ** 2).mean())),
            'speed_m/s': float(np.sqrt((e[:, 3] ** 2).mean())), 'rejected': loc.rejected,
            'lidar_ms': float(np.median(ms)) if ms else 0.0}


def _job(args):
    load_plugins(args[0].get('plugins'))
    return run_case(*args)


def evaluate(cfg, jobs=1):
    cases = cfg.get('cases') or {'default': {}}
    for case in cases.values():                                 # report typos before the long run
        unknown = set(case or {}) - {'sensors', 'fusion', 'map'}
        if unknown:
            raise ValueError(f'Unknown entries {sorted(unknown)} in a case; expected sensors, fusion, map')
        options((case or {}).get('fusion'))
    workers = max(1, min(8, (os.cpu_count() or 1) // jobs))
    work = [(cfg, name, case or {}, workers) for name, case in cases.items()]
    if jobs == 1:
        return [_job(w) for w in work]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(_job, work))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--csv')
    ap.add_argument('--jobs', type=int, default=1, help='cases in parallel (distorts timings)')
    args = ap.parse_args()
    rows = evaluate(load_config_file(args.config), max(1, args.jobs))
    print(format_table(rows))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
