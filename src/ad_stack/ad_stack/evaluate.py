"""Run scenarios x algorithm combinations and print one row of metrics per run.

  ros2 run ad_stack evaluate <config.yaml> [--csv out.csv] [--seeds 3]
  python3 -m ad_stack.evaluate --list
"""
import argparse
import csv
import itertools
import os

import numpy as np
import yaml

from . import modules  # noqa: F401
from .pipeline import Pipeline
from .registry import available, load_plugins
from .road_map import RoadMap, Route
from .sim_camera import camera_image
from .simulator import Simulator

DT = 0.1


def load_config_file(path):
    """Load a config; a bare file name is also looked up in the installed package."""
    if not os.path.exists(path):
        try:
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory('ad_stack'), 'config', path)
        except ImportError:
            pass
    with open(path) as f:
        return yaml.safe_load(f)


def _beside(path, name):
    beside = os.path.join(os.path.dirname(path), name)
    return beside if os.path.exists(beside) else name


def load_config(path):
    cfg = load_config_file(path)
    if cfg.get('include'):                                # start from another file next to this one
        cfg = {**load_config_file(_beside(path, cfg['include'])), **cfg}
    if not cfg.get('scenarios'):
        raise ValueError(f'{path}: "scenarios" is missing or empty')
    if cfg.get('map'):
        road_map = RoadMap(load_config_file(_beside(path, cfg['map'])))
        cfg['road_map'] = road_map
        for scenario in cfg['scenarios'].values():
            scenario['map'] = road_map
    return cfg


def start_route(sim):
    """The route of a simulated scenario for the stack, or None if it is a single road."""
    return Route(sim.map, sim.route.lanes, sim.route.goal_s) if sim.map else None


def combinations(cfg):
    """Yield (changed entries, full stack) for the Cartesian product under 'sweep'."""
    sweep = cfg.get('sweep') or {}
    for values in itertools.product(*sweep.values()):
        changed = dict(zip(sweep, values))
        yield changed, {**(cfg.get('stack') or {}), **changed}


def run(scenario, stack, seed=0, plugins=(), on_step=None):
    """Simulate one closed-loop run and return its metrics."""
    sim = Simulator(scenario, seed)
    pipe = Pipeline(stack, sim.ref, sim.target_speed, sim.ego, plugins, start_route(sim))
    s_start = sim.ref.project(sim.ego.x, sim.ego.y)[0]
    s_goal = sim.ref.length - 10.0 - 5.0 * bool(sim.map)
    log = {k: [] for k in ('gap', 'cte', 'loc', 'acc', 'lat_acc', 'seen', 'vel')}
    s = s_start
    while sim.t < sim.duration and not sim.arrived():
        truth = sim.boxes()
        points = sim.lidar() if pipe.detector else None
        camera = camera_image(sim) if pipe.light_reader and pipe.heads else None
        out = pipe.step(DT, sim.measurements(), points, truth, sim.signals(), camera)
        if on_step:
            on_step(sim, out, points)

        ego = sim.ego
        log['loc'].append(np.hypot(out['ego'].x - ego.x, out['ego'].y - ego.y))
        log['cte'].append(abs(out['path'].project(ego.x, ego.y)[1]))
        for b in truth:
            if np.hypot(b.x - ego.x, b.y - ego.y) < 35 and sim.t > 1.0:
                near = [o for o in out['objects'] if np.hypot(o.x - b.x, o.y - b.y) < 3.0]
                log['seen'].append(bool(near))
                if near:
                    o = min(near, key=lambda o: np.hypot(o.x - b.x, o.y - b.y))
                    log['vel'].append(np.hypot(o.vx - b.vx, o.vy - b.vy))
        sim.step(out['accel'], out['steer'], DT)
        s = sim.ref.project(ego.x, ego.y)[0]
        log['acc'].append(sim.accel)
        log['lat_acc'].append(abs(ego.v * sim.yaw_rate))
        log['gap'].append(sim.min_gap())
        if log['gap'][-1] <= 0:
            break

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float('nan')
    collided = log['gap'][-1] <= 0
    row = {
        'result': 'COLLISION' if collided else 'goal' if s >= s_goal else 'timeout',
        'violations': '+'.join(sim.violations) or '-',
        'progress_%': 100 * min(1.0, (s - s_start) / (s_goal - s_start)),
        'time_s': sim.t,
        'min_gap_m': min(log['gap']),
        'track_rms_m': rms(log['cte']),
        'loc_rms_m': rms(log['loc']),
        'recall_%': 100 * float(np.mean(log['seen'])) if log['seen'] else float('nan'),
        'vel_rms': rms(log['vel']),
        'min_acc': min(log['acc']),
        'max_lat_acc': max(log['lat_acc']),
    }
    for stage in ('perception', 'decision', 'path', 'speed', 'control'):
        row[f'{stage}_ms'] = float(np.mean(pipe.runtime[stage]))
    return row


def _name(value):
    if not isinstance(value, dict):
        return str(value)
    params = ','.join(f'{k}={_name(v)}' for k, v in (value.get('params') or {}).items())
    return value['name'] + (f'({params})' if params else '')


def average(rows):
    """Average numeric metrics over seeds; report the worst result and every violation."""
    order = ['goal', 'timeout', 'COLLISION']
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
           if not isinstance(rows[0][k], str)}
    broken = dict.fromkeys(v for r in rows for v in r['violations'].split('+') if v != '-')
    return {'result': max((r['result'] for r in rows), key=order.index),
            'violations': '+'.join(broken) or '-', **out}


def evaluate(cfg, seeds=1):
    load_plugins(cfg.get('plugins'))
    rows = []
    for name, scenario in cfg['scenarios'].items():
        for changed, stack in combinations(cfg):
            runs = [run(scenario, stack, seed) for seed in range(seeds)]
            rows.append({'scenario': name, **{k: _name(v) for k, v in changed.items()},
                         **average(runs)})
    return rows


def format_table(rows, digits=2):
    cells = [list(rows[0])]
    for r in rows:
        cells.append(['-' if isinstance(v, float) and not np.isfinite(v)
                      else f'{v:.{digits}f}' if isinstance(v, float) else str(v) for v in r.values()])
    width = [max(len(c[i]) for c in cells) for i in range(len(cells[0]))]
    lines = ['| ' + ' | '.join(v.ljust(w) for v, w in zip(c, width)) + ' |' for c in cells]
    lines.insert(1, '|' + '|'.join('-' * (w + 2) for w in width) + '|')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', help='experiment YAML')
    ap.add_argument('--csv', help='also write the results to this file')
    ap.add_argument('--seeds', type=int, default=1, help='average over N noise seeds')
    ap.add_argument('--list', action='store_true', help='list the available algorithms')
    args = ap.parse_args()
    if args.list:
        for category, names in available().items():
            print(f'{category:15s} {", ".join(names)}')
        return
    if not args.config:
        ap.error('give an experiment YAML or --list')
    if args.seeds < 1:
        ap.error('--seeds must be at least 1')
    rows = evaluate(load_config(args.config), args.seeds)
    print(format_table(rows))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
