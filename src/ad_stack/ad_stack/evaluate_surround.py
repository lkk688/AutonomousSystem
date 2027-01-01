"""Compare large surround-view models: 3D detection, occupancy and end-to-end driving.

  python3 -m ad_stack.evaluate_surround surround_nuscenes.yaml --scenes 10 [--jobs 2]
  python3 -m ad_stack.evaluate_surround end_to_end.yaml --clips 40

Models with a `python` entry run in their own environment. Metrics are computed here, so this
interpreter needs nuscenes-devkit for nuScenes experiments.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .evaluate import format_table, load_config_file
from .external import build_model, expand


def _prefetch(items, load, ahead=4):
    """Yield load(item) in order while the next ones are loaded in the background."""
    with ThreadPoolExecutor(ahead) as pool:
        queue = []
        for item in items:
            queue.append(pool.submit(load, item))
            if len(queue) > ahead:
                yield queue.pop(0).result()
        for q in queue:
            yield q.result()


def _run_scenes(args):
    """Run all models on some scenes, frame by frame in temporal order."""
    cfg, root, index, first = args
    from .nuscenes_data import (NuScenesFrames, OccupancyMetric, command, future_path,
                                global_boxes, load_occupancy)
    data = NuScenesFrames(root, index, cfg.get('jpeg', False))
    models = {k: build_model(v, cfg.get('plugins')) for k, v in cfg['models'].items()}
    boxes, occ, ms = {k: {} for k in models}, {}, {k: [] for k in models}
    plans, roads = {k: {} for k in models}, {k: {} for k in models}
    t0 = time.time()
    for n, frame in enumerate(_prefetch(range(len(data)), data.__getitem__)):
        record, truth = index[n], None
        frame['command'] = command(future_path(index, n)[0])
        for k, model in models.items():
            t = time.perf_counter()
            out = model.run(frame)
            ms[k].append((time.perf_counter() - t) * 1e3)
            if 'boxes' in out:
                boxes[k][record['token']] = global_boxes(out, record)
            if 'trajectory' in out:
                plans[k][record['token']] = out['trajectory']
            if 'map_lines' in out or 'lane_points' in out:
                roads[k][record['token']] = {a: out[a] for a in out if a[:4] in ('map_', 'lane')}
            if 'occupancy' in out:
                truth = truth or load_occupancy(root, record)
                if truth is not None:
                    occ.setdefault(k, OccupancyMetric()).add(out['occupancy'], *truth)
        if first and (n + 1) % 100 == 0:
            print(f'{n + 1}/{len(data)} frames, {(time.time() - t0) / (n + 1):.2f} s per frame',
                  flush=True)
    for m in models.values():
        if hasattr(m, 'close'):
            m.close()
    return ({k: v for k, v in boxes.items() if v}, {k: m.confusion for k, m in occ.items()}, ms,
            plans, roads)


def _road_tables(nusc, index, name, found, speed, metrics, limit=0.4):
    """Rows for the road lines of one model. `metrics` keeps the labels between models."""
    from .nuscenes_map import LaneMetric, MapMetric
    if not metrics:
        try:
            metrics.update(map=MapMetric(nusc, index), lane=LaneMetric(nusc, index))
        except FileNotFoundError as e:
            print(f'Road lines are not scored: {e}', flush=True)
            metrics.update(map=None, lane=None)
    rows, lines = {}, {}
    if metrics['map'] is None:
        return rows
    if 'map_lines' in next(iter(found.values())):
        rows['Road lines'] = {'model': name, **metrics['map'](found), 'ms': speed}
    for token, r in found.items():
        if 'map_lines' in r:                               # sure ones, without crossings
            keep = (r['map_scores'] > limit) & (r['map_labels'] > 0)
            lines[token] = list(r['map_lines'][keep])
        else:
            lines[token] = np.split(r['lane_points'], np.cumsum(r['lane_sizes'])[:-1])
    rows['Lines on the road ahead'] = {'model': name, **metrics['lane'](lines), 'ms': speed}
    return rows


def evaluate_nuscenes(cfg, scenes=0, jobs=1):
    from nuscenes import NuScenes

    from .nuscenes_data import DetectionMetric, OccupancyMetric, PlanningMetric, load_index
    root = expand(cfg.get('root', '${NUSCENES_ROOT}'))
    split = cfg.get('split', 'val')
    nusc = NuScenes('v1.0-trainval', root, verbose=False)
    index = load_index(nusc, split, cfg.get('index_cache') and expand(cfg['index_cache']))
    names = list(dict.fromkeys(r['scene'] for r in index))
    if scenes:                                             # spread over the split
        names = names[::max(1, len(names) // scenes)][:scenes]
    jobs = min(jobs, len(names))
    parts = [set(names[k::jobs]) for k in range(jobs)]
    work = [(cfg, root, [r for r in index if r['scene'] in p], k == 0)
            for k, p in enumerate(parts)]
    if jobs == 1:
        shards = [_run_scenes(work[0])]
    else:
        with mp.get_context('spawn').Pool(jobs) as pool:
            shards = pool.map(_run_scenes, work)
    tokens = [r['token'] for r in index if r['scene'] in set(names)]
    print(f'{len(tokens)} frames from {len(names)} scenes', flush=True)

    tables, metric = {'3D detection': [], 'Planning, open loop': [], 'Occupancy': [],
                      'Road lines': [], 'Lines on the road ahead': []}, None
    used, road_metrics = [r for r in index if r['scene'] in set(names)], {}
    for name in cfg['models']:
        speed = float(np.median(np.concatenate([s[2][name] for s in shards])))
        found = {t: b for s in shards for t, b in s[0].get(name, {}).items()}
        if found:
            metric = metric or DetectionMetric(nusc, split, tokens)
            tables['3D detection'].append({'model': name, **metric(found), 'ms': speed})
        paths = {t: p for s in shards for t, p in s[3].get(name, {}).items()}
        if paths:
            tables['Planning, open loop'].append(
                {'model': name, **PlanningMetric(nusc, index)(paths), 'ms': speed})
        roads = {t: o for s in shards for t, o in s[4].get(name, {}).items()}
        if roads:
            for table, row in _road_tables(nusc, used, name, roads, speed, road_metrics).items():
                tables[table].append(row)
        grids = [s[1][name] for s in shards if name in s[1]]
        if grids:
            occ = OccupancyMetric()
            occ.confusion = sum(grids)
            tables['Occupancy'].append({'model': name, **occ.result(), 'ms': speed})
    return tables


def evaluate_driving(cfg, clips=0):
    """Open-loop error of predicted trajectories. Compare distributions, never single clips."""
    import pandas as pd
    ids = pd.read_parquet(expand(cfg['clip_list']))['clip_id'].tolist()[cfg.get('start', 0):]
    ids = ids[:clips or cfg.get('clips', 40)]
    rows = []
    for name, spec in cfg['models'].items():
        model, runs = build_model(spec, cfg.get('plugins')), []
        for n, clip in enumerate(ids):
            try:
                out = model.run({'clip': clip})
            except RuntimeError as e:
                print(f'skipped {clip}: {str(e).strip().splitlines()[-1]}', flush=True)
                continue
            k = min(len(out['trajectory']), len(out['truth']))
            err = np.linalg.norm(out['trajectory'][:k] - out['truth'][:k], axis=1)
            runs.append([err.mean(), err[9], err[29], out['model_ms']])
            print(f'{n + 1}/{len(ids)} {clip[:8]} mean {err.mean():.2f} m  {out["reasoning"][:90]}',
                  flush=True)
        if hasattr(model, 'close'):
            model.close()
        if runs:
            r = np.array(runs)
            rows.append({'model': name, 'clips': len(r), 'mean_m': r[:, 0].mean(),
                         'median_m': np.median(r[:, 0]), 'p10_m': np.percentile(r[:, 0], 10),
                         'p90_m': np.percentile(r[:, 0], 90), 'at_1s_m': r[:, 1].mean(),
                         'at_3s_m': r[:, 2].mean(), 'ms': np.median(r[:, 3])})
    return {'End-to-end driving, open loop': rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--scenes', type=int, default=10, help='nuScenes: 0 uses all 150')
    ap.add_argument('--clips', type=int, default=0, help='driving: number of clips')
    ap.add_argument('--jobs', type=int, default=1, help='processes, each loading every model')
    ap.add_argument('--only', nargs='+', help='run only these models of the config')
    ap.add_argument('--csv', help='write <name>_<table>.csv files')
    args = ap.parse_args()
    cfg = load_config_file(args.config)
    enabled = {k: v for k, v in cfg['models'].items() if v.pop('enabled', True) or args.only}
    if args.only:
        missing = set(args.only) - set(enabled)
        if missing:
            ap.error(f'unknown models {sorted(missing)}; the config has {sorted(enabled)}')
        enabled = {k: enabled[k] for k in args.only}
    cfg['models'] = enabled
    try:
        expand({k: v for k, v in cfg.items() if k != 'models'} | enabled)
    except ValueError as e:
        ap.error(f'{e}. The top of {args.config} explains the variables.')
    if cfg.get('task') == 'driving':
        tables = evaluate_driving(cfg, args.clips)
    else:
        tables = evaluate_nuscenes(cfg, args.scenes, max(1, args.jobs))
    for title, rows in tables.items():
        if not rows:
            continue
        rows = [{k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()}
                for r in rows]
        print(f'\n{title}\n{format_table(rows, 3)}')
        if args.csv:
            path = f'{os.path.splitext(args.csv)[0]}_{title.split(",")[0].replace(" ", "_")}.csv'
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
