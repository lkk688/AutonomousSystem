"""Our stack drives the car in CARLA: sensors of our rig, any detector, traffic rules, planning and control.

  python -m ad_stack.carla_drive carla_drive.yaml --only oracle bevfusion [--routes 3] [--keep LOG]

Every stack drives the same routes in the same traffic. A referee that only looks at the simulator counts collisions,
red lights and how far the car got.
"""
import argparse
import csv
import os
import time
from dataclasses import replace

import numpy as np

from . import modules  # noqa: F401
from . import se3
from .carla_data import GROUPS, LIDAR_TO_EGO, PINHOLE
from .carla_map import CarlaMap
from .carla_world import CarlaWorld
from .evaluate import _beside, format_table, load_config_file
from .evaluate_carla import KINDS, Around, boxes_of
from .external import build_detector, build_model
from .geometry import FRONT, REAR, Box, State
from .modules.perception import CorridorGuard
from .modules.surround import CAMERAS
from .pipeline import Pipeline
from .reflectivity import reflect
from .registry import load_plugins


def still(frame, lidars=None, like='kitti'):
    """Points [N, 4] of a frame without motion distortion, in the axes of the car at its end."""
    p = frame.points
    ok = ~((p[:, 0] > -1.3) & (p[:, 0] < 4.0) & (np.abs(p[:, 1]) < 1.1))                       # our own car
    if lidars is not None:
        ok &= np.isin(p[:, 4], lidars)
    p = p[ok]
    step = np.searchsorted([t for t, _ in frame.steps], frame.times[ok] - 1e-6)
    back = se3.inv(frame.pose)
    T, turn = back @ np.stack([x for _, x in frame.steps]), np.arctan2(frame.pose[1, 0], frame.pose[0, 0])
    xyz = np.einsum('nij,nj->ni', T[step, :3, :3], p[:, :3]) + T[step, :3, 3]
    things = []
    for b in frame.objects:
        x, y, z = back[:3, :3] @ [b.x, b.y, b.z] + back[:3, 3]
        things.append((x, y, z, b.length, b.width, b.height, b.yaw - turn, GROUPS[b.label], b.id))
    return np.c_[xyz, reflect(xyz, things, like, int(frame.time * 1000))].astype(np.float32)


class Eyes:
    """Any of our detectors as the `detector` of the pipeline: detect(Frame) -> [Box] in the axes of the car."""

    def __init__(self, entry, models, rig, plugins=()):
        self.entry, self.rig, self.past, self.run = entry, rig, [], 0
        names = [x.name for x in rig.lidars]
        self.lidars = [names.index(n) for n in entry['lidars']] if entry.get('lidars') else None
        self.min_score = entry.get('min_score', 0.3)
        self.guard = CorridorGuard() if entry.get('guard') else None
        self.path = None                                         # where the car is going, [N, 2] in the world
        if 'detector3d' in entry:
            self.model, self.around = None, Around(build_detector('detector3d', entry['detector3d'], plugins))
        else:
            self.spec = models[entry['model']] if isinstance(entry['model'], str) else entry['model']
            self.model = build_model({k: v for k, v in self.spec.items()
                                      if k not in ('cameras', 'lidar', 'sweeps', 'merge')}, plugins)

    @staticmethod
    def needs_images(entry, models):
        if not entry or 'model' not in entry:
            return False
        spec = models[entry['model']] if isinstance(entry['model'], str) else entry['model']
        return spec.get('cameras', True)

    def reset(self):
        self.past, self.run, self.path = [], self.run + 1, None

    def detect(self, frame):
        if self.model is None:
            found = self.around.detect(still(frame, self.lidars).astype(float))
        else:
            found = boxes_of(self.model.run(self._surround(frame)))
        boxes = [Box(x, y, yaw, length, width, label=KINDS[k], score=s) for x, y, s, k, yaw, length, width in found
                 if s >= self.min_score]
        if self.guard:
            path = self.path
            if path is not None:
                path = se3.apply(se3.inv(frame.pose), np.c_[path, np.full(len(path), frame.pose[2, 3])])[:, :2]
            boxes = self.guard.add(still(frame), boxes, path)
        return boxes

    def _surround(self, frame):
        self.past = (self.past + [(frame.time, frame.pose, still(frame, self.lidars, 'nuscenes'))])[-6:]
        to_lidar, parts = se3.inv(LIDAR_TO_EGO), []
        for time_, pose, p in self.past[::-1]:
            T = to_lidar @ se3.inv(frame.pose) @ pose
            parts.append(np.c_[se3.apply(T, p[:, :3]), p[:, 3], np.full(len(p), frame.time - time_)])
        out = {'points': np.concatenate(parts).astype(np.float32), 'sweep_sizes': np.array([len(p) for p in parts]),
               'time': frame.time, 'scene': f'run{self.run}', 'lidar_to_ego': LIDAR_TO_EGO, 'ego_to_global': frame.pose,
               'command': 'straight'}
        if frame.images:
            import cv2
            by_name = {c.name: c for c in self.rig.cameras}
            images, matrices = [], []
            for name in CAMERAS:
                c, im = by_name[name], frame.images[name]
                if c.size != (1600, 900) or abs(c.K[1, 2] - 450) > 1:
                    im = cv2.warpPerspective(im, PINHOLE @ np.linalg.inv(c.K), (1600, 900))
                    matrices.append(PINHOLE)
                else:
                    matrices.append(c.K)
                images.append(im)
            mounts = np.stack([by_name[n].optical for n in CAMERAS])
            out.update(images=np.stack(images), intrinsics=np.stack(matrices), cam_to_ego=mounts,
                       cam_to_lidar=to_lidar @ mounts, cam_time=np.full(6, frame.time))
        return out


class Referee:
    def __init__(self, road, route):
        self.road, self.path, self.start = road, route.planned(), None
        self.red, self.hits, self.acc, self.last, self.v = [], [], [], None, None

    def look(self, frame, signals):
        s, d = self.path.path.project(*frame.pose[:2, 3])
        self.start = s if self.start is None else self.start
        front = s + FRONT
        if self.last is not None:
            for name, _, end in self.path.spans:
                light = self.road.lanes[name].light
                if light and self.last < end <= front and signals.get(light) == 'red':
                    self.red.append(round(frame.time, 1))
            self.acc.append((frame.speed - self.v) / 0.1)
        self.last, self.v, self.s = front, frame.speed, s
        self.hits += [(round(frame.time, 1), h) for h in frame.collisions]

    def row(self, time, arrived):
        total = self.path.path.length - self.start
        smooth = np.convolve(self.acc, np.ones(3) / 3, 'valid') if len(self.acc) > 3 else np.zeros(1)
        return {'result': 'COLLISION' if self.hits else 'goal' if arrived else 'timeout',
                'red_lights': len(self.red), 'progress_%': min(100.0, 100 * (self.s - self.start + FRONT + 1) / total),
                'time_s': time, 'min_acc': float(smooth.min())}


def contact(frame, objects, reach=1.5):
    """Where the nearest object touches the car: 'front', 'side' or 'rear'; 'unknown' if nothing is near."""
    back, turn = se3.inv(frame.pose), np.arctan2(frame.pose[1, 0], frame.pose[0, 0])
    u, best = np.linspace(-0.5, 0.5, 41), (reach, 'unknown')
    edge = np.array([(a, s / 2) for a in u for s in (-1, 1)] + [(s / 2, a) for a in u for s in (-1, 1)])
    for b in objects:
        x, y = (back[:3, :3] @ [b.x, b.y, frame.pose[2, 3]] + back[:3, 3])[:2]
        c, s = np.cos(b.yaw - turn), np.sin(b.yaw - turn)
        p = edge * [b.length, b.width] @ np.array([[c, s], [-s, c]]) + [x, y]
        gap = np.hypot(np.maximum(np.maximum(-REAR - p[:, 0], p[:, 0] - FRONT), 0),
                       np.maximum(np.abs(p[:, 1]) - 0.95, 0))
        if gap.min() < best[0]:
            inside = p[gap < gap.min() + 0.1]
            most = inside[:, 0].max()
            best = gap.min(), 'front' if most > FRONT - 1 else 'rear' if most < 0 else 'side'
    return best[1]


def drive(world, cfg, entry, models, seed, duration, eyes=None, on_step=None):
    """One route. Returns a row of metrics."""
    rng = np.random.default_rng(seed)
    places = world.map.get_spawn_points()
    for _ in range(50):                                          # a place with a road ahead
        place = places[int(rng.integers(len(places)))]
        w = world.map.get_waypoint(place.location)
        if not w.is_junction:
            road = CarlaMap(world.world, place.location, speed_limit=cfg.get('speed_limit', 8.3))
            here = road.lanes_at(place.location.x, -place.location.y, -np.radians(place.rotation.yaw))
            if here:
                route = road.wander(here[0][0], here[0][1], cfg.get('length', 200.0), rng)
                if sum(road.lanes[n].path.length for n in route.lanes) > 0.6 * cfg.get('length', 200.0):
                    break
    else:
        raise RuntimeError('No suitable route on this map')
    world.start(place)
    world.rng = np.random.default_rng(seed)
    world.add_traffic(cfg.get('vehicles', 40), cfg.get('walkers', 30))
    world.control(-1.0, 0.0)
    world.idle(15)                                               # they start a little above the road
    frame = world.step()
    p = frame.pose
    ego = State(p[0, 3], p[1, 3], float(np.arctan2(p[1, 0], p[0, 0])), frame.speed)
    stack = {**cfg['stack'], **(entry.get('stack') or {}), 'perception': 'lidar' if eyes else 'oracle'}
    pipe = Pipeline(stack, route.path, cfg.get('speed_limit', 8.3), ego, cfg.get('plugins') or (), route)
    if eyes:
        eyes.reset()
        pipe.detector = eyes
    referee, noise, arrived, begin = Referee(road, route), np.random.default_rng(seed + 1), False, time.time()
    for k in range(int(duration / world.frame)):
        p, signals = frame.pose, road.signals()
        referee.look(frame, signals)
        truth = State(p[0, 3], p[1, 3], float(np.arctan2(p[1, 0], p[0, 0])), frame.speed)
        meas = {'v': max(0.0, frame.speed + noise.normal(0, 0.05)), 'yaw_rate': frame.yaw_rate + noise.normal(0, 0.005),
                'gnss': p[:2, 3] + noise.normal(0, cfg.get('gnss_noise', 0.1), 2), 'truth': truth}
        near = [replace(b, label=b.label) for b in frame.objects if np.hypot(b.x - p[0, 3], b.y - p[1, 3]) < 60]
        out = pipe.step(world.frame, meas, frame, near, signals)
        if eyes:
            eyes.path = out['path'].xy
        if on_step:
            on_step(frame, out, route, near)
        if referee.hits or referee.red and cfg.get('stop_at_red', False):
            break
        if route.final and route.path.length - route.path.project(*p[:2, 3])[0] < FRONT + 8 and frame.speed < 0.3:
            arrived = True
            break
        world.control(out['accel'], out['steer'])
        frame = world.step()
    row = referee.row(frame.time, arrived)
    row['hit'] = referee.hits[0][1] if referee.hits else '-'
    row['where'] = contact(frame, near) if referee.hits else '-'
    row['perception_ms'] = float(np.median(pipe.runtime['perception']))
    row['s_per_s'] = (time.time() - begin) / max(frame.time, 0.1)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--routes', type=int, default=3)
    ap.add_argument('--first', type=int, default=0, help='number of the first route')
    ap.add_argument('--town')
    ap.add_argument('--keep', help='folder for what happened in each step')
    ap.add_argument('--csv')
    ap.add_argument('--port', type=int)
    ap.add_argument('--tm-port', type=int, default=8000)
    a = ap.parse_args()
    cfg = load_config_file(a.config)
    load_plugins(cfg.get('plugins'))
    models = load_config_file(_beside(a.config, cfg['models']))['models'] if cfg.get('models') else {}
    unknown = set(a.only or ()) - set(cfg['entries'])
    if unknown:
        raise SystemExit(f'Unknown entries {sorted(unknown)}; expected {sorted(cfg["entries"])}')
    rows = []
    for name, entry in cfg['entries'].items():
        entry = entry or {}
        if a.only and name not in a.only:
            continue
        sees = entry.get('eyes')
        with CarlaWorld(cfg['rig'], a.town or cfg.get('town'), port=a.port, tm_port=a.tm_port,
                        weather=cfg.get('weather'), images=Eyes.needs_images(sees, models)) as world:
            if not sees:
                world.rig.lidars = []
            eyes = Eyes(sees, models, world.rig, cfg.get('plugins') or ()) if sees else None
            for n in range(a.first, a.first + a.routes):
                log = Log(f'{a.keep}/{name}_{n}') if a.keep else None
                world.traffic.set_random_device_seed(n)
                row = {'name': name, 'route': n,
                       **drive(world, cfg, entry, models, n, cfg.get('duration', 90.0), eyes, log)}
                if log:
                    log.close(row)
                print(row, flush=True)
                rows.append(row)
                world.clear()
    print(format_table(rows))
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    os._exit(0)


class Log:
    """Keeps what is needed to draw the drive later."""

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.folder, self.rows, self.n = folder, [], 0

    def __call__(self, frame, out, route, truth):
        def boxes(items):
            return np.array([[b.x, b.y, b.yaw, b.length, b.width, b.vx, b.vy] for b in items]).reshape(-1, 7)
        near = np.abs(frame.points[:, 2] - 1.2) < 1.0 if frame.points is not None else None
        np.savez_compressed(f'{self.folder}/{self.n:04d}.npz', pose=frame.pose, speed=frame.speed, accel=out['accel'],
                            steer=out['steer'], objects=boxes(out['objects']), truth=boxes(truth), path=out['path'].xy,
                            reason=out['decision'].reason, time=frame.time,
                            points=np.zeros((0, 3)) if near is None else frame.points[near][::4, :3].astype(np.float32))
        if 'CAM_FRONT' in frame.images:
            from PIL import Image
            Image.fromarray(frame.images['CAM_FRONT']).save(f'{self.folder}/{self.n:04d}.jpg', quality=85)
        self.n += 1

    def close(self, row):
        import json
        with open(f'{self.folder}/result.json', 'w') as f:
            json.dump({k: v if isinstance(v, (str, int)) else float(v) for k, v in row.items()}, f)


if __name__ == '__main__':
    main()
