"""Connects the configured modules: localization -> perception -> prediction -> planning -> control."""
import time
from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import modules  # noqa: F401  (registers the built-in algorithms)
from .geometry import rot
from .modules.perception import LidarDetector
from .registry import build, load_plugins

DEFAULT_STACK = {
    'localization': 'ekf',
    'perception': 'lidar',            # 'lidar' or 'oracle' (ground-truth objects)
    'ground_removal': 'ransac',
    'clustering': 'grid',
    'tracker': 'kalman',
    'prediction': 'constant_velocity',
    'path_planner': 'lattice',
    'speed_planner': 'st_dp',
    'lateral': 'lqr',
    'longitudinal': 'pid',
}


def to_world(boxes, ego):
    R = rot(ego.yaw)
    out = []
    for b in boxes:
        x, y = R @ [b.x, b.y] + [ego.x, ego.y]
        out.append(replace(b, x=x, y=y, yaw=b.yaw + ego.yaw))
    return out


class Pipeline:
    def __init__(self, stack, ref, target_speed, initial_state, plugins=()):
        load_plugins(plugins)
        unknown = set(stack) - set(DEFAULT_STACK)
        if unknown:
            raise ValueError(f'Unknown stack entries {sorted(unknown)}; '
                             f'expected {sorted(DEFAULT_STACK)}')
        stack = {**DEFAULT_STACK, **stack}
        if stack['perception'] not in ('lidar', 'oracle'):
            raise ValueError("perception must be 'lidar' or 'oracle'")
        self.ref, self.target_speed = ref, target_speed
        self.detector = LidarDetector(stack) if stack['perception'] == 'lidar' else None
        for name in ('localization', 'tracker', 'prediction', 'path_planner', 'speed_planner',
                     'lateral', 'longitudinal'):
            setattr(self, name, build(name, stack[name]))
        self.localization.reset(initial_state)
        self.runtime = defaultdict(list)                  # stage -> list of milliseconds

    def _timed(self, stage, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self.runtime[stage].append((time.perf_counter() - t0) * 1e3)
        return out

    def _perceive(self, ego, points, truth, dt):
        if self.detector is None:
            return truth
        return self.tracker.update(to_world(self.detector.detect(points), ego), dt)

    def step(self, dt, meas, points, truth):
        ego = self._timed('localization', self.localization.step, dt, meas)
        objects = self._timed('perception', self._perceive, ego, points, truth, dt)
        objects = self._timed('prediction', self.prediction.predict, objects, self.ref)
        path = self._timed('path', self.path_planner.plan, ego, self.ref, objects)
        acc, speed = self._timed('speed', self.speed_planner.plan, ego, path, objects,
                                 self.target_speed)
        steer = self._timed('control', self.lateral.steer, ego, path, dt)
        acc = self.longitudinal.accel(ego, acc, speed, dt)
        if not np.isfinite([acc, steer]).all():
            raise FloatingPointError('controller produced a non-finite command')
        return {'ego': ego, 'objects': objects, 'path': path, 'accel': acc, 'steer': steer,
                'speed': speed}
