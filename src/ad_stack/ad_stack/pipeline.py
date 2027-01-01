"""Connects the configured modules:
localization -> perception -> prediction -> decision -> planning -> control."""
import time
from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import modules  # noqa: F401  (registers the built-in algorithms)
from .geometry import rot
from .modules.perception import LidarDetector
from .registry import build, load_plugins
from .se3 import from_rpy, inv

DEFAULT_STACK = {
    'localization': 'ekf',
    'perception': 'lidar',            # 'lidar' or 'oracle' (ground-truth objects)
    'ground_removal': 'ransac',
    'clustering': 'grid',
    'tracker': 'kalman',
    'prediction': 'constant_velocity',
    'decision': 'none',              # traffic rules: 'rules'
    'lights': 'simulator',            # who reads the traffic lights: 'simulator' or 'camera'
    'path_planner': 'lattice',
    'speed_planner': 'st_dp',
    'lateral': 'lqr',
    'longitudinal': 'pid',
}


class Planner:
    """Prediction, decision and planning for one route."""

    def __init__(self, stack, ref, target_speed, route=None, timed=None):
        for name in ('prediction', 'decision', 'path_planner', 'speed_planner'):
            setattr(self, name, build(name, stack[name]))
        if hasattr(self.prediction, 'road_map') and route is not None:
            self.prediction.road_map = route.map
        self.decision.start(ref, target_speed, route)
        self.decided, self.ref = None, ref
        self._timed = timed or (lambda stage, fn, *args: fn(*args))

    def follow(self, path):
        """Without a map: continue on a longer version of the same path."""
        self.ref = self.decision.path = path

    def step(self, t, ego, objects, signals=None):
        """Returns objects with their prediction, path, acceleration and speed."""
        self.prediction.signals = signals or {}
        objects = self._timed('prediction', self.prediction.predict, objects, self.ref)
        self.decided = self._timed('decision', self.decision.decide, t, ego, objects, signals)
        self.ref = self.decided.path
        path = self._timed('path', self.path_planner.plan, ego, self.ref, objects)
        acc, speed = self._timed('speed', self.speed_planner.plan, ego, path,
                                 objects + self.decided.walls(), self.decided.speed)
        return objects, path, acc, speed


def to_world(boxes, ego):
    R = rot(ego.yaw)
    out = []
    for b in boxes:
        x, y = R @ [b.x, b.y] + [ego.x, ego.y]
        out.append(replace(b, x=x, y=y, yaw=b.yaw + ego.yaw))
    return out


class Pipeline:
    def __init__(self, stack, ref, target_speed, initial_state, plugins=(), route=None):
        load_plugins(plugins)
        unknown = set(stack) - set(DEFAULT_STACK)
        if unknown:
            raise ValueError(f'Unknown stack entries {sorted(unknown)}; '
                             f'expected {sorted(DEFAULT_STACK)}')
        stack = {**DEFAULT_STACK, **stack}
        if stack['perception'] not in ('lidar', 'oracle'):
            raise ValueError("perception must be 'lidar' or 'oracle'")
        self.detector = LidarDetector(stack) if stack['perception'] == 'lidar' else None
        reader = build('lights', stack['lights'])
        self.light_reader = reader if hasattr(reader, 'read') else None
        self.heads = route.map.heads() if route else []
        for name in ('localization', 'tracker', 'lateral', 'longitudinal'):
            setattr(self, name, build(name, stack[name]))
        self.localization.reset(initial_state)
        self.runtime, self.t = defaultdict(list), 0.0     # stage -> list of milliseconds
        self.planner = Planner(stack, ref, target_speed, route, self._timed)
        self.path_planner, self.speed_planner = self.planner.path_planner, self.planner.speed_planner

    def _timed(self, stage, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self.runtime[stage].append((time.perf_counter() - t0) * 1e3)
        return out

    def _perceive(self, ego, points, truth, dt):
        if self.detector is None:
            return truth
        return self.tracker.update(to_world(self.detector.detect(points), ego), dt)

    def step(self, dt, meas, points, truth, signals=None, camera=None):
        """camera: (image, K, pose of the camera on the car), only needed by `lights: camera`."""
        self.t += dt
        ego = self._timed('localization', self.localization.step, dt, meas)
        if self.light_reader and self.heads:
            image, K, mount = camera
            pose = from_rpy(ego.x, ego.y, 0, 0, 0, np.degrees(ego.yaw)) @ mount
            self.readings, signals = self._timed('lights', self.light_reader.read, self.t, image, self.heads, K,
                                                 inv(pose))
        objects = self._timed('perception', self._perceive, ego, points, truth, dt)
        objects, path, acc, speed = self.planner.step(self.t, ego, objects, signals)
        steer = self._timed('control', self.lateral.steer, ego, path, dt)
        acc = self.longitudinal.accel(ego, acc, speed, dt)
        if not np.isfinite([acc, steer]).all():
            raise FloatingPointError('controller produced a non-finite command')
        return {'ego': ego, 'objects': objects, 'path': path, 'accel': acc, 'steer': steer,
                'speed': speed, 'decision': self.planner.decided, 'signals': signals}
