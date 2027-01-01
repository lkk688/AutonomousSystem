"""IMU, wheels, GNSS and LiDAR of a simulated drive, with the errors that real ones have.

SensorDrive(dataset, sensors) yields (arrival time, kind, data) in the order in which a computer would get them:
'imu' (t, gyro, accel), 'wheels' (t, speed), 'gnss' (t, position, sigma), 'lidar' (times, points). `true(t)` is the
pose of the car. The world is flat.
"""
import heapq

import numpy as np
from scipy.interpolate import CubicSpline

from . import se3
from .datasets import load_dataset

DEFAULTS = {
    'imu_rate': 100.0, 'gyro_offset': [0.1, -0.1, 0.1], 'accel_offset': [0.05, -0.05, 0.05],     # deg/s; m/s^2
    'gyro_noise': 0.05, 'accel_noise': 0.05, 'imu_position': [1.2, 0.0, 1.3],                    # deg/s; m/s^2; m
    'wheel_rate': 50.0, 'wheel_noise': 0.03, 'wheel_scale': 1.0,                                 # m/s
    'gnss': True, 'gnss_rate': 10.0, 'gnss_noise': 0.05, 'gnss_wander': 0.0,     # m; slow error, as from reflections
    'gnss_antenna': [0.7, 0.3, 1.6], 'gnss_gap': None, 'gnss_jump': None,        # parts of the drive, e.g. [0.4, 0.6]
    'gnss_only_first': None,                                                     # s
    'lidar': True, 'lidar_delay': 0.1, 'seed': 0,                                                # s
}


class SensorDrive:

    def __init__(self, dataset, sensors=None):
        unknown = set(sensors or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'Unknown sensor settings {sorted(unknown)}; expected {sorted(DEFAULTS)}')
        self.cfg = {**DEFAULTS, **(sensors or {})}
        self.data = load_dataset(dataset)
        P = np.array([[*T[:3, 3], np.arctan2(T[1, 0], T[0, 0])] for T in self.data.poses])
        P[:, 3] = np.unwrap(P[:, 3])
        self.t = np.arange(len(P)) * 0.1 + 0.05                                  # the middle of each sweep
        self.path, self.end = CubicSpline(self.t, P), float(self.t[-1])

    def true(self, t):
        x, y, z, yaw = self.path(t)
        return se3.from_rpy(x, y, z, 0, 0, np.degrees(yaw))

    def true_speed(self, t):
        return float(np.hypot(*self.path(t, 1)[:2]))

    def _within(self, part, t):
        return part is not None and part[0] <= (t - self.t[0]) / (self.end - self.t[0]) <= part[1]

    def _imu(self, rng):
        c, arm = self.cfg, np.array(self.cfg['imu_position'], float)
        for t in np.arange(self.t[0], self.end, 1 / c['imu_rate']):
            R = self.true(t)[:3, :3]
            w, turn = np.array([0, 0, self.path(t, 1)[3]]), np.array([0, 0, self.path(t, 2)[3]])
            a = R.T @ (self.path(t, 2)[:3] + [0, 0, 9.81]) + np.cross(w, np.cross(w, arm)) + np.cross(turn, arm)
            yield t + 0.002, 'imu', (t, w + np.radians(c['gyro_offset'] + rng.normal(0, c['gyro_noise'], 3)),
                                     a + c['accel_offset'] + rng.normal(0, c['accel_noise'], 3))

    def _wheels(self, rng):
        c = self.cfg
        for t in np.arange(self.t[0], self.end, 1 / c['wheel_rate']):
            v = self.true_speed(t)
            yield t + 0.005, 'wheels', (t, v * c['wheel_scale'] + (rng.normal(0, c['wheel_noise']) if v > 0.1 else 0))

    def _gnss(self, rng):
        c, dt, slow = self.cfg, 1 / self.cfg['gnss_rate'], rng.normal(0, self.cfg['gnss_wander'], 3)
        keep = np.exp(-dt / 20.0)
        for t in np.arange(self.t[0], self.end, dt):
            slow = keep * slow + np.sqrt(1 - keep ** 2) * rng.normal(0, c['gnss_wander'], 3)
            if self._within(c['gnss_gap'], t) or (c['gnss_only_first'] and t > self.t[0] + c['gnss_only_first']):
                continue
            p = se3.apply(self.true(t), np.array([c['gnss_antenna']], float))[0]
            p = p + slow + rng.normal(0, c['gnss_noise'], 3) + ([4, 3, 0] if self._within(c['gnss_jump'], t) else 0)
            yield t + 0.05, 'gnss', (t, p, float(np.hypot(c['gnss_noise'], c['gnss_wander'])))

    def _lidar(self):
        for t, (pts, part, _) in zip(self.t, self.data):
            yield t + 0.05 + self.cfg['lidar_delay'], 'lidar', (t - 0.05 + part * 0.1, pts)

    def __iter__(self):
        rng = [np.random.default_rng((self.cfg['seed'], k)) for k in range(3)]
        streams = [self._imu(rng[0]), self._wheels(rng[1])]
        if self.cfg['gnss']:
            streams.append(self._gnss(rng[2]))
        if self.cfg['lidar']:
            streams.append(self._lidar())
        return heapq.merge(*streams, key=lambda e: e[0])
