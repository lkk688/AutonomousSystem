"""Localization from IMU, wheel speed, GNSS and LiDAR: an error-state Kalman filter.

The IMU carries the pose on, 100 times per second or more. The other sensors correct it when they have something to
say: wheels (speed, and that a car does not slide sideways), GNSS (position) and LiDAR (pose in a map). They arrive
late, LiDAR after about 0.1 s, so the filter remembers the last seconds, goes back to the time of the measurement and
replays what came after it.

State: position, velocity, attitude, gyro offset, accelerometer offset. Its frame is the rear axle on the ground
(base_link); x forward, y left, z up. The error state has 15 numbers; the attitude error is in the car's frame.

Localizer puts the parts together, in one of two ways:

- With a prior map, or without LiDAR, everything corrects one filter that works in the frame `map`.
- With LiDAR but no prior map, the filter works in a frame `odom` of its own, which starts where the car started and
  drifts slowly. It gets IMU, wheels and LiDAR; GNSS only tells how odom lies in the map (Alignment). If both
  corrected one filter, the map that LiDAR builds would keep the heading error of the start for ever.
"""
import bisect
import functools
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from . import modules  # noqa: F401
from . import se3
from .modules.registration import PointMap, downsample
from .registry import build

GRAVITY = np.array([0.0, 0.0, -9.81])
P, V, A, BG, BA = (slice(3 * i, 3 * i + 3) for i in range(5))

DEFAULTS = {
    'imu': {'position': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0],        # on the car: m; roll, pitch, yaw in deg
            'sigma_gyro': 0.002, 'sigma_accel': 0.05,                        # rad/s and m/s^2, per sqrt(Hz)
            'drift_gyro': 2e-5, 'drift_accel': 2e-3},
    'wheels': {'use': True, 'sigma': 0.1, 'sigma_side': 0.1, 'scale': 1.0},
    'gnss': {'use': True, 'antenna': [0.0, 0.0, 1.5], 'sigma': 0.5, 'gate': 16.3, 'patience': 20},
    'lidar': {'use': True, 'registration': 'icp_plane', 'sigma': 0.05, 'sigma_deg': 0.15, 'gate': 30.0,
              'min_fitness': 0.5, 'map_resolution': 0.4, 'scan_resolution': 1.2, 'min_range': 3.0, 'max_range': 80.0,
              'max_dist': 1.5},
    'align': {'drift': 0.01, 'reach': 300.0, 'min_way': 5.0},                # odometry error per m; m; m
    'history': 2.0,                # s
}


def options(cfg):
    """The defaults with the changes of a config; unknown names are errors."""
    out = {}
    for k in cfg or {}:
        if k not in DEFAULTS:
            raise ValueError(f'Unknown fusion entry "{k}"; expected {sorted(DEFAULTS)}')
    for k, default in DEFAULTS.items():
        given = (cfg or {}).get(k, default)
        if isinstance(default, dict):
            unknown = set(given) - set(default)
            if unknown:
                raise ValueError(f'Unknown entries {sorted(unknown)} in fusion/{k}; expected {sorted(default)}')
            given = {**default, **given}
        out[k] = given
    return out


@dataclass
class Nominal:
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ba: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def pose(self):
        return se3.make(self.R, self.p)


def turn(w):
    """Rotation matrix of a rotation vector."""
    return Rotation.from_rotvec(w).as_matrix()


def cross(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


@dataclass
class Step:
    """One IMU sample and the state after it."""
    t: float
    gyro: np.ndarray
    accel: np.ndarray
    x: Nominal
    cov: np.ndarray
    updates: list = field(default_factory=list)


class Filter:
    """add_imu, add_speed, add_position and add_pose, in any order; `at` and `latest` give the pose."""

    def __init__(self, cfg=None):
        self.cfg = options(cfg)
        c = self.cfg['imu']
        self.arm, self.mount = np.array(c['position'], float), se3.from_rpy(0, 0, 0, *c['rotation'])[:3, :3]
        self.steps, self.rejected, self.outliers = [], {}, 0

    @property
    def ready(self):
        return bool(self.steps)

    @property
    def latest(self):
        return self.steps[-1]

    def start(self, t, pose, speed=0.0, sigma=(0.5, 2.0), gyro_offset=None):
        """sigma: uncertainty of the position in m and of the heading in degrees."""
        x = Nominal(pose[:3, 3].copy(), pose[:3, :3] @ [speed, 0, 0], pose[:3, :3].copy())
        if gyro_offset is not None:
            x.bg = np.array(gyro_offset, float)
        level = np.radians(1.0)
        cov = np.diag(np.r_[np.full(3, sigma[0]), 0.5, 0.5, 0.2, level, level, np.radians(sigma[1]),
                            np.full(3, 0.005), np.full(3, 0.1)] ** 2)
        self.steps = [Step(t, x.bg.copy(), x.R.T @ -GRAVITY, x, cov)]
        self.outliers = 0

    # Motion

    def add_imu(self, t, gyro, accel):
        """Angular rate in rad/s and acceleration including gravity in m/s^2, as the IMU measures them."""
        if not self.ready or t <= self.latest.t:
            return
        gyro, accel = self.mount @ np.asarray(gyro, float), self.mount @ np.asarray(accel, float)
        # The IMU is not at the rear axle: in a curve, and while the turning gets faster, it feels more.
        faster = (gyro - self.latest.gyro) / (t - self.latest.t) if len(self.steps) > 1 else np.zeros(3)
        accel = accel - np.cross(gyro, np.cross(gyro, self.arm)) - np.cross(faster, self.arm)
        if t - self.latest.t > 1.0:                                            # too long a gap to bridge
            x = self.latest.x
            self.start(t, x.pose, float((x.R.T @ x.v)[0]), (5.0, 20.0), x.bg)
            return
        x, cov = self._predict(self.latest, t, gyro, accel)
        self.steps.append(Step(t, gyro, accel, x, cov))
        while self.steps[-1].t - self.steps[0].t > self.cfg['history']:
            self.steps.pop(0)

    def _predict(self, last, t, gyro, accel):
        dt, x, c = t - last.t, last.x, self.cfg['imu']
        w, a = (last.gyro + gyro) / 2 - x.bg, (last.accel + accel) / 2 - x.ba
        half = x.R @ turn(w * dt / 2)
        acc, D = half @ a + GRAVITY, turn(w * dt)
        new = Nominal(x.p + x.v * dt + acc * dt ** 2 / 2, x.v + acc * dt, x.R @ D, x.bg, x.ba)
        F = np.eye(15)
        F[P, V] = np.eye(3) * dt
        F[V, A], F[V, BA] = -half @ cross(a) * dt, -half * dt
        F[A, A], F[A, BG] = D.T, -np.eye(3) * dt
        noise = np.r_[np.zeros(3), np.full(3, c['sigma_accel'] ** 2 * dt), np.full(3, c['sigma_gyro'] ** 2 * dt),
                      np.full(3, c['drift_gyro'] ** 2 * dt), np.full(3, c['drift_accel'] ** 2 * dt)]
        return new, F @ last.cov @ F.T + np.diag(noise)

    # Corrections. Each is a function: step -> (residual, Jacobian, covariance, gate or None)

    def add_speed(self, t, speed):
        c = self.cfg['wheels']
        speed = speed * c['scale']

        def measure(s):
            x, H = s.x, np.zeros((3, 15))
            body = x.R.T @ x.v
            H[:, V], H[:, A] = x.R.T, cross(body)
            r, cov = np.array([speed, 0, 0]) - body, np.diag([c['sigma'], c['sigma_side'], c['sigma_side']]) ** 2
            if speed > 0.02:
                return r, H, cov, None
            still = np.zeros((3, 15))                       # a standing car does not turn: this is the offset
            still[:, BG] = np.eye(3)
            return (np.r_[r, s.gyro - x.bg], np.r_[H, still],
                    np.diag(np.r_[np.full(3, 0.02), np.full(3, 0.003)]) ** 2, None)
        return c['use'] and self._add('wheels', t, measure)

    def add_position(self, t, position, sigma=None):
        """Position of the antenna in the map. sigma: standard deviation in m, a number or three."""
        c = self.cfg['gnss']
        arm, sigma = np.array(c['antenna'], float), np.broadcast_to(c['sigma'] if sigma is None else sigma, 3)

        def measure(s):
            H = np.zeros((3, 15))
            H[:, P], H[:, A] = np.eye(3), -s.x.R @ cross(arm)
            # If all are outliers for long, it is the filter that is lost.
            gate = c['gate'] if self.outliers < c['patience'] else None
            return position - s.x.p - s.x.R @ arm, H, np.diag(sigma ** 2), gate
        ok = c['use'] and self._add('gnss', t, measure)
        self.outliers = 0 if ok else self.outliers + 1
        return ok

    def add_pose(self, t, pose, sigma=None, sigma_deg=None):
        c = self.cfg['lidar']
        cov = np.diag(np.r_[np.full(3, sigma or c['sigma']), np.full(3, np.radians(sigma_deg or c['sigma_deg']))] ** 2)

        def measure(s):
            H = np.zeros((6, 15))
            H[:3, P], H[3:, A] = np.eye(3), np.eye(3)
            return np.r_[pose[:3, 3] - s.x.p, Rotation.from_matrix(s.x.R.T @ pose[:3, :3]).as_rotvec()], H, cov, \
                c['gate']
        return self._add('lidar', t, measure)

    def _add(self, name, t, measure):
        """Correct the step nearest to t and compute the later ones again. False if it does not fit or is too late."""
        if not self.ready or t < self.steps[0].t - 0.01 or t > self.latest.t + 0.1:
            return False
        k = bisect.bisect_left([s.t for s in self.steps], t)
        k = min(k, len(self.steps) - 1)
        if k and t - self.steps[k - 1].t < self.steps[k].t - t:
            k -= 1
        step = self.steps[k]
        if not self._correct(step, measure):
            self.rejected[name] = self.rejected.get(name, 0) + 1
            return False
        step.updates.append(measure)
        for a, b in zip(self.steps[k:], self.steps[k + 1:]):
            b.x, b.cov = self._predict(a, b.t, b.gyro, b.accel)
            for m in b.updates:
                self._correct(b, m)
        return True

    @staticmethod
    def _correct(s, measure):
        r, H, R, gate = measure(s)
        S = H @ s.cov @ H.T + R
        W = np.linalg.inv(S)
        if gate is not None and r @ W @ r > gate:
            return False
        K = s.cov @ H.T @ W
        d, x = K @ r, s.x
        s.x = Nominal(x.p + d[P], x.v + d[V], x.R @ turn(d[A]), x.bg + d[BG], x.ba + d[BA])
        M = np.eye(15) - K @ H
        s.cov = M @ s.cov @ M.T + K @ R @ K.T
        return True

    def at(self, t):
        """Pose at a time within the history, or shortly after it. None if it is unknown."""
        if not self.ready or t < self.steps[0].t - 0.02 or t > self.latest.t + 0.1:
            return None
        k = bisect.bisect_right([s.t for s in self.steps], t) - 1
        s = self.steps[max(k, 0)]
        dt = t - s.t
        return se3.make(s.x.R @ turn((s.gyro - s.x.bg) * dt), s.x.p + s.x.v * dt)


class LidarMatcher:
    """Finds a sweep in a map: a prior one, or else the map that it builds on the way. Takes its first guess and the
    motion during the sweep from the filter."""

    def __init__(self, cfg=None, prior=None):
        self.cfg = options(cfg)['lidar']
        self.reg, self.prior = build('registration', self.cfg['registration']), prior is not None
        self.map = PointMap(self.cfg['map_resolution'], None if self.prior else self.cfg['max_range'] + 10)
        if self.prior:
            self.map.add(np.asarray(prior, float))
        self.last, self.pending, self.fitness, self.ms = None, None, 0.0, 0.0

    def undistort(self, pts, times, at, middle, bins=21):
        """Points as seen from the car at the middle of the sweep. times: absolute, in s; at: pose at a time."""
        edges = np.linspace(times.min(), times.max() + 1e-9, bins)
        back, T = se3.inv(at(middle)), []
        for a, b in zip(edges, edges[1:]):
            T.append(back @ at((a + b) / 2))
        which, T = np.clip(np.digitize(times, edges) - 1, 0, bins - 2), np.stack(T)
        return np.einsum('nij,nj->ni', T[which, :3, :3], pts) + T[which, :3, 3]

    def match(self, pts, times, at, sigma=0.0):
        """(time, pose) or (time, None) if the sweep does not fit. pts are in the frame of the car; sigma: how
        uncertain the position is, in m."""
        begin, c, self.pending = time.perf_counter(), self.cfg, None
        r2 = (pts ** 2).sum(1)
        ok = (r2 > c['min_range'] ** 2) & (r2 < c['max_range'] ** 2)
        middle = float(times.min() + times.max()) / 2
        if ok.sum() < 100 or at(times.min()) is None or at(times.max()) is None:
            return middle, None
        pts = self.undistort(pts[ok], times[ok], at, middle)
        guess = at(middle)
        dense = downsample(pts, c['map_resolution'])
        if not len(self.map.pts):
            self._extend(dense, guess)
            return middle, None
        pose = self.reg.align(downsample(dense, c['scan_resolution']), self.map, guess,
                              float(np.clip(4 * sigma, c['max_dist'], 5.0)))
        self.fitness = self.reg.fitness
        good = self.fitness > c['min_fitness']
        self.ms = (time.perf_counter() - begin) * 1e3
        self.pending = (dense, middle) if good and not self.prior else None
        return middle, pose if good else None

    def extend(self, at):
        """Without a prior map: add the last sweep where the filter places it after the correction."""
        if self.pending is not None:
            dense, middle = self.pending
            pose = at(middle)
            if pose is not None:
                self._extend(dense, pose)
            self.pending = None

    def _extend(self, dense, pose):
        if self.last is None or np.linalg.norm(pose[:3, 3] - self.last[:3, 3]) > 0.5 or se3.angle(
                se3.inv(self.last) @ pose) > 0.05:
            self.map.add(se3.apply(pose, dense), pose[:3, 3])
            self.last = pose


class Starter:
    """Finds the first pose: attitude from gravity and the acceleration of the wheels, position from GNSS, heading
    from the way that it has driven. A pose given from outside is used at once."""

    def __init__(self, cfg=None, distance=3.0):
        self.cfg, self.distance = options(cfg), distance
        self.mount = se3.from_rpy(0, 0, 0, *self.cfg['imu']['rotation'])[:3, :3]
        self.imu, self.speeds, self.track = [], [], []       # (t, gyro, accel), (t, speed), (t, position)

    @property
    def speed(self):
        return self.speeds[-1][1] if self.speeds else 0.0

    def add_imu(self, t, gyro, accel):
        self.imu = [q for q in self.imu if t - q[0] < 1.0]
        self.imu.append((t, self.mount @ np.asarray(gyro, float), self.mount @ np.asarray(accel, float)))

    def add_speed(self, t, speed):
        self.speeds = [q for q in self.speeds if t - q[0] < 1.0] + [(t, speed)]

    @property
    def calm(self):
        """Enough samples to know where up is."""
        return len(self.imu) >= 20 and self.imu[-1][0] - self.imu[0][0] >= 0.5

    def level(self, yaw):
        """Attitude with this heading, in which gravity points down. A braking car feels like one on a slope: 1 m/s^2
        looks like 6 degrees. So first take away the acceleration that the wheels measure."""
        up = np.mean([q[2] for q in self.imu], 0) if self.imu else -GRAVITY
        if len(self.speeds) > 4 and self.speeds[-1][0] - self.speeds[0][0] > 0.3:
            t, v = np.array(self.speeds).T
            turning = np.mean([q[1][2] for q in self.imu]) if self.imu else 0.0
            up = up - [np.polyfit(t - t[0], v, 1)[0], turning * v.mean(), 0.0]
        return se3.from_rpy(0, 0, 0, np.degrees(np.arctan2(up[1], up[2])),
                            np.degrees(np.arctan2(-up[0], np.hypot(up[1], up[2]))), np.degrees(yaw))[:3, :3]

    def add_position(self, t, position, sigma=0.5):
        """Returns (t, pose, speed, (sigma position, sigma heading in deg)) as soon as it is known, else None."""
        position = np.asarray(position, float)
        self.track = [q for q in self.track if t - q[0] < 10.0] + [(t, position)]
        way = position - self.track[0][1]
        far = np.hypot(way[0], way[1])
        if self.speed < 1.0 or far < max(self.distance, 6 * sigma):
            return None
        recent = next(q for q in self.track if np.hypot(*(position - q[1])[:2]) < max(self.distance, 6 * sigma) * 1.5)
        way = position - recent[1]
        yaw = np.arctan2(way[1], way[0])
        R = self.level(yaw)
        return t, se3.make(R, position - R @ self.cfg['gnss']['antenna']), self.speed, (
            sigma + 0.5, float(np.degrees(np.arctan2(1.5 * sigma, np.hypot(way[0], way[1])))) + 3.0)


class Alignment:
    """How the frame odom lies in the map: x, y, z and heading, from GNSS positions and the way in odom. Older pairs
    count less, because odometry drifts. A position counts only if it is where odometry can have gone since GNSS
    last agreed: this finds jumps, and believes GNSS again when they last too long to be sure."""

    def __init__(self, cfg=None):
        self.cfg = options(cfg)['align']
        self.pairs, self.way, self.T, self.sigma_deg, self.rejected = [], 0.0, None, 180.0, 0
        self.last, self.agreed, self.first = None, 0.0, None     # antenna; way when GNSS last agreed; first heading

    def guess(self, T, sigma_deg=3.0):
        """A first answer from outside. Its heading counts until GNSS knows better."""
        self.T, self.first, self.sigma_deg = T, (np.arctan2(T[1, 0], T[0, 0]), np.radians(sigma_deg)), sigma_deg

    def add(self, here, position, sigma):
        """here: the antenna in odom; position: the same in the map. False if it was left out."""
        sigma, position = float(np.mean(sigma)), np.asarray(position, float)
        if self.last is not None:
            self.way += float(np.linalg.norm(here - self.last))
        self.last = here
        if self.T is not None and len(self.pairs) >= 20:
            off = np.hypot(*(self.T[:3, :3] @ here + self.T[:3, 3] - position)[:2])
            if off > 5 * np.hypot(max(sigma, 0.05), self.cfg['drift'] * (self.way - self.agreed)):
                self.rejected += 1
                return False
        self.agreed = self.way
        self.pairs.append((here, position, sigma, self.way))
        self.pairs = [q for q in self.pairs if self.way - q[3] < self.cfg['reach']][-1000:]
        a, b, s, way = (np.array(v) for v in zip(*self.pairs))
        scale = np.sqrt(s ** 2 + (self.cfg['drift'] * (self.way - way)) ** 2 + 0.02 ** 2)
        spread = np.hypot(*(a - a.mean(0))[:, :2].T).max()
        if self.T is None and spread < max(self.cfg['min_way'], 8 * sigma) / 2:
            return True
        T = None
        for _ in range(6):
            w = 1 / scale ** 2
            if T is not None:                                # Cauchy weights: outliers hardly count
                w = w / (1 + (np.linalg.norm((se3.apply(T, a) - b)[:, :2], axis=1) / scale / 3) ** 2)
            T = self._fit(a, b, w / w.sum(), np.median(scale) / max(spread, 0.01))
        self.T, self.sigma_deg = T, float(np.degrees(np.median(scale) / max(spread, 0.1)))
        return True

    def _fit(self, a, b, w, sigma):
        """sigma: of the heading that the positions give, in rad."""
        ma, mb = w @ a, w @ b
        da, db = a - ma, b - mb
        yaw = np.arctan2(w @ (da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]),
                         w @ (da[:, 0] * db[:, 0] + da[:, 1] * db[:, 1]))
        if self.first is not None:
            first, sigma0 = self.first
            yaw += (first - yaw + np.pi) % (2 * np.pi) - np.pi if sigma > 1.0 else (
                ((first - yaw + np.pi) % (2 * np.pi) - np.pi) * sigma ** 2 / (sigma ** 2 + sigma0 ** 2))
        R = se3.from_rpy(0, 0, 0, 0, 0, np.degrees(yaw))[:3, :3]
        return se3.make(R, mb - R @ ma)


def locked(method):
    @functools.wraps(method)
    def call(self, *args, **kw):
        with self.lock:
            return method(self, *args, **kw)
    return call


class Localizer:
    """All sensors in, pose of the car out. See the top of this file. add_sweep takes long and may run in a thread
    of its own: it holds the lock only while it talks to the filter."""

    def __init__(self, cfg=None, prior=None):
        self.cfg, self.lock = options(cfg), threading.RLock()
        self.filter, self.starter = Filter(self.cfg), Starter(self.cfg)
        self.lidar = LidarMatcher(self.cfg, prior) if self.cfg['lidar']['use'] else None
        self.local = self.lidar is not None and not self.lidar.prior
        self.alignment = Alignment(self.cfg) if self.local else None
        self.given = None                                    # a first pose from outside

    @locked
    def start(self, t, pose, sigma=(0.5, 3.0)):
        """A first pose in the map, from a person for example."""
        if self.local:
            self.given, self.alignment = (t, pose, sigma[1]), Alignment(self.cfg)
            self._place()
        else:
            self.filter.start(t, pose, self.starter.speed, sigma)

    @locked
    def add_imu(self, t, gyro, accel):
        if not self.filter.ready:
            self.starter.add_imu(t, gyro, accel)
        if not self.filter.ready and self.local and self.starter.calm:
            R = self.starter.level(0.0)
            self.filter.start(t, se3.make(R, np.zeros(3)), self.starter.speed, (0.01, 0.01))
            self._place()
        self.filter.add_imu(t, gyro, accel)

    @locked
    def add_speed(self, t, speed):
        self.starter.add_speed(t, speed)
        self.filter.add_speed(t, speed)

    @locked
    def add_position(self, t, position, sigma=None):
        """GNSS: position of the antenna in the map, in m."""
        c = self.cfg['gnss']
        sigma = c['sigma'] if sigma is None else sigma
        if not c['use']:
            return
        if self.local:
            pose = self.filter.at(t)
            if pose is not None:
                self.alignment.add(se3.apply(pose, np.array([c['antenna']], float))[0], position, sigma)
        elif self.filter.ready:
            self.filter.add_position(t, position, sigma)
        else:
            found = self.starter.add_position(t, position, float(np.mean(sigma)))
            if found:
                self.filter.start(*found)

    def add_sweep(self, pts, times):
        """LiDAR points in the frame of the car, and their absolute times in s. True if the sweep was found."""
        if self.lidar is None or not self.filter.ready:
            return False
        with self.lock:
            cov = self.filter.latest.cov
        sigma = 0.0 if self.local else float(np.sqrt(cov[0, 0] + cov[1, 1]))
        t, pose = self.lidar.match(pts, times, self._at, sigma)
        with self.lock:
            ok = pose is not None and self.filter.add_pose(t, pose)
        if ok:
            self.lidar.extend(self._at)
        return ok

    @locked
    def _at(self, t):
        return self.filter.at(t)

    @property
    def rejected(self):
        return sum(self.filter.rejected.values()) + (self.alignment.rejected if self.local else 0)

    @property
    def correction(self):
        """odom -> map: pose [4, 4], or None while it is unknown."""
        if not self.local:
            return np.eye(4)
        return self.alignment.T

    def _place(self):
        """Use a first pose from outside as soon as odom exists."""
        if self.given is None or not self.filter.ready:
            return
        (t, pose, sigma_deg), self.given = self.given, None
        here = self.filter.at(t)
        here = self.filter.latest.x.pose if here is None else here
        yaw = [np.degrees(np.arctan2(T[1, 0], T[0, 0])) for T in (pose, here)]
        R = se3.from_rpy(0, 0, 0, 0, 0, yaw[0] - yaw[1])[:3, :3]
        self.alignment.guess(se3.make(R, pose[:3, 3] - R @ here[:3, 3]), sigma_deg)

    @locked
    def at(self, t=None):
        """Pose of the car in the map, now or at a time. None if it is unknown."""
        if not self.filter.ready or self.correction is None:
            return None
        pose = self.filter.latest.x.pose if t is None else self.filter.at(t)
        return None if pose is None else self.correction @ pose
