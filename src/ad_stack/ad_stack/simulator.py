"""Small closed-loop simulator: kinematic bicycle, scripted agents and a ray-cast LiDAR."""
import numpy as np

from .geometry import (Box, LIDAR_HEIGHT, MAX_STEER, Path, State, WHEELBASE, box_distance,
                       ego_box, rot, wrap)

GNSS_PERIOD = 0.2


class Agent:
    """Scripted object moving in the road's Frenet frame."""

    def __init__(self, ref, s, d=0.0, speed=0.0, lateral_speed=0.0, start=0.0, brake_at=None,
                 decel=3.0, length=4.6, width=1.9, height=1.6):
        self.ref, self.s, self.d, self.v, self.vd = ref, s, d, speed, lateral_speed
        self.start, self.brake_at, self.decel = start, brake_at, decel
        self.size = (length, width, height)

    def step(self, t, dt):
        if self.brake_at is not None and t >= self.brake_at:
            self.v = max(0.0, self.v - self.decel * dt)
        if t >= self.start:
            self.s += self.v * dt
            self.d += self.vd * dt

    def box(self, t):
        x, y = self.ref.to_xy(self.s, self.d)
        yaw = float(self.ref.at(self.s)[2])
        v, vd = (self.v, self.vd) if t >= self.start else (0.0, 0.0)
        vx, vy = rot(yaw) @ [v, vd]
        return Box(float(x), float(y), yaw, *self.size, vx, vy)


class Simulator:
    def __init__(self, scenario, seed=0):
        self.rng = np.random.default_rng(seed)
        self.ref = Path.from_segments(scenario['road'])
        self.target_speed = scenario.get('target_speed', 10.0)
        self.duration = scenario.get('duration', 40.0)
        self.slope = scenario.get('ground_slope', 0.0)
        self.agents = [Agent(self.ref, **a) for a in scenario.get('agents', [])]
        x, y, yaw, _ = self.ref.at(5.0)
        self.ego = State(x, y, yaw, scenario.get('initial_speed', self.target_speed))
        self.t = self.accel = self.steer = self.yaw_rate = 0.0
        self.gyro_bias = self.rng.normal(0, 0.005)
        self.next_gnss = 0.0

    def step(self, accel_cmd, steer_cmd, dt):
        """Advance the world. Actuators have a first-order lag and a steering rate limit."""
        n = 5
        h = dt / n
        for _ in range(n):
            self.accel += (np.clip(accel_cmd, -8, 3) - self.accel) * h / 0.15
            delta = (np.clip(steer_cmd, -MAX_STEER, MAX_STEER) - self.steer) * h / 0.1
            self.steer += np.clip(delta, -0.7 * h, 0.7 * h)
            e = self.ego
            self.yaw_rate = e.v * np.tan(self.steer) / WHEELBASE
            e.x += e.v * np.cos(e.yaw) * h
            e.y += e.v * np.sin(e.yaw) * h
            e.yaw = wrap(e.yaw + self.yaw_rate * h)
            e.v = max(0.0, e.v + self.accel * h)
        self.t += dt
        for a in self.agents:
            a.step(self.t, dt)

    def measurements(self):
        gnss = None
        if self.t >= self.next_gnss - 1e-6:
            self.next_gnss += GNSS_PERIOD
            gnss = np.array([self.ego.x, self.ego.y]) + self.rng.normal(0, 0.4, 2)
        return {'v': max(0.0, self.ego.v + self.rng.normal(0, 0.05)),
                'yaw_rate': self.yaw_rate + self.gyro_bias + self.rng.normal(0, 0.005),
                'gnss': gnss, 'truth': self.ego}

    def boxes(self):
        return [a.box(self.t) for a in self.agents]

    def min_gap(self):
        return min((box_distance(ego_box(self.ego), b) for b in self.boxes()), default=np.inf)

    def lidar(self, rings=32, azimuths=1800, max_range=60.0, noise=0.02):
        """Point cloud in the sensor frame (above the rear axle; x forward, z up)."""
        az = np.linspace(-np.pi, np.pi, azimuths, endpoint=False)
        tan_el = np.tan(np.radians(np.linspace(-22, 4, rings)))[:, None]
        # Ground plane z = slope * x - LIDAR_HEIGHT, ray z = r * tan_el.
        drop = self.slope * np.cos(az)[None] - tan_el
        r = np.where(drop > 1e-3, LIDAR_HEIGHT / np.maximum(drop, 1e-3), np.inf)
        dirs = np.c_[np.cos(az), np.sin(az)]
        for b in self.boxes():
            centre = rot(self.ego.yaw).T @ [b.x - self.ego.x, b.y - self.ego.y]
            R = rot(b.yaw - self.ego.yaw)
            o, u = -centre @ R, dirs @ R                  # rays in the box frame
            half = np.array([b.length, b.width]) / 2
            with np.errstate(divide='ignore', invalid='ignore'):
                t1, t2 = (-half - o) / u, (half - o) / u
            near, far = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            hit = (near < far) & (near > 0)
            near = np.where(hit, near, 0.0)
            above = near * tan_el - (self.slope * near * np.cos(az) - LIDAR_HEIGHT)
            hit = hit & (above > 0) & (above < b.height) & (near < r)
            r = np.where(hit, near, r)
        ok = r < max_range
        ring, col = np.nonzero(ok)
        r = r[ok] + self.rng.normal(0, noise, len(ring))
        return np.c_[r * np.cos(az[col]), r * np.sin(az[col]), r * tan_el[ring, 0]]
