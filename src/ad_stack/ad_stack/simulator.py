"""Small closed-loop simulator: kinematic bicycle, scripted agents and a ray-cast LiDAR."""
import numpy as np

from .geometry import (Box, FRONT, LIDAR_HEIGHT, MAX_STEER, Path, State, WHEELBASE, box_distance,
                       ego_box, rot, wrap)
from .road_map import Route

GNSS_PERIOD = 0.2


class Agent:
    """Scripted object moving in the road's Frenet frame."""

    def __init__(self, ref, s, d=0.0, speed=0.0, lateral_speed=0.0, start=0.0, brake_at=None,
                 decel=3.0, length=4.6, width=1.9, height=1.6):
        self.ref, self.s, self.d, self.v, self.vd = ref, s, d, speed, lateral_speed
        self.start, self.brake_at, self.decel = start, brake_at, decel
        self.size = (length, width, height)

    def step(self, t, dt, world=None):
        if self.brake_at is not None and t >= self.brake_at:
            self.v = max(0.0, self.v - self.decel * dt)
        if t >= self.start:
            self.s += self.v * dt
            self.d += self.vd * dt

    @property
    def gone(self):
        """Has left the end of its path."""
        return self.s > self.ref.length + 1

    def box(self, t):
        x, y = self.ref.to_xy(self.s, self.d)
        yaw = float(self.ref.at(self.s)[2])
        v, vd = (self.v, self.vd) if t >= self.start else (0.0, 0.0)
        vx, vy = rot(yaw) @ [v, vd]
        return Box(float(x), float(y), yaw, *self.size, vx, vy)


class Driver(Agent):
    """A car that follows lanes of the map, keeps its distance and obeys lights and stop signs."""

    def __init__(self, road_map, lanes, s=0.0, speed=None, cruise=8.0, goes=0.0, **kw):
        self.route = Route(road_map, lanes).planned()
        super().__init__(self.route.path, s, speed=cruise if speed is None else speed, **kw)
        self.cruise, self.goes, self.stopped, self.hindered = cruise, goes, {}, False

    def step(self, t, dt, world=None):
        if t < self.start:
            return
        limit = min(self.cruise, np.sqrt(2.0 / max(1e-3, np.abs(
            self.ref.kappa[(self.ref.s >= self.s) & (self.ref.s < self.s + 10)]).max(initial=0))))
        front, accel = self.s + self.size[0] / 2, 1.5 * (1 - (self.v / max(limit, 0.1)) ** 4)
        for name, _, end in self.route.spans:
            if -0.5 < end - front < 60 and self._must_stop(world, name, end - front, t):
                accel = min(accel, self._follow(end - front, 0.0, 1.0))
        for box, ego in [(a.box(t), False) for a in world.agents if a is not self] + [
                (ego_box(world.ego), True)]:
            s, d = self.ref.project(box.x, box.y)
            angle = wrap(box.yaw - self.ref.at(s)[2])
            half = abs(np.cos(angle)) * box.length / 2 + abs(np.sin(angle)) * box.width / 2
            side = abs(np.sin(angle)) * box.length / 2 + abs(np.cos(angle)) * box.width / 2
            if s > self.s and s - half - front < 50 and abs(d) < side + self.size[1] / 2 + 0.3:
                along = max(0.0, box.vx * np.cos(box.yaw - angle) + box.vy * np.sin(box.yaw - angle))
                if ego:
                    along = max(0.0, world.ego.v * np.cos(angle))
                a = self._follow(s - half - front, along, 2.0)
                accel = min(accel, a)
                self.hindered |= ego and a < -4.0
        self.v = max(0.0, self.v + float(np.clip(accel, -7, 1.5)) * dt)
        self.s += self.v * dt

    def _follow(self, gap, speed, keep):
        """Intelligent Driver Model."""
        want = keep + max(0, self.v * 1.2 + self.v * (self.v - speed) / (2 * np.sqrt(1.5 * 2.5)))
        return 1.5 * (1 - (self.v / self.cruise) ** 4 - (want / max(gap, 0.1)) ** 2)

    def _must_stop(self, world, name, gap, t):
        lane = world.map.lanes[name]
        if lane.light:
            colour = world.map.light_state(lane.light, world.light_time)
            return colour == 'red' or colour == 'yellow' and self.v ** 2 / (2 * max(gap, 0.1)) < 3.0
        if not lane.stop_sign:
            return False
        if name not in self.stopped and self.v < 0.2 and gap < 4:
            self.stopped[name] = t
        if name not in self.stopped or t < self.stopped[name] + 1.5:
            return True
        here = self.ref.to_xy(self.s, 0.0)                    # nobody may be moving in the junction
        return gap > 0 and any(a.v > 0.5 and np.hypot(*(a.ref.to_xy(a.s, a.d) - here)) < 25
                               and world.in_junction(*a.ref.to_xy(a.s, a.d)) for a in world.agents
                               if a is not self) or gap > 0 and world.in_junction(
                                   world.ego.x, world.ego.y)

    @property
    def gone(self):
        return self.s > self.ref.length - 2


class Simulator:
    """scenario['road'] describes a single road. With scenario['map'], a RoadMap, there are junctions,
    lights and other drivers, and broken traffic rules are noted in `violations`.
    """

    def __init__(self, scenario, seed=0):
        self.rng = np.random.default_rng(seed)
        self.rng_image = np.random.default_rng(seed + 1000)  # the other noise stays the same without images
        self.map, self.route, self.violations = scenario.get('map'), None, []
        start = 5.0
        if self.map:
            (lane, start), (goal, goal_s) = scenario['route']['from'], scenario['route']['to']
            self.set_route(Route(self.map, self.map.find_route(lane, goal), goal_s))
        else:
            self.ref = Path.from_segments(scenario['road'])
        self.light_offset = scenario.get('light_offset', 0.0)
        self.target_speed = scenario.get('target_speed', 10.0)
        self.duration = scenario.get('duration', 40.0)
        self.slope = scenario.get('ground_slope', 0.0)
        self.agents = [self._agent(a) for a in scenario.get('agents', [])]
        x, y, yaw, _ = self.ref.at(start)
        self.ego = State(x, y, yaw, scenario.get('initial_speed', self.target_speed))
        self.t = self.accel = self.steer = self.yaw_rate = 0.0
        self.gyro_bias = self.rng.normal(0, 0.005)
        self.next_gnss = 0.0

    def _agent(self, spec):
        """On the road, on a crosswalk, or a driver with lanes."""
        spec = dict(spec)
        if 'crosswalk' in spec:
            name = spec.pop('crosswalk')
            walk = next(c for c in self.map.crosswalks if c.name == name)
            a, b = [walk.start, walk.end][::-1 if spec.pop('back', False) else 1]
            return Agent(Path(np.linspace(a, b + (b - a) / 3, 30)), **{
                's': 0.0, 'speed': 1.4, 'length': 0.6, 'width': 0.6, 'height': 1.7, **spec})
        return Driver(self.map, **spec) if 'lanes' in spec else Agent(self.ref, **spec)

    def set_route(self, route):
        """Where the car is meant to go. The referee and the progress refer to it."""
        self.route = route.planned()
        self.ref, self.front = self.route.path, None
        self.slowest, self.blocking = np.inf, 0              # since the last stop line; steps

    @property
    def light_time(self):
        return self.t + self.light_offset

    def signals(self):
        """{light: colour} as a perfect camera would report it."""
        return {k: self.map.light_state(k, self.light_time) for k in self.map.lights} if self.map else {}

    def in_junction(self, x, y):
        return any(self.map.lanes[n].junction and 1 < s < self.map.lanes[n].path.length - 1
                   for n, s, _ in self.map.lanes_at(x, y, reach=1.5))

    def arrived(self):
        return self.ref.project(self.ego.x, self.ego.y)[0] > self.ref.length - (15 if self.map else 10)

    def referee(self):
        """Notes broken rules. It looks at the true state and shares nothing with the decision module."""
        s, d = self.ref.project(self.ego.x, self.ego.y)
        front, before = s + FRONT, self.front
        self.front = front
        if before is None:
            return
        found = []
        for i, (name, a, end) in enumerate(self.route.spans):
            lane = self.map.lanes[name]
            if end - 7 < front <= end:
                self.slowest = min(self.slowest, self.ego.v)
            if before <= end < front:
                if lane.light and self.signals()[lane.light] == 'red':
                    found.append('red light')
                if lane.stop_sign and self.slowest > 0.3:
                    found.append('stop sign')
                if i + 1 < len(self.route.spans) and abs(d) > 2:
                    found.append('wrong lane')
                self.slowest = np.inf
            if a < s < end and self.ego.v > lane.speed_limit + 1:
                found.append('speeding')
            if a < s < end and lane.junction:
                self.blocking += self.ego.v < 0.3
                if self.blocking > 30:
                    found.append('blocks junction')
        for s_walk, mine, walk in self.route.crosswalks:
            if before < s_walk - walk.width / 2 <= front:
                for b in self.boxes():
                    u, off = walk.locate(b.x, b.y)
                    if b.length < 1.6 and off < walk.width / 2 and abs(u - mine) < 3.5 and (
                            np.hypot(b.vx, b.vy) > 0.3):
                        found.append('crosswalk')
        found += ['cut in'] * any(getattr(a, 'hindered', False) for a in self.agents)
        self.violations += [f for f in dict.fromkeys(found) if f not in self.violations]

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
            a.step(self.t, dt, self)
        if self.map:
            self.agents = [a for a in self.agents if not a.gone]
            self.referee()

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
