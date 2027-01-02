"""Our car in CARLA 1.0: the sensors of a rig from carla_rigs.yaml, in the units and axes of ad_stack.

CARLA counts y to the right and turns clockwise; we count y to the left. The change is made here and nowhere else. Needs
the Python package that comes with CARLA.

The simulation runs in small steps, so that a LiDAR sweep is cast while the car moves, as on the road. Cameras take
their pictures in the last step of a frame. Frame.points are in the axes of the car at the time of their own step.
"""
import os
import queue
import time
from dataclasses import dataclass, field

import numpy as np
import yaml

from . import se3
from .geometry import Box
from .rig import Lidar, config_path, load_rig

FLIP = np.diag([1.0, -1.0, 1.0, 1.0])


def from_carla(matrix):
    return FLIP @ np.array(matrix, float) @ FLIP


def to_rotation(T):
    """Our pose -> (pitch, yaw, roll) of CARLA in degrees."""
    m = FLIP @ T @ FLIP
    return [float(np.degrees(v)) for v in (np.arcsin(np.clip(m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0]),
                                           np.arctan2(-m[2, 1], m[2, 2]))]


@dataclass
class Camera:
    name: str
    pose: np.ndarray          # on the car; looks along x
    size: tuple               # width, height
    K: np.ndarray

    @classmethod
    def read(cls, name, c):
        w, h = c['size']
        f = c['focal'] if 'focal' in c else w / 2 / np.tan(np.radians(c['fov'] / 2))
        cx, cy = c.get('centre', (w / 2, h / 2))
        return cls(name, se3.from_rpy(*c['pose']), (w, h), np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]))

    @property
    def optical(self):
        """Pose of the usual camera axes: x right, y down, z ahead."""
        return self.pose @ se3.make([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.zeros(3))

    @property
    def margins(self):
        """CARLA's lens centre is the middle of the image, so a larger image is cut: (full size, left, top)."""
        (w, h), (cx, cy) = self.size, self.K[:2, 2]
        W, H = 2 * int(np.ceil(max(cx, w - cx))), 2 * int(np.ceil(max(cy, h - cy)))
        return (W, H), int(round(W / 2 - cx)), int(round(H / 2 - cy))


@dataclass
class Rig:
    lidars: list
    cameras: list
    radars: dict
    imu: np.ndarray
    gnss: np.ndarray

    @classmethod
    def load(cls, name, path=None):
        with open(path or os.environ.get('AD_CARLA_RIGS') or config_path('carla_rigs.yaml')) as f:
            rigs = yaml.safe_load(f)
        if '+' in name:                                     # several on one car: 'mkz+nuscenes'
            parts = [(n, cls.load(n, path)) for n in name.split('+')]
            for n, part in parts:
                for x in part.lidars + part.cameras:
                    x.name = f'{n}/{x.name}'
            return cls([x for _, a in parts for x in a.lidars], [x for _, a in parts for x in a.cameras],
                       {f'{n}/{k}': v for n, a in parts for k, v in a.radars.items()},
                       parts[0][1].imu, parts[0][1].gnss)
        if name not in rigs:
            raise ValueError(f'Unknown rig "{name}"; expected one of {sorted(rigs)}')
        r = rigs[name]
        lidars = r.get('lidars') or []
        lidars = load_rig(lidars) if isinstance(lidars, str) else [
            Lidar(x['name'], x['model'], se3.from_rpy(*x['pose']), '') for x in lidars]
        return cls(lidars, [Camera.read(k, c) for k, c in (r.get('cameras') or {}).items()], r.get('radars') or {},
                   np.array(r.get('imu', [0, 0, 1.0]), float), np.array(r.get('gnss', [0, 0, 1.5]), float))


@dataclass
class Frame:
    """What arrived during one frame. Poses are those of the rear axle on the ground."""
    time: float
    pose: np.ndarray
    speed: float
    yaw_rate: float
    points: np.ndarray = None                       # [N, 5]: x, y, z, intensity, which LiDAR
    times: np.ndarray = None
    images: dict = field(default_factory=dict)      # name -> [h, w, 3], RGB
    radars: dict = field(default_factory=dict)      # name -> [N, 4]: x, y, z, radial speed
    imu: list = field(default_factory=list)         # (time, gyro, accel)
    wheels: list = field(default_factory=list)      # (time, speed)
    gnss: tuple = None                              # (time, position of the antenna in the map)
    steps: list = field(default_factory=list)       # (time, pose): where the car was when its points were cast
    objects: list = field(default_factory=list)     # Box in the map, with id, from the simulator
    collisions: list = field(default_factory=list)  # what was hit


class Grid:
    """A LiDAR of CARLA has evenly spaced channels. For one that has not, cast more and keep the nearest."""

    def __init__(self, elevations):
        e = np.sort(np.asarray(elevations, float))
        gaps = np.diff(e)
        step = gaps.min() if np.allclose(gaps, gaps.min(), atol=0.02) else 1 / 3
        self.low, self.high = float(e[0]), float(e[0] + np.ceil((e[-1] - e[0]) / step - 1e-6) * step)
        self.channels = int(round((self.high - self.low) / step)) + 1
        angles = self.high - np.arange(self.channels) * step
        self.keep = np.unique([int(np.abs(angles - x).argmin()) for x in e])


def _cut(per_channel, keep):
    """Mask of the points of these channels; CARLA sends one channel after the other."""
    which = np.repeat(np.arange(len(per_channel)), per_channel)
    return np.isin(which, keep)


class CarlaWorld:
    """with CarlaWorld('mkz') as world: world.start(place); world.control(acc, steer); frame = world.step()

    steps: of the simulation in one frame; every: cameras take a picture in each n-th frame."""

    AZIMUTHS = 1800

    def __init__(self, rig='mkz', town=None, host='localhost', port=None, frame=0.1, steps=5, images=True,
                 every=1, vehicle='vehicle.lincoln.mkz', timeout=120.0, tm_port=8000, weather=None, seed=0):
        import carla
        self.carla, self.rig, self.frame, self.steps = carla, Rig.load(rig), frame, steps
        self.client = carla.Client(host, port or int(os.environ.get('CARLA_PORT', 2000)))
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()
        if town and not self.world.get_map().name.endswith(town):
            self.world = self.client.load_world(town)
        self.map, self.model = self.world.get_map(), vehicle
        self.before = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds, s.substepping = True, frame / steps, True
        s.max_substep_delta_time, s.max_substeps = 0.01, max(1, int(np.ceil(frame / steps / 0.01 - 1e-9)))
        self.world.apply_settings(s)
        self.traffic = self.client.get_trafficmanager(tm_port)
        self.traffic.set_synchronous_mode(True)
        self.traffic.set_random_device_seed(seed)
        if weather:
            self.world.set_weather(getattr(carla.WeatherParameters, weather))
        self.images, self.actors, self.car, self.tick, self.every = images, [], None, 0, every
        self.rng = np.random.default_rng(seed)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.clear()
        self.traffic.set_synchronous_mode(False)
        self.world.apply_settings(self.before)

    def clear(self):
        for a in self.actors[::-1]:
            if hasattr(a, 'stop'):
                a.stop()
        self.client.apply_batch_sync([self.carla.command.DestroyActor(a.id) for a in self.actors[::-1]], True)
        self.actors, self.car = [], None

    # The car and its sensors

    def start(self, place):
        """Puts the car at a carla.Transform and mounts its sensors."""
        bp = self.world.get_blueprint_library().find(self.model)
        bp.set_attribute('role_name', 'hero')
        self.car = self.world.spawn_actor(bp, place)
        self.actors.append(self.car)
        self._land(place.location)
        # From the middle of the car on the ground to the rear axle
        here = from_carla(self.car.get_transform().get_matrix())
        wheels = [w.position if hasattr(w, 'position') else w.location for w in self.car.get_physics_control().wheels]
        w = np.array([[p.x, -p.y, p.z] for p in wheels]) * (0.01 if abs(wheels[0].x) > 50 * max(
            1.0, abs(place.location.x)) else 1.0)
        w = se3.apply(se3.inv(here), w) if np.abs(w).max() > 5 else w
        back = w[np.argsort(w[:, 0])[:2]].mean(0)
        self.axle = se3.make(np.eye(3), [back[0], 0, 0])
        self.wheelbase = float(w[np.argsort(w[:, 0])[2:], 0].mean() - back[0])
        self.inbox, self.hits = queue.Queue(), []
        self.sensors = {}
        for x in self.rig.lidars:
            grid = Grid(x.elevations)
            self._mount(('lidar', x.name), 'sensor.lidar.ray_cast', x.pose, {
                'channels': grid.channels, 'upper_fov': grid.high, 'lower_fov': grid.low, 'range': x.max_range,
                'points_per_second': int(grid.channels * self.AZIMUTHS / self.frame),
                'rotation_frequency': 1 / self.frame, 'noise_stddev': 0.02, 'dropoff_general_rate': 0.0,
                'dropoff_zero_intensity': 0.0}, grid=grid, sensor=x)
        if self.images:
            for c in self.rig.cameras:
                (w, h), _, _ = c.margins
                self._mount(('camera', c.name), 'sensor.camera.rgb', c.pose, {
                    'image_size_x': w, 'image_size_y': h, 'sensor_tick': self.frame * self.every,
                    'fov': np.degrees(2 * np.arctan(w / 2 / c.K[0, 0]))}, sensor=c)
        for name, r in self.rig.radars.items():
            self._mount(('radar', name), 'sensor.other.radar', se3.from_rpy(*r['pose']), {
                'horizontal_fov': r['fov'][0], 'vertical_fov': r['fov'][1], 'range': r['range'],
                'points_per_second': 15000})
        self._mount(('imu', ''), 'sensor.other.imu', se3.make(np.eye(3), self.rig.imu), {})
        self._mount(('collision', ''), 'sensor.other.collision', np.eye(4), {})
        self._settle()
        self.tick, self.aim = 0, 0.0

    def _settle(self):
        """Lets the car come to rest. Cameras take a picture every few steps: stop right after one, so that it will
        be in the last step of each frame."""
        shots, ticks = [], []
        # One half step: the cameras then become due between two steps, where rounding cannot move them.
        s = self.world.get_settings()
        s.fixed_delta_seconds = self.frame / self.steps / 2
        self.world.apply_settings(s)
        self.world.tick()
        s.fixed_delta_seconds = self.frame / self.steps
        self.world.apply_settings(s)
        cameras = any(k[0] == 'camera' for k in self.sensors)
        period = self.steps * self.every
        for _ in range(20 + 4 * period if cameras else 20):
            ticks.append(self.world.tick())
            time.sleep(0.03 if cameras else 0.0)               # pictures arrive late, but know their step
            shots += [data.frame for key, data in self._waiting() if key[0] == 'camera']
        if not cameras:
            return
        time.sleep(0.5)
        shots = np.unique(shots + [data.frame for key, data in self._waiting() if key[0] == 'camera'])
        shots = shots[shots >= ticks[0]][1:]                   # the first one comes as it likes
        if len(shots) < 3 or (np.diff(shots) != period).any():
            raise RuntimeError(f'Pictures in the steps {shots - ticks[0]}, expected one in {period}. '
                               'Was CARLA started with -nullrhi?')
        for _ in range((shots[-1] - ticks[-1]) % period):
            self.world.tick()
        time.sleep(0.3)
        self._waiting()

    def idle(self, frames=1):
        """Whole frames without looking at the sensors, so that the cameras stay in step."""
        for _ in range(frames * self.steps * self.every):
            self.world.tick()
        time.sleep(0.3)
        self._waiting()

    def _waiting(self):
        out = []
        while True:
            try:
                out.append(self.inbox.get_nowait())
            except queue.Empty:
                return out

    def _land(self, location, most=300):
        """Large maps load the roads near our car only after it has appeared. Hold it until there is ground."""
        self.car.set_simulate_physics(False)
        above = self.carla.Location(location.x, location.y, location.z + 1.0)
        for _ in range(most):
            self.world.tick()
            if self.world.ground_projection(above, 10.0):
                break
            time.sleep(0.02)
        else:
            raise RuntimeError('There is no ground under the car')
        self.car.set_simulate_physics(True)
        self.world.tick()

    def _mount(self, key, kind, pose, attributes, **more):
        bp = self.world.get_blueprint_library().find(kind)
        for k, v in attributes.items():
            if bp.has_attribute(k):
                bp.set_attribute(k, str(v))
        T = self.axle @ pose
        pitch, yaw, roll = to_rotation(T)
        place = self.carla.Transform(self.carla.Location(x=float(T[0, 3]), y=-float(T[1, 3]), z=float(T[2, 3])),
                                     self.carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        actor = self.world.spawn_actor(bp, place, attach_to=self.car)
        self.actors.append(actor)
        self.sensors[key] = {'actor': actor, 'pose': pose, **more}
        if key[0] == 'collision':
            actor.listen(lambda e: self.hits.append(e.other_actor.type_id))
        else:
            actor.listen(lambda data, key=key: self.inbox.put((key, data)))

    def pose(self, snapshot=None):
        actor = snapshot.find(self.car.id) if snapshot else self.car
        return from_carla(actor.get_transform().get_matrix()) @ self.axle

    # How the MKZ of CARLA 1.0 answers, measured: acceleration in m/s^2 by throttle, at 0, 4 and 8 m/s, and by brake.
    THROTTLE = (0.0, 0.2, 0.4, 0.7), np.array([[0.0, 0.2, 0.9, 2.6], [-0.3, 0.2, 1.2, 4.3], [-0.6, 0.3, 1.5, 4.9]])
    BRAKE = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8), (0.9, 1.3, 1.9, 3.3, 5.8)

    def control(self, acc, steer):
        """acc in m/s^2, mean steering angle of the front wheels in rad, left is positive. Stands in for the
        drive-by-wire of a car; the controller that comes with CARLA reaches only a part of what is asked."""
        v = self.speed()
        self.aim = float(np.clip(getattr(self, 'aim', v), v - 0.4, v + 0.4))
        wanted = acc + 1.0 * (self.aim - v)
        self.aim = max(0.0, self.aim + acc * self.frame)
        pedal, table = self.THROTTLE
        answers = np.array([np.interp(v, (0, 4, 8), table[:, i]) for i in range(len(pedal))])
        throttle = brake = 0.0
        if v < 0.15 and acc <= 0.05:
            brake = 0.5                                       # stand still
        elif wanted >= answers[0]:
            throttle = float(np.interp(wanted, answers, pedal))
        else:
            brake = float(np.interp(-wanted, (-answers[0], *np.maximum(self.BRAKE[1], 0.01 - answers[0])),
                                    self.BRAKE[0]))
        full = 57.5 - 0.65 * min(v, 20.0)                     # degrees at steer = 1
        self.car.apply_control(self.carla.VehicleControl(
            throttle=throttle, brake=brake, steer=float(np.clip(-np.degrees(steer) / full, -1, 1))))

    def speed(self):
        v, T = self.car.get_velocity(), self.pose()
        return float(np.array([v.x, -v.y, v.z]) @ T[:3, 0])

    def step(self, wait=60.0):
        """Simulates one frame and collects it."""
        frame, clouds, ground, first = None, [], None, None
        for k in range(self.steps):
            number = self.world.tick()
            first = first or number
            self.tick += 1
            snapshot = self.world.get_snapshot()
            t, T = self.tick * self.frame / self.steps, self.pose(snapshot)
            actor = snapshot.find(self.car.id)
            v, w = actor.get_velocity(), actor.get_angular_velocity()
            speed = float(np.array([v.x, -v.y, v.z]) @ T[:3, 0])
            if frame is None:
                frame = Frame(t, T, speed, 0.0)
            frame.time, frame.pose, frame.speed, frame.yaw_rate = t, T, speed, -float(np.radians(w.z))
            frame.wheels.append((t, speed))
            frame.steps.append((t, T))
            due = {key for key in self.sensors if key[0] in ('lidar', 'imu', 'radar')}
            if self.tick % (self.steps * self.every) == 0:
                due |= {key for key in self.sensors if key[0] == 'camera'}
            while due:
                try:
                    key, data = self.inbox.get(timeout=wait)
                except queue.Empty:
                    raise RuntimeError(f'No data from {sorted(due)} in step {k} of a frame') from None
                if data.frame == number:
                    self._take(frame, clouds, key, data, t)
                    due.discard(key)
                elif data.frame >= first:                                       # older ones are only late
                    raise RuntimeError(f'{key} is out of step: {data.frame} instead of {number}')
            ground = snapshot
        if clouds:
            frame.points = np.concatenate([c[0] for c in clouds])
            frame.times = np.concatenate([c[1] for c in clouds])
        frame.gnss = frame.time, se3.apply(frame.pose, self.rig.gnss[None])[0]
        frame.objects = self.objects(ground)
        frame.collisions, self.hits = self.hits, []
        return frame

    def _take(self, frame, clouds, key, data, t):
        s = self.sensors[key]
        if key[0] == 'lidar':
            raw = np.frombuffer(data.raw_data, np.float32).reshape(-1, 4).astype(float)
            counts = [data.get_point_count(i) for i in range(data.channels)]
            raw = raw[_cut(counts, s['grid'].keep)]
            p = se3.apply(s['pose'], raw[:, :3] * [1, -1, 1])
            number = [x.name for x in self.rig.lidars].index(key[1])
            clouds.append((np.c_[p, raw[:, 3], np.full(len(p), number)], np.full(len(p), t)))
        elif key[0] == 'camera':
            c = s['sensor']
            (W, H), left, top = c.margins
            image = np.frombuffer(data.raw_data, np.uint8).reshape(H, W, 4)
            frame.images[c.name] = image[top:top + c.size[1], left:left + c.size[0], 2::-1].copy()
        elif key[0] == 'imu':
            a, w = data.accelerometer, data.gyroscope
            # A turn is a pseudovector: it changes its sign in the other two axes.
            frame.imu.append((t, np.array([-w.x, w.y, -w.z]), np.array([a.x, -a.y, a.z])))
        elif key[0] == 'radar':
            d = np.array([[x.depth, x.azimuth, x.altitude, x.velocity] for x in data]).reshape(-1, 4)
            p = np.c_[d[:, 0] * np.cos(d[:, 2]) * np.cos(d[:, 1]), -d[:, 0] * np.cos(d[:, 2]) * np.sin(d[:, 1]),
                      d[:, 0] * np.sin(d[:, 2])]
            p = np.c_[se3.apply(s['pose'], p), d[:, 3]]
            frame.radars[key[1]] = np.concatenate([frame.radars.get(key[1], p[:0]), p])

    # Others

    KINDS = {'bicycle': 'bicycle', 'motorcycle': 'motorcycle', 'truck': 'truck', 'bus': 'bus'}       # others: cars

    def objects(self, snapshot=None, reach=100.0):
        """Every other road user: Box in the map."""
        out, here = [], self.pose(snapshot)[:3, 3]
        for a in self.world.get_actors():
            walker = a.type_id.startswith('walker.pedestrian')
            if not (walker or a.type_id.startswith('vehicle.')) or a.id == self.car.id:
                continue
            s = snapshot.find(a.id) if snapshot else a
            if s is None:
                continue
            box, v = a.bounding_box, s.get_velocity()
            middle = self.carla.Transform(box.location, box.rotation)
            T = from_carla(s.get_transform().get_matrix()) @ from_carla(middle.get_matrix())
            if np.linalg.norm(T[:2, 3] - here[:2]) > reach:
                continue
            kind = 'pedestrian' if walker else self.KINDS.get(a.attributes.get('base_type', 'car').lower(), 'car')
            out.append(Box(*T[:2, 3], float(np.arctan2(T[1, 0], T[0, 0])), 2 * box.extent.x, 2 * box.extent.y,
                           2 * box.extent.z, z=T[2, 3], vx=v.x, vy=-v.y, id=a.id, label=kind))
        return out

    def parked(self):
        """Vehicles that belong to the map and are no actors: {id: [x, y, z, length, width, height, yaw, kind]}."""
        out, labels = {}, self.carla.CityObjectLabel
        for name, kind in (('Car', 'car'), ('Truck', 'truck'), ('Bus', 'bus'), ('Motorcycle', 'motorcycle'),
                           ('Bicycle', 'bicycle')):
            for o in self.world.get_environment_objects(getattr(labels, name)):
                b = o.bounding_box
                T = from_carla(self.carla.Transform(b.location, b.rotation).get_matrix())
                out[str(o.id)] = [*T[:3, 3].tolist(), 2 * b.extent.x, 2 * b.extent.y, 2 * b.extent.z,
                                  float(np.arctan2(T[1, 0], T[0, 0])), kind]
        return out

    def add_traffic(self, vehicles=30, walkers=20, reach=90.0):
        """Other cars with CARLA's autopilot, and pedestrians on the pavements, all near our car. Returns how many
        cars and how many people there was room for."""
        carla, lib, here = self.carla, self.world.get_blueprint_library(), self.car.get_location()
        kinds = [b for b in lib.filter('vehicle.*') if b.id != self.model and not b.id.startswith('vehicle.mining')]
        people, cars, pairs = list(lib.filter('walker.pedestrian.*')), [], []

        def beside(lane, far):
            """A random place on the nearest lane of a kind, its heading, and how far it is."""
            r, a = far * np.sqrt(self.rng.uniform()), self.rng.uniform(0, 2 * np.pi)
            spot = carla.Location(here.x + r * np.cos(a), here.y + r * np.sin(a), here.z)
            w = self.map.get_waypoint(spot, True, lane)
            return w and (w, w.transform.location.distance(here))

        for _ in range(vehicles * 6):
            found = beside(carla.LaneType.Driving, reach)
            if len(cars) == vehicles or not found:
                break
            w, far = found
            if w.is_junction or not 9 < far < reach:
                continue
            place = carla.Transform(w.transform.location + carla.Location(z=0.5), w.transform.rotation)
            a = self.world.try_spawn_actor(kinds[int(self.rng.integers(len(kinds)))], place)
            if a:
                a.set_autopilot(True, self.traffic.get_port())
                cars.append(a)
        for _ in range(walkers * 6):
            found = beside(carla.LaneType.Sidewalk, 0.7 * reach)
            if len(pairs) == walkers or not found:
                break
            w, far = found
            if not 4 < far < 0.7 * reach:
                continue
            bp = people[int(self.rng.integers(len(people)))]
            a = self.world.try_spawn_actor(bp, carla.Transform(w.transform.location + carla.Location(z=1.0)))
            if a:
                pairs.append((a, w.transform.get_forward_vector() * float(self.rng.choice([-1, 1]))))
        self.actors += cars + [a for a, _ in pairs]
        self.idle()
        for a, way in pairs:                                      # along the pavement, each at a pace of its own
            a.apply_control(carla.WalkerControl(direction=way, speed=float(self.rng.uniform(0.6, 1.8))))
        return len(cars), len(pairs)
