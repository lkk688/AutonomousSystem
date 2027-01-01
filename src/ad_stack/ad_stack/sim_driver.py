"""Our models and our stack as the driver in a closed loop with camera images.

For simulators that ask a policy for a plan: `act(observation) -> plan`. Written for closedloop-drive, which
runs NuRec scenes in AlpaSim and CARLA; start it there with

  python -m cldrive.drivers.server ad_stack.sim_driver:Driver --port 6800 --kwargs '{"config": "sim_driver.yaml"}'

plan_with: stack   the model only detects; tracking, prediction, decision and planning are those of `stack`
           model   an end-to-end model plans by itself
"""
import glob
import json
import os
import zipfile

import numpy as np

from . import se3
from .evaluate import load_config_file
from .external import build_model
from .fisheye import FTheta, VirtualRig
from .geometry import Box, Path, State
from .modules.surround import CLASSES
from .pipeline import DEFAULT_STACK, Planner
from .registry import build

LIDAR_TO_EGO = se3.from_rpy(0.94, 0.0, 1.84, 0, 0, -90)       # the models think in the axes of this sensor
STEP = 0.5


def smooth(points, step=STEP):
    """A curve through points [N, 2], sampled every `step` metres."""
    from scipy.interpolate import CubicSpline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return CubicSpline(s, points)(np.arange(0, s[-1], step))


class RouteMemory:
    """The simulator shows the next 80 m of the route, anew in each step. The planners need a path whose
    beginning stays the same, so only what is new is added at the end."""

    def __init__(self):
        self.points, self.path = None, None

    def add(self, route, pose):
        """route [M, 2] in the frame of the vehicle, pose: vehicle in the world. True if the path changed."""
        ahead = np.zeros((0, 2)) if route is None else np.asarray(route, float)
        ahead = ahead[np.isfinite(ahead).all(1)]
        ahead = ahead[ahead[:, 0] > 0.5] if self.points is None else ahead
        if self.points is None:
            if len(ahead) < 2:
                ahead = np.c_[np.arange(4.0, 84.0, 4.0), np.zeros(20)]      # no route: straight on
            way = ahead[1] - ahead[0]
            first = ahead[0] - way / np.linalg.norm(way) * (ahead[0, 0] + np.array([[12.0], [6.0], [0.0]]))
            ahead = np.concatenate([first, ahead])
        world = ahead @ pose[:2, :2].T + pose[:2, 3]
        if self.points is None:
            self.points = world
        else:
            last, way = self.points[-1], self.points[-1] - self.points[-2]
            new = [p for p in world if (p - last) @ way > 0 and np.linalg.norm(p - last) > 3.0]
            if not new:
                return False
            self.points = np.concatenate([self.points, new])
        self.path = Path(smooth(self.points))
        return True


def distances(acc, speed, graph, v, t):
    """How far the car gets along its path by the times t, from what a speed planner returns."""
    if graph is not None and len(graph['plan']) > 2:
        plan = graph['plan']
        rate = (plan[-1, 1] - plan[-2, 1]) / (plan[-1, 0] - plan[-2, 0])
        return np.where(t <= plan[-1, 0], np.interp(t, *plan.T), plan[-1, 1] + rate * (t - plan[-1, 0]))
    fine = np.arange(0, t[-1] + 0.05, 0.05)
    speeds = np.maximum(0.0, v + acc * np.minimum(fine, 1.0 if acc > 0 else np.inf))
    return np.interp(t, fine, np.r_[0, np.cumsum(speeds[:-1] * 0.05)])


class Driver:
    name = 'ad_stack'

    def __init__(self, config='sim_driver.yaml', variant=None, scenes=None):
        cfg = load_config_file(config)
        self.cfg = {**cfg, **(cfg['variants'][variant] if variant else {})}
        self.name = variant or self.name
        self.model = build_model(self.cfg['model'])
        self.stack = {**DEFAULT_STACK, **(self.cfg.get('stack') or {})}
        self.scenes = {}
        for f in glob.glob(os.path.expandvars(scenes or self.cfg['scenes']), recursive=True):
            with zipfile.ZipFile(f) as z:
                self.scenes[json.loads(z.read('data_info.json'))['sequence_id'].split('clipgt-')[-1]] = f
        self.rigs, self.runs, self.out = {}, 0, os.environ.get('CLDRIVE_RUN_OUT')
        self.reset({})

    def reset(self, meta):
        self.runs += 1
        self.time, self.pose, self.seen = None, np.eye(4), -np.inf
        self.route, self.planner = RouteMemory(), None
        self.tracker = build('tracker', self.stack['tracker'])
        self.result = None

    def rig(self, scene, names):
        if scene not in self.rigs:
            with zipfile.ZipFile(self.scenes[scene.split('clipgt-')[-1]]) as z:
                calib = json.loads(z.read('rig_trajectories.json'))['camera_calibrations']
            by_name = {c['logical_sensor_name']: c for c in calib.values()}
            self.rigs = {scene: VirtualRig({n: FTheta.from_nurec(by_name[n]) for n in names})}
        return self.rigs[scene]

    def locate(self, obs):
        """Keeps the vehicle in a fixed frame, from the history that comes with each observation."""
        h = np.asarray(obs.ego_history, float)
        now = obs.t_us * 1e-6

        def relative(time):
            x, y, yaw = (np.interp(time * 1e6, h[:, 0], a) for a in (h[:, 1], h[:, 2], np.unwrap(h[:, 3])))
            return se3.from_rpy(x, y, 0, 0, 0, np.degrees(yaw))
        if self.time is not None:
            self.pose = self.pose @ se3.inv(relative(self.time))
        self.time = now
        return now, lambda time: self.pose @ relative(time)

    def act(self, obs):
        from cldrive.core.interfaces import Plan
        dt = None if self.time is None else obs.t_us * 1e-6 - self.time
        now, pose_at = self.locate(obs)
        rig = self.rig(obs.extra['scene_id'], list(obs.cameras))
        stamps = [f.t_us * 1e-6 for f in next(iter(obs.cameras.values()))]
        for k, stamp in enumerate(stamps):                   # the first call brings some older images, too
            if stamp > self.seen + 1e-3:
                self.look(obs, rig, k, stamp, pose_at(stamp))
                self.seen = stamp
        self.route.add(obs.route, self.pose)
        t = np.arange(1, 65) * 0.1
        if self.cfg['plan_with'] == 'model':
            xy, yaw, note = self.model_plan(obs, t)
        else:
            xy, yaw, note = self.stack_plan(obs, now, dt or 0.1, t)
        if self.out:
            self.record(obs, rig, xy, note)
        return Plan(t_offset_us=(t * 1e6).astype(np.int64), xy=xy, yaw=yaw, text=note)

    def look(self, obs, rig, k, stamp, pose):
        images = rig.render({n: f[k].image for n, f in obs.cameras.items()})
        self.images = images
        cam_to_lidar = se3.inv(LIDAR_TO_EGO) @ rig.cam_to_ego
        self.result = self.model.run({
            'images': images, 'intrinsics': rig.intrinsics, 'cam_to_lidar': cam_to_lidar,
            'cam_to_ego': rig.cam_to_ego, 'lidar_to_ego': LIDAR_TO_EGO, 'ego_to_global': pose,
            'time': stamp, 'cam_time': np.full(len(images), stamp), 'scene': f'run{self.runs}',
            'command': self.command(obs)})

    def command(self, obs):
        """What nuScenes planners are told: where the route leads within about 3 s."""
        r = np.zeros((0, 2)) if obs.route is None else np.asarray(obs.route, float)
        r = r[np.isfinite(r).all(1)]
        reach = max(3 * obs.speed_mps, 10.0)
        r = r[(np.linalg.norm(r, axis=1) < reach + 4) & (r[:, 0] > 0)]
        side = r[-1, 1] if len(r) else 0.0
        return 'left' if side > 2 else 'right' if side < -2 else 'straight'

    def model_plan(self, obs, t):
        way = np.r_[[[0.0, 0.0]], self.result['trajectory']]
        times = np.arange(len(way)) * 0.5
        speed = (way[-1] - way[-2]) / 0.5
        xy = np.stack([np.interp(t, times, a) for a in way.T], 1) + np.maximum(t - times[-1], 0)[:, None] * speed
        step = np.diff(np.r_[[[0.0, 0.0]], xy], axis=0)
        yaw = np.where(np.linalg.norm(step, axis=1) > 0.05, np.arctan2(step[:, 1], step[:, 0]), np.nan)
        known = np.isfinite(yaw)
        yaw = np.interp(t, t[known], np.unwrap(yaw[known])) if known.any() else np.zeros(len(t))
        return xy, yaw, 'model'

    def objects(self, dt):
        """Detections in the world, tracked."""
        T, out, ways = self.pose @ LIDAR_TO_EGO, [], []
        r = self.result
        futures = r.get('futures', [None] * len(r['scores']))
        for b, score, label, way in zip(r['boxes'], r['scores'], r['labels'], futures):
            if score < self.cfg.get('min_score', 0.3):
                continue
            x, y, z = T[:3, :3] @ b[:3] + T[:3, 3]
            turn = np.arctan2(T[1, 0], T[0, 0])
            out.append(Box(x, y, b[6] + turn, *b[3:6], z=z, label=CLASSES[label], score=float(score)))
            ways.append(None if way is None else np.r_[[[x, y]], way @ T[:2, :2].T + T[:2, 3]])
        tracks = self.tracker.update(out, dt)
        for o in tracks:                                     # the tracker does not know about them
            k = min(range(len(out)), key=lambda i: np.hypot(out[i].x - o.x, out[i].y - o.y), default=None)
            if k is not None and ways[k] is not None and np.hypot(out[k].x - o.x, out[k].y - o.y) < 1.5:
                o.future = ways[k]
        return tracks

    def stack_plan(self, obs, now, dt, t):
        x, y, yaw = self.pose[0, 3], self.pose[1, 3], np.arctan2(self.pose[1, 0], self.pose[0, 0])
        ego = State(x, y, yaw, max(0.0, obs.speed_mps))
        if self.planner is None:
            target = np.clip(ego.v, *self.cfg.get('target_speed', (8.0, 15.0)))
            self.planner = Planner(self.stack, self.route.path, float(target))
            if hasattr(self.planner.speed_planner, 'keep_graph'):
                self.planner.speed_planner.keep_graph = True
        self.planner.follow(self.route.path)
        self.tracks, path, acc, speed = self.planner.step(now, ego, self.objects(dt))
        graph = getattr(self.planner.speed_planner, 'graph', None)
        s = path.project(x, y)[0] + distances(acc, speed, graph, ego.v, t)
        px, py, heading, _ = path.at(s)
        R = self.pose[:2, :2]
        xy = (np.c_[px, py] - [x, y]) @ R
        return xy, (heading - yaw + np.pi) % (2 * np.pi) - np.pi, (
            f'{len(self.tracks)} objects, {acc:+.1f} m/s2 {self.planner.decided.reason}')

    def record(self, obs, rig, xy, note):
        """Everything needed to draw the drive afterwards; see draw_sim."""
        folder = os.path.join(self.out, 'ad_stack', obs.extra['scene_id'].split('clipgt-')[-1])
        os.makedirs(folder, exist_ok=True)
        keep = {k: np.asarray(self.result[k], np.float32) for k in ('boxes', 'scores', 'labels', 'map_lines',
                                                                    'map_scores', 'map_labels') if k in self.result}
        import cv2
        ok, jpeg = cv2.imencode('.jpg', np.concatenate([np.concatenate(self.images[[2, 0, 1]], 1),
                                                        np.concatenate(self.images[[4, 3, 5]], 1)])[..., ::-1],
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
        np.savez(os.path.join(folder, f'{obs.t_us}.npz'), jpeg=jpeg, plan=xy, speed=obs.speed_mps, note=note,
                 route=np.zeros((0, 2)) if obs.route is None else obs.route, pose=self.pose,
                 intrinsics=rig.intrinsics, cam_to_ego=rig.cam_to_ego, **keep)
