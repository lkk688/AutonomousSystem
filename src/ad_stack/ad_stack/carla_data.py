"""Drives recorded by carla_record.py, as input for our models."""
import glob
import json
import os

import numpy as np

from . import se3
from .geometry import Box
from .modules.surround import CAMERAS
from .reflectivity import reflect

LIDAR_TO_EGO = se3.from_rpy(0.94, 0.0, 1.84, 0, 0, -90)       # models trained on nuScenes think in these axes
PINHOLE = np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]])
GROUPS = {'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'trailer': 'vehicle',
          'construction_vehicle': 'vehicle', 'pedestrian': 'pedestrian', 'bicycle': 'cyclist', 'motorcycle': 'cyclist',
          'Car': 'vehicle', 'Pedestrian': 'pedestrian', 'Cyclist': 'cyclist'}       # nuScenes and KITTI


class CarlaDrive:
    """rig: whose sensors to use. lidars: names, or None for all of the rig."""

    def __init__(self, folder, rig=None, lidars=None):
        self.folder, self._bright = folder, {}
        with open(f'{folder}/meta.json') as f:
            self.meta = json.load(f)
        m = np.load(f'{folder}/motion.npz')
        self.motion = {k: m[k] for k in m.files}
        several = '+' in self.meta['rig']
        rig = rig or self.meta['rig'].split('+')[0]
        if rig not in self.meta['rig'].split('+'):
            raise ValueError(f'{folder} was recorded with {self.meta["rig"]}, not with {rig}')
        self.prefix = f'{rig}/' if several else ''
        names = [x['name'] for x in self.meta['lidars']]
        mine = [n for n in names if n.startswith(self.prefix)]
        wanted = mine if lidars is None else [self.prefix + n for n in lidars]
        unknown = set(wanted) - set(names)
        if unknown:
            raise ValueError(f'No LiDAR {sorted(unknown)} in {folder}; expected {names}')
        self.numbers = [names.index(n) for n in wanted]
        self.cameras = {k[len(self.prefix):]: v for k, v in self.meta['cameras'].items() if k.startswith(self.prefix)}
        self.name = os.path.basename(folder.rstrip('/'))
        self.steps = len(self.motion['steps']) // len(self)
        self._last = (None, None)

    def __len__(self):
        return len(self.motion['time'])

    def pictures(self):
        """Frames with images."""
        return list(range(self.meta['every'] - 1, len(self), self.meta['every']))

    def frame(self, k):
        if self._last[0] != k:
            self._last = k, dict(np.load(f'{self.folder}/frames/{k:05d}.npz'))
        return self._last[1]

    def points(self, k, pose=None, like='kitti'):
        """[N, 4] x, y, z, intensity without motion distortion, in the axes of the car at frame k, or at `pose`. like:
        whose intensities, see reflectivity.py."""
        f = self.frame(k)
        p = f['points']
        ok = np.isin(p[:, 4], self.numbers)
        ok &= ~((p[:, 0] > -1.3) & (p[:, 0] < 4.0) & (np.abs(p[:, 1]) < 1.1))                  # our own car
        p, step = p[ok], f['step'][ok]
        here = self.motion['pose'][k]
        T = se3.inv(here) @ self.motion['steps'][k * self.steps:(k + 1) * self.steps]
        xyz = np.einsum('nij,nj->ni', T[step, :3, :3], p[:, :3].astype(float)) + T[step, :3, 3]
        if (k, like) not in self._bright:
            things = [(b.x, b.y, b.z, b.length, b.width, b.height, b.yaw, b.label, b.id) for b in self.objects(k)]
            self._bright = {n: v for n, v in self._bright.items() if abs(n[0] - k) < 12}
            self._bright[k, like] = reflect(xyz, things, like, k)
        return np.c_[xyz if pose is None else se3.apply(se3.inv(pose) @ here, xyz), self._bright[k, like]]

    def raw(self, k):
        """(points as measured, in the axes of the car; time of each)."""
        f = self.frame(k)
        ok = np.isin(f['points'][:, 4], self.numbers)
        return f['points'][ok], self.motion['step_time'][k * self.steps + f['step'][ok].astype(int)]

    def objects(self, k, min_hits=10, reach=50.0):
        """True boxes in the axes of the car. score is 1 if they count: near enough, and hit by the LiDARs of the car.
        Parked vehicles that belong to the map do not count."""
        f, pose, out = self.frame(k), self.motion['pose'][k], []
        back, turn = se3.inv(pose), np.arctan2(pose[1, 0], pose[0, 0])
        for b, label, hits in zip(f['boxes'], f['labels'], f['hits']):
            x, y, z = back[:3, :3] @ b[:3] + back[:3, 3]
            v = back[:2, :2] @ b[7:9]
            out.append(Box(x, y, b[6] - turn, *b[3:6], vx=v[0], vy=v[1], id=int(b[9]), z=z, label=GROUPS[str(label)],
                           score=float(hits >= min_hits and np.hypot(x, y) < reach)))
        for number, (*b, label) in enumerate(self.meta.get('parked', [])):
            x, y, z = back[:3, :3] @ b[:3] + back[:3, 3]
            if np.hypot(x, y) < reach + 10:
                out.append(Box(x, y, b[6] - turn, *b[3:6], z=z, label=GROUPS[label], score=0.0, id=-1000 - number))
        return out

    def image(self, name, k, size=None):
        from PIL import Image
        return np.asarray(Image.open(f'{self.folder}/images/{self.prefix}{name}/{k:05d}.jpg'))

    def surround(self, k, sweeps=5, images=True):
        """Input of a surround_model (modules/surround.py)."""
        pose = self.motion['pose'][k]
        to_lidar, now = se3.inv(LIDAR_TO_EGO), self.motion['time'][k]
        parts = []
        for j in range(k, max(-1, k - sweeps - 1), -1):
            p = self.points(j, pose, 'nuscenes')
            age = np.full(len(p), now - self.motion['time'][j])
            parts.append(np.c_[se3.apply(to_lidar, p[:, :3]), p[:, 3], age])
        out = {'points': np.concatenate(parts).astype(np.float32), 'sweep_sizes': np.array([len(p) for p in parts]),
               'time': now, 'scene': self.name + self.prefix, 'lidar_to_ego': LIDAR_TO_EGO, 'ego_to_global': pose,
               'token': f'{self.name}/{k}'}
        if images:
            import cv2
            pictures, matrices, mounts = [], [], []
            for c in CAMERAS:
                cam, im = self.cameras[c], self.image(c, k)
                K = np.array(cam['K'])
                if tuple(cam['size']) != (1600, 900) or abs(K[1, 2] - 450) > 1:
                    im = cv2.warpPerspective(im, PINHOLE @ np.linalg.inv(K), (1600, 900))     # as the models know it
                    K = PINHOLE
                pictures.append(im)
                matrices.append(K)
                mounts.append(np.array(cam['pose']))
            mounts = np.stack(mounts)
            out.update(images=np.stack(pictures), intrinsics=np.stack(matrices), cam_to_ego=mounts,
                       cam_to_lidar=to_lidar @ mounts, cam_time=np.full(6, now))
        return out


def drives(pattern):
    found = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(os.path.expandvars(pattern), 'meta.json')))
    if not found:
        raise FileNotFoundError(f'No recorded drives in {os.path.expandvars(pattern)}')
    return found
