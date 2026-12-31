"""LiDAR sequences for mapping. Each yields (points[N, 3], times[N] in 0..1, true pose)."""
import glob
import os
import re
import zipfile

import numpy as np

from . import se3
from .geometry import Path
from .registry import build, register

# KITTI IMU -> Velodyne, used when the calibration zip is missing.
IMU_TO_VELO = se3.make([[0.9999976, 0.0007553, -0.0020358], [-0.0007854, 0.9998898, -0.0148229],
                        [0.0020244, 0.0148246, 0.9998881]], [-0.8086759, 0.3195559, -0.7997231])


@register('dataset', 'kitti_raw')
class KittiRaw:
    """KITTI raw drive read directly from its zip; ground truth comes from the GPS/IMU."""

    def __init__(self, drive, root='~/kitti', start=0, frames=None, step=1):
        root = os.path.expanduser(os.environ.get('KITTI_ROOT', root))
        found = glob.glob(os.path.join(root, f'{drive}_*.zip'))
        if not found:
            raise FileNotFoundError(f'No {drive}_*.zip in {root}. Set KITTI_ROOT, or run: '
                                    f'ros2 run ad_stack fetch_kitti {drive} --out {root}')
        self.zip = zipfile.ZipFile(sorted(found)[0])
        names = self.zip.namelist()
        scans = {os.path.basename(n)[:10]: n for n in names if '/velodyne_points/data/' in n
                 and n.endswith('.bin')}
        oxts = {os.path.basename(n)[:10]: n for n in names if '/oxts/data/' in n
                and n.endswith('.txt')}
        ids = sorted(scans.keys() & oxts.keys())[start::step][:frames]
        self.scans = [scans[i] for i in ids]
        velo_to_imu = se3.inv(self._calibration(os.path.join(root, f'{drive[:10]}_calib.zip')))
        self.poses = [T @ velo_to_imu for T in self._oxts([oxts[i] for i in ids])]

    @staticmethod
    def _calibration(path):
        if not os.path.exists(path):
            return IMU_TO_VELO
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith('calib_imu_to_velo.txt'))
            txt = z.read(name).decode()
        R, t = (np.array(re.search(rf'^{k}: (.*)$', txt, re.M).group(1).split(), float)
                for k in 'RT')
        return se3.make(R.reshape(3, 3), t)

    def _oxts(self, names):
        poses, scale = [], None
        for n in names:
            v = np.array(self.zip.read(n).split()[:6], float)      # lat lon alt roll pitch yaw
            scale = scale or np.cos(np.radians(v[0]))
            x = scale * np.radians(v[1]) * 6378137
            y = scale * 6378137 * np.log(np.tan(np.radians(90 + v[0]) / 2))
            poses.append(se3.from_rpy(x, y, v[2], *np.degrees(v[3:])))
        return poses

    def __len__(self):
        return len(self.scans)

    def __iter__(self):
        for name, T in zip(self.scans, self.poses):
            pts = np.frombuffer(self.zip.read(name), np.float32).reshape(-1, 4)[:, :3]
            pts = pts.astype(float)
            # The sweep turns clockwise and starts behind the car.
            times = 0.5 * (1 - np.arctan2(pts[:, 1], pts[:, 0]) / np.pi)
            yield pts, times, T


@register('dataset', 'sim_city')
class SimCity:
    """Drives a multi-LiDAR rig around a block. Sweeps contain real motion distortion."""

    def __init__(self, rig='mkz_venus', laps=1.15, side=(60.0, 40.0), speed=8.0, frames=None,
                 lane_offset=0.0, azimuths=720, noise=0.02, seed=0):
        from .rig import load_rig
        self.lidars, self.az = load_rig(rig), azimuths
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self._build_world(np.random.default_rng(42), side)
        length = self.road.length * laps
        # Pull away from standstill at 2 m/s^2 like a real recording.
        t = np.arange(0, length / speed + speed / 2, 0.1)
        self.v = np.minimum(2.0 * t, speed)
        self.s = np.cumsum(self.v) * 0.1
        self.s = self.s[self.s < length][:frames]
        self.d = lane_offset
        self.poses = [self._pose(s) for s in self.s]

    def _build_world(self, rng, side):
        # The corner length is a multiple of the 0.5 m path step, so the road closes exactly.
        (a, b), corner = side, [19.0, np.pi / 2 / 19.0]
        # Start halfway along a straight, away from the smoothed corners.
        loop = [[a / 2, 0.0], corner, [b, 0.0], corner, [a, 0.0], corner, [b, 0.0], corner,
                [a / 2, 0.0]]
        self.road = Path.from_segments(loop, blend=6.0)
        boxes = []                                        # centre, half size, yaw
        for s in np.arange(0, self.road.length, 14.0):
            for sign in (-1, 1):
                x, y, yaw, kappa = self.road.at(s)
                if kappa > 0.02 and sign > 0:
                    continue
                L, W, H = rng.uniform(6, 12), rng.uniform(5, 9), rng.uniform(4, 14)
                c = self.road.to_xy(s, sign * (rng.uniform(9, 13) + W / 2))
                boxes.append([*c, H / 2, L / 2, W / 2, H / 2, yaw + rng.normal(0, 0.05)])
                if rng.random() < 0.6:                    # pole
                    c = self.road.to_xy(s + rng.uniform(3, 9), sign * 6.5)
                    boxes.append([*c, 3, 0.12, 0.12, 3, 0])
                if rng.random() < 0.4:                    # parked car
                    c = self.road.to_xy(s + rng.uniform(0, 5), sign * 5.0)
                    boxes.append([*c, 0.75, 2.3, 0.9, 0.75, yaw])
        self.boxes = np.array(boxes, float)

    def _pose(self, s):
        x, y, yaw, _ = self.road.at(s % self.road.length)
        x, y = x - self.d * np.sin(yaw), y + self.d * np.cos(yaw)
        return se3.from_rpy(x, y, 0, 0, 0, np.degrees(yaw))

    def __len__(self):
        return len(self.s)

    def __iter__(self):
        for s, v, T in zip(self.s, self.v, self.poses):
            pts, times = zip(*(self._scan(s, v * 0.1, lidar) for lidar in self.lidars))
            yield np.vstack(pts), np.concatenate(times), T

    def _scan(self, s, travel, lidar):
        """Ray-cast one LiDAR. Returned points are in the vehicle frame at firing time."""
        nr, na = len(lidar.elevations), self.az
        tau = np.arange(na) / na
        az = np.pi - 2 * np.pi * tau
        el = np.radians(lidar.elevations)[:, None]
        rays = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                         np.broadcast_to(np.sin(el), (nr, na))], -1)
        rays = rays @ lidar.pose[:3, :3].T                # vehicle frame
        # Vehicle pose for every firing time: this creates the motion distortion.
        P = [self._pose(s + (t - 0.5) * travel) for t in np.linspace(0, 1, 13)]
        which = np.minimum((tau * 12).round().astype(int), 12)
        R, t = np.stack([p[:3, :3] for p in P])[which], np.stack([p[:3, 3] for p in P])[which]
        o = np.einsum('aij,j->ai', R, lidar.pose[:3, 3]) + t                       # [na, 3]
        d = np.einsum('aij,raj->rai', R, rays)                                    # [nr, na, 3]
        with np.errstate(divide='ignore', invalid='ignore'):
            dist = np.where(d[..., 2] < -1e-6, -o[:, 2] / d[..., 2], np.inf)
            close = np.hypot(*(self.boxes[:, :2] - o[0, :2]).T) < lidar.max_range + 10
            for bx, by, bz, hx, hy, hz, yaw in self.boxes[close]:
                c, si = np.cos(yaw), np.sin(yaw)
                B = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
                lo, ld, h = (o - [bx, by, bz]) @ B, d @ B, np.array([hx, hy, hz])
                t1, t2 = (-h - lo) / ld, (h - lo) / ld
                near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
                dist = np.where((near < far) & (near > 0) & (near < dist), near, dist)
        ring, col = np.nonzero(dist < lidar.max_range)
        r = dist[ring, col] + self.rng.normal(0, self.noise, len(ring))
        return rays[ring, col] * r[:, None] + lidar.pose[:3, 3], tau[col]


def load_dataset(spec):
    return build('dataset', spec)
