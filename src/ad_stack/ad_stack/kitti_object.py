"""KITTI 3D object detection data (training set, 7481 labelled frames)."""
import os
from dataclasses import dataclass

import numpy as np

from .geometry import Box, wrap


class Calibration:
    """Projections between the LiDAR frame, the rectified camera frame and image 2."""

    def __init__(self, path):
        with open(path) as f:
            rows = dict(line.split(':', 1) for line in f if ':' in line)
        m = {k: np.array(v.split(), float) for k, v in rows.items()}
        self.P = m['P2'].reshape(3, 4)
        self.lidar_to_cam = np.eye(4)
        self.lidar_to_cam[:3] = m['R0_rect'].reshape(3, 3) @ m['Tr_velo_to_cam'].reshape(3, 4)
        self.cam_to_lidar = np.linalg.inv(self.lidar_to_cam)

    def to_lidar(self, pts):
        return pts @ self.cam_to_lidar[:3, :3].T + self.cam_to_lidar[:3, 3]

    def to_image(self, pts):
        """LiDAR points -> pixels [N, 2] and depth [N]."""
        cam = pts @ self.lidar_to_cam[:3, :3].T + self.lidar_to_cam[:3, 3]
        uvw = cam @ self.P[:, :3].T + self.P[:, 3]
        depth = uvw[:, 2]
        return uvw[:, :2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)[:, None], depth

    def in_view(self, pts, shape):
        uv, depth = self.to_image(pts)
        h, w = shape[:2]
        return (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


@dataclass
class Frame:
    points: np.ndarray                     # [N, 4] x, y, z, intensity in the LiDAR frame
    image: np.ndarray = None               # [H, W, 3] RGB
    calib: Calibration = None


@dataclass
class Label:
    type: str
    truncated: float
    occluded: int
    bbox: np.ndarray                       # 2D box x1, y1, x2, y2
    box: Box                               # 3D box in the LiDAR frame


def box_corners(b):
    """8 corners [8, 3]; b.z is the centre height."""
    xy = np.vstack([b.corners(), b.corners()])
    return np.c_[xy, np.repeat([b.z - b.height / 2, b.z + b.height / 2], 4)]


def image_box(b, calib, shape):
    """2D box around the projected 3D box, clipped to the image; None if out of view."""
    uv, depth = calib.to_image(box_corners(b))
    if (depth < 0.1).any():
        return None
    h, w = shape[:2]
    x1, y1 = np.clip(uv.min(0), 0, [w - 1, h - 1])
    x2, y2 = np.clip(uv.max(0), 0, [w - 1, h - 1])
    return np.array([x1, y1, x2, y2]) if x2 > x1 and y2 > y1 else None


def ring_numbers(points):
    """Laser number of every point of an unfiltered KITTI scan, 0 = highest beam.

    The file stores one laser after the other, each turning once, so a new ring starts where
    the azimuth jumps back from the fourth quadrant to the first.
    """
    azimuth = np.arctan2(points[:, 1], points[:, 0]) % (2 * np.pi)
    start = (azimuth[1:] < np.pi / 2) & (azimuth[:-1] > 3 * np.pi / 2)
    return np.r_[0, np.cumsum(start)]


class KittiObject:
    """beams: keep only this many of the 64 lasers, to imitate a cheaper sensor."""

    def __init__(self, root=None, split='val', frames=None, images=True, beams=64):
        if beams not in (64, 32, 16, 8):
            raise ValueError('beams must be 64, 32, 16 or 8')
        self.step = 64 // beams
        root = root or os.environ.get('KITTI_ROOT', '~/kitti')
        self.dir = os.path.join(os.path.expanduser(root), 'training')
        if not os.path.isdir(os.path.join(self.dir, 'velodyne')):
            raise FileNotFoundError(f'No KITTI object data in {self.dir}; set KITTI_ROOT')
        from .rig import config_path
        with open(config_path(f'kitti_{split}.txt')) as f:
            self.ids = f.read().split()
        if frames:                         # spread a subset over the whole split
            self.ids = self.ids[::max(1, len(self.ids) // frames)][:frames]
        self.images = images

    def __len__(self):
        return len(self.ids)

    def _path(self, kind, i, ext):
        return os.path.join(self.dir, kind, f'{self.ids[i]}.{ext}')

    def image_shape(self, i):
        """Read (height, width) from the PNG header without decoding the image."""
        with open(self._path('image_2', i, 'png'), 'rb') as f:
            head = f.read(24)
        return int.from_bytes(head[20:24], 'big'), int.from_bytes(head[16:20], 'big')

    def scan(self, i, calib):
        """[N, 5]: x, y, z, intensity and laser number of the points inside the image.

        Only that part of the scan is labelled.
        """
        pts = np.fromfile(self._path('velodyne', i, 'bin'), np.float32).reshape(-1, 4)
        ring = ring_numbers(pts)
        ok = (ring % self.step == 0) & calib.in_view(pts[:, :3], self.image_shape(i))
        return np.c_[pts[ok], ring[ok]].astype(np.float32)

    def frame(self, i):
        calib, image = Calibration(self._path('calib', i, 'txt')), None
        if self.images:
            import cv2
            image = cv2.imread(self._path('image_2', i, 'png'))[..., ::-1]
        return Frame(self.scan(i, calib)[:, :4], image, calib)

    def labels(self, i):
        calib, out = Calibration(self._path('calib', i, 'txt')), []
        with open(self._path('label_2', i, 'txt')) as f:
            for line in f:
                v = line.split()
                n = np.array(v[1:], float)
                h, w, length, ry = n[7], n[8], n[9], n[13]
                x, y, z = calib.to_lidar(n[None, 10:13])[0]       # centre of the bottom face
                box = Box(x, y, wrap(-ry - np.pi / 2), length, w, h, z=z + h / 2, label=v[0])
                out.append(Label(v[0], n[0], int(n[1]), n[3:7], box))
        return out
