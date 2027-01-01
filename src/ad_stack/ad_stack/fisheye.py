"""Wide-angle cameras turned into the six pinhole cameras that the surround models were trained with.

The "f-theta" model: the distance of a pixel from the image centre is a polynomial of the angle between its
ray and the axis of the camera. Camera axes: x right, y down, z forward.
"""
import numpy as np

from . import se3
from .modules.surround import CAMERAS

# nuScenes: direction in degrees, focal length for images of 1600 x 900
VIRTUAL = dict(zip(CAMERAS, ((0, 1266), (-55, 1266), (55, 1266), (180, 809), (110, 1266), (-110, 1266))))


def looking(yaw, pitch=0.0):
    """Rotation camera -> vehicle (x forward, y left, z up) for a camera that looks in this direction, deg."""
    a, b = np.radians([yaw, pitch])
    z = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    x = np.array([np.sin(a), -np.cos(a), 0.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


class FTheta:
    """One camera: poly with the coefficients of angle -> pixels, lowest power first."""

    def __init__(self, to_vehicle, poly, center, size, max_angle=np.pi, affine=(1.0, 0.0, 0.0)):
        self.T, self.poly = np.asarray(to_vehicle, float), np.asarray(poly, float)
        self.center, self.size, self.max_angle = np.asarray(center, float), tuple(size), max_angle
        self.affine = affine

    @classmethod
    def from_nurec(cls, c):
        """From one entry of `camera_calibrations` in a NuRec scene."""
        p = c['camera_model']['parameters']
        return cls(c['T_sensor_rig'], p['angle_to_pixeldist_poly'], p['principal_point'], p['resolution'],
                   p['max_angle'], p.get('linear_cde') or (1.0, 0.0, 0.0))

    def project(self, rays):
        """Rays [..., 3] in camera axes -> pixels [..., 2] and whether the camera sees them."""
        side = np.hypot(rays[..., 0], rays[..., 1])
        angle = np.arctan2(side, rays[..., 2])
        r = np.polynomial.polynomial.polyval(angle, self.poly) / np.maximum(side, 1e-9)
        x, y = rays[..., 0] * r, rays[..., 1] * r
        c, d, e = self.affine
        uv = np.stack([c * x + d * y, e * x + y], -1) + self.center
        ok = (angle < self.max_angle) & (uv >= 0).all(-1) & (uv <= np.array(self.size) - 1).all(-1)
        return uv, ok


class VirtualRig:
    """Renders the virtual cameras from real ones. Where several cameras see the same direction, the one with
    its axis closest is used. Each virtual camera sits where its main source is, so only the parts that come
    from a second camera are slightly displaced, and only for near objects.
    """

    def __init__(self, cameras, width=800, height=450):
        self.names, self.size = list(cameras), (width, height)
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        self.intrinsics, self.cam_to_ego, self.maps = [], [], []
        for yaw, focal in VIRTUAL.values():
            f = focal * width / 1600
            K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
            R = looking(yaw)
            rays = np.stack([(u - width / 2) / f, (v - height / 2) / f, np.ones_like(u)], -1) @ R.T
            best, source, where = np.full(u.shape, -2.0), np.full(u.shape, -1), np.zeros((*u.shape, 2))
            for i, cam in enumerate(cameras.values()):
                local = rays @ cam.T[:3, :3]
                uv, ok = cam.project(local)
                near = np.where(ok, local[..., 2] / np.linalg.norm(local, axis=-1), -2.0)
                take = near > best
                best[take], source[take], where[take] = near[take], i, uv[take]
            used = np.bincount(source[source >= 0], minlength=len(self.names))
            main = list(cameras.values())[int(used.argmax())]
            self.intrinsics.append(K)
            self.cam_to_ego.append(se3.make(R, main.T[:3, 3]))
            self.maps.append([(i, where.astype(np.float32), source == i)
                              for i in np.flatnonzero(used)])
        self.intrinsics, self.cam_to_ego = np.stack(self.intrinsics), np.stack(self.cam_to_ego)
        sizes = [c.size for c in cameras.values()]
        self.source_size = dict(zip(self.names, sizes))

    def render(self, images):
        """{name: RGB image} -> [6, H, W, 3]. The images may be smaller than the calibration says."""
        import cv2
        out = np.zeros((len(self.maps), self.size[1], self.size[0], 3), np.uint8)
        for k, parts in enumerate(self.maps):
            for i, where, mask in parts:
                img = images[self.names[i]]
                scale = img.shape[1] / self.source_size[self.names[i]][0]
                xy = (where + 0.5) * np.float32(scale) - np.float32(0.5)
                view = cv2.remap(img, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
                out[k][mask] = view[mask]
        return out
