"""Collects live sensor data into the frames that the surround models expect.

Independent of ROS. Feed it clouds, images and vehicle poses in any order; frame() returns the
same dict as nuscenes_data.NuScenesFrames: the current cloud, the earlier ones moved into its
coordinate frame, and for each camera the image closest in time.
"""
import bisect
from collections import deque

import numpy as np

from . import se3


class PoseBuffer:
    """Vehicle poses over time, with interpolation."""

    def __init__(self, seconds=3.0, tolerance=0.02):
        self.seconds, self.tolerance = seconds, tolerance
        self.times, self.poses = [], []

    def add(self, time, pose):
        if self.times and time < self.times[-1] - self.seconds:
            self.times, self.poses = [], []                # time jumped back: a replay restarted
        k = bisect.bisect_left(self.times, time)
        if k < len(self.times) and self.times[k] == time:
            self.poses[k] = pose
            return
        self.times.insert(k, time)
        self.poses.insert(k, pose)
        old = bisect.bisect_left(self.times, self.times[-1] - self.seconds)
        del self.times[:old], self.poses[:old]

    def at(self, time, tolerance=None):
        """Pose at this time. Beyond either end: the closest pose within `tolerance`, or None."""
        if not self.times:
            return None
        k = bisect.bisect_left(self.times, time)
        if k < len(self.times) and self.times[k] == time:
            return self.poses[k]
        if k in (0, len(self.times)):
            j = min(k, len(self.times) - 1)
            return self.poses[j] if abs(self.times[j] - time) <= (
                self.tolerance if tolerance is None else tolerance) else None
        from scipy.spatial.transform import Rotation
        t0, t1, a, b = self.times[k - 1], self.times[k], self.poses[k - 1], self.poses[k]
        s = (time - t0) / (t1 - t0)
        turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec() * s
        return se3.make(a[:3, :3] @ Rotation.from_rotvec(turn).as_matrix(),
                        (1 - s) * a[:3, 3] + s * b[:3, 3])


class FrameBuilder:
    """
    lidar_to_ego: pose of the LiDAR on the vehicle.
    cameras: names in the order of the model. Set their calibration with set_camera().
    sweeps, history: use at most this many earlier clouds, not older than `history` seconds.
    slop: largest accepted time between the cloud and an image. Cameras drop frames, and the motion
        of the vehicle is compensated, so a slightly old image is better than no output.
    """

    def __init__(self, lidar_to_ego, cameras=(), sweeps=10, history=0.55, slop=0.25,
                 merge=True):
        self.lidar_to_ego, self.cameras = np.asarray(lidar_to_ego, float), list(cameras)
        self.sweeps, self.history, self.slop = sweeps, history, slop
        self.merge = merge                                 # false: only the newest cloud, not older ones
        self.poses, self.clouds = PoseBuffer(), deque()
        self.images = {c: deque(maxlen=12) for c in self.cameras}
        self.calib, self.run = {}, 0

    def set_camera(self, name, intrinsics, cam_to_ego):
        self.calib[name] = (np.asarray(intrinsics, float).reshape(3, 3), np.asarray(cam_to_ego, float))

    def add_pose(self, time, pose):
        self.poses.add(time, pose)

    def add_cloud(self, time, points):
        """points [N, 4]: x, y, z, intensity 0..255 in the LiDAR frame."""
        if self.clouds and not 0 < time - self.clouds[-1][0] < 5 * self.history:
            self.clouds.clear()                            # a gap or a restart: forget the past
            self.run += 1
        self.clouds.append((time, np.asarray(points, np.float32)))
        while len(self.clouds) > self.sweeps + 1:
            self.clouds.popleft()

    def add_image(self, name, time, image):
        """image: RGB array [H, W, 3], bytes of a JPEG file, or RGB tensor [3, H, W] on the GPU."""
        queue = self.images[name]
        if queue and time < queue[-1][0]:
            queue.clear()
        queue.append((time, image))

    def _image(self, name, time):
        return min(self.images[name], key=lambda x: abs(x[0] - time), default=None)

    def missing(self, time):
        """What frame() still lacks for the cloud at this time."""
        out = [c for c in self.cameras if c not in self.calib]
        for c in self.cameras:
            best = self._image(c, time)
            if best is None or abs(best[0] - time) > self.slop:
                out.append(f'{c} image')
        if self.poses.at(time) is None:
            out.append('vehicle pose')
        return out

    def latest(self, after=0.0):
        """Clouds up to the newest one that is complete and later than `after`, or None.

        Messages of different sensors do not arrive in order. Taking the newest complete cloud
        instead of waiting for the very newest keeps the output steady under load.
        """
        clouds = list(self.clouds)
        while clouds and clouds[-1][0] > after:
            if not self.missing(clouds[-1][0]):
                return clouds
            clouds.pop()
        return None

    def frame(self, clouds=None):
        """Frame for the newest cloud, or None if something is missing.

        clouds: a snapshot list(self.clouds) that ends with the cloud to use.
        """
        clouds = list(clouds or self.clouds)
        if not clouds or self.missing(clouds[-1][0]):
            return None
        now, points = clouds[-1]
        ego_to_global = self.poses.at(now)
        from_global = se3.inv(ego_to_global @ self.lidar_to_ego)
        parts = [np.c_[points, np.zeros(len(points), np.float32)]]
        for time, p in reversed(clouds[:-1] if self.merge else []):
            pose = self.poses.at(time)
            if now - time > self.history or pose is None:
                break
            T = (from_global @ pose @ self.lidar_to_ego).astype(np.float32)
            p = p[(np.abs(p[:, :2]) >= 1.0).any(1)]        # drop returns from the vehicle itself
            parts.append(np.c_[p[:, :3] @ T[:3, :3].T + T[:3, 3], p[:, 3],
                               np.full(len(p), now - time, np.float32)])
        if len(parts) == 1 and self.merge:                                # as in training, at the start of a drive
            far = parts[0][(np.abs(points[:, :2]) >= 1.0).any(1)]
            parts += [far] * self.sweeps
        out = {'points': np.concatenate(parts), 'sweep_sizes': np.array([len(p) for p in parts]),
               'time': now, 'scene': f'run{self.run}', 'lidar_to_ego': self.lidar_to_ego,
               'ego_to_global': ego_to_global}
        if self.cameras:
            found = [self._image(c, now) for c in self.cameras]
            K, to_ego = zip(*(self.calib[c] for c in self.cameras))
            poses = [self.poses.at(t, tolerance=np.inf) for t, _ in found]
            out.update(intrinsics=np.stack(K), cam_to_ego=np.stack(to_ego),
                       cam_to_lidar=np.stack([from_global @ p @ c for p, c in zip(poses, to_ego)]),
                       cam_time=np.array([t for t, _ in found]))
            if isinstance(found[0][1], np.ndarray):
                out['images'] = np.stack([i for _, i in found])
            elif not isinstance(found[0][1], bytes):
                out['gpu_images'] = [i for _, i in found]
            else:
                out['jpeg'] = np.frombuffer(b''.join(i for _, i in found), np.uint8)
                out['jpeg_sizes'] = np.array([len(i) for _, i in found])
        return out
