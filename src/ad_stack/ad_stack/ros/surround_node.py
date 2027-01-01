"""Runs a large surround-view detector, such as BEVFusion, on live LiDAR and cameras.

Callbacks only store messages. A second thread always takes the newest cloud, so a slow model
skips clouds instead of falling behind; skipped clouds still count as LiDAR history. The model
itself runs in a child process with its own Python environment (see external.py).
"""
import threading
import time
import traceback
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from .. import modules, se3  # noqa: F401  (modules registers the built-in algorithms)
from ..evaluate import load_config_file
from ..external import build_model, expand
from ..geometry import Box, wrap
from ..modules.surround import CAMERAS, CLASSES
from ..registry import build, load_plugins
from ..surround_input import FrameBuilder
from .convert import (detections_msg, line_markers, marker_msg, plan_msg, pose_matrix,
                      stamp_seconds, transform_matrix)
from .debug import Monitor
from .image_sources import image_source


def move(boxes, T):
    """Boxes in another frame; T may be tilted a little, the boxes stay upright."""
    turn = np.arctan2(T[1, 0], T[0, 0])
    c, s = np.cos(turn), np.sin(turn)
    for b in boxes:
        b.x, b.y, b.z = map(float, se3.apply(T, np.array([[b.x, b.y, b.z]]))[0])
        b.vx, b.vy, b.yaw = c * b.vx - s * b.vy, s * b.vx + c * b.vy, wrap(b.yaw + turn)
    return boxes


class SurroundNode(Node):

    def __init__(self):
        super().__init__('surround')
        name = self.declare_parameter('config', 'surround_live.yaml').value
        self.cfg = load_config_file(name)
        load_plugins(self.cfg.get('plugins'))
        choice = self.declare_parameter('model', '').value or self.cfg['use']
        self.spec = expand(self.cfg['models'][choice])
        use, lidar = self.spec.pop('cameras', True), self.spec.pop('lidar', True)
        self.base = self.declare_parameter('base_frame', 'base_link').value
        self.scale = self.declare_parameter('intensity_scale', 1.0).value
        self.min_score = self.declare_parameter('min_score', 0.3).value
        compressed = self.declare_parameter('compressed', True).value
        backend = self.declare_parameter('image_backend', 'ros').value
        if backend != 'ros' and use and self.spec.get('python'):
            raise ValueError(f'image_backend "{backend}" shares GPU memory with the model, so the '
                             f'model must run in this process: remove `python` from its config')
        self.command = self.declare_parameter('command', 'straight').value
        reliable = self.declare_parameter('reliable', True).value
        tracker = self.declare_parameter('tracker', True).value and self.cfg.get('tracker')
        self.tracker = build('tracker', tracker) if tracker else None

        # A model in this process is loaded here: libraries such as PyTorch must not be imported by
        # two threads at once. One in a child process is loaded by the worker thread.
        self.model = None if self.spec.get('python') else build_model(
            self.spec, self.cfg.get('plugins'))
        self.det_pub = self.create_publisher(Detection3DArray, 'objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'objects_markers', 10)
        # Only for models that also find road lines, predict motion or plan a path.
        self.line_pub = self.create_publisher(MarkerArray, 'scene_markers', 10)
        self.plan_pub = self.create_publisher(Path, 'plan', 10)
        self.tf = Buffer()
        # Only the mounting poses are needed, so the busy /tf topic is not subscribed.
        self.create_subscription(TFMessage, '/tf_static', self.on_static_tf, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_track, self.stamps = None, deque(maxlen=20)
        age = self.declare_parameter('max_image_age', 0.25).value
        self.builder = FrameBuilder(np.eye(4), CAMERAS if use else (), slop=age,
                                    merge=lidar)
        self.lidar_frame, self.ready = None, threading.Condition()
        self.received, self.done, self.waiting = 0, 0.0, None
        self.log, self.monitor = deque(maxlen=200), Monitor(self)

        def qos(depth):
            return QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE if reliable
                              else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, 'points', self.on_cloud, qos(5))
        # Never reliable: poses are frequent and interpolated, so a lost one does not matter, but
        # waiting until DDS sends it again holds back all later ones for up to a second.
        self.create_subscription(Odometry, 'odom', self.on_odom, QoSProfile(
            depth=100, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.images = image_source(backend)
        self.images.start(self, self.builder.cameras, {'compressed': compressed, 'qos': qos(5)},
                          self.on_info, self.on_image)
        self.create_timer(5.0, self.report)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------ callbacks: store only
    def fixed(self, frame):
        """Mounting pose of a sensor on the vehicle, or None while TF does not have it."""
        try:
            return transform_matrix(self.tf.lookup_transform(self.base, frame, Time()).transform)
        except TransformException as e:
            self.waiting = str(e)
            return None

    def on_static_tf(self, msg):
        for t in msg.transforms:
            self.tf.set_transform_static(t, 'static')

    def on_odom(self, msg):
        with self.ready:
            self.builder.add_pose(stamp_seconds(msg.header.stamp), pose_matrix(msg.pose.pose))
            self.ready.notify()

    def on_info(self, name, msg):
        if name not in self.builder.calib:
            pose = self.fixed(msg.header.frame_id)
            if pose is not None:
                with self.ready:
                    self.builder.set_camera(name, np.array(msg.k), pose)
                # The calibration does not change. Fewer messages leave time for the others.
                self.destroy_subscription(self.images.infos.pop(name))

    def on_image(self, name, time, image):
        with self.ready:
            self.builder.add_image(name, time, image)
            self.ready.notify()

    def on_cloud(self, msg):
        if self.lidar_frame is None:
            pose = self.fixed(msg.header.frame_id)
            if pose is None:
                return
            self.builder.lidar_to_ego, self.lidar_frame = pose, msg.header.frame_id
        a = point_cloud2.read_points(msg, ['x', 'y', 'z', 'intensity'], skip_nans=True)
        pts = np.stack([a[k].ravel().astype(np.float32) for k in ('x', 'y', 'z', 'intensity')], 1)
        pts[:, 3] *= self.scale
        with self.ready:
            self.builder.add_cloud(stamp_seconds(msg.header.stamp), pts)
            self.stamps.append((stamp_seconds(msg.header.stamp), msg.header.stamp))
            self.received += 1
            self.ready.notify()

    # ------------------------------------------------------------ worker thread
    def work(self):
        try:
            self.model = self.model or build_model(self.spec, self.cfg.get('plugins'))
            self.get_logger().info('Model loaded')
            while rclpy.ok():
                self.step()
        except Exception:
            if rclpy.ok():
                self.get_logger().error(traceback.format_exc())
                rclpy.try_shutdown()

    def step(self):
        with self.ready:
            newest = self.builder.clouds[-1][0] if self.builder.clouds else None
            if newest is not None and newest < self.done - 1.0:
                self.done = 0.0                            # time jumped back: a replay restarted
            t0, clouds = time.perf_counter(), self.builder.latest(self.done)
            if clouds is None:
                if newest is not None and newest > self.done:
                    self.waiting = 'no ' + ', '.join(self.builder.missing(newest))
                self.ready.wait(0.2)
                return
            self.done = clouds[-1][0]
            stamp = next(s for t, s in self.stamps if t == self.done)
            # Callbacks wait meanwhile (some ms); their queues hold the messages.
            frame = self.builder.frame(clouds)
            frame['command'] = self.command
        t1 = time.perf_counter()
        out = self.model.run(frame)
        if 'boxes' not in out:                             # models that only draw the road
            out.update(boxes=np.zeros((0, 9)), scores=np.zeros(0), labels=np.zeros(0, int))
        t2 = time.perf_counter()
        keep = out['scores'] >= self.min_score
        boxes = [Box(*map(float, b[[0, 1, 6, 3, 4, 5, 7, 8]]), z=float(b[2]), label=CLASSES[k],
                     score=float(s))
                 for b, k, s in zip(out['boxes'][keep], out['labels'][keep], out['scores'][keep])]
        if self.tracker:                                   # in the fixed frame: the car moves
            T = frame['ego_to_global'] @ frame['lidar_to_ego']
            dt = frame['time'] - (self.last_track or frame['time'])
            self.last_track = frame['time']
            boxes = move(self.tracker.update(move(boxes, T), dt if 0 < dt < 1 else 0.1), se3.inv(T))
        header = PointCloud2().header
        header.stamp, header.frame_id = stamp, self.lidar_frame
        self.det_pub.publish(detections_msg(boxes, header))
        self.marker_pub.publish(marker_msg(boxes, header))
        if 'trajectory' in out:                            # starts at the LiDAR: move to the base
            header_ego = PointCloud2().header
            header_ego.stamp, header_ego.frame_id = stamp, self.base
            self.plan_pub.publish(plan_msg(out['trajectory'] + frame['lidar_to_ego'][:2, 3],
                                           header_ego))
        if 'map_lines' in out or 'futures' in out:
            self.line_pub.publish(line_markers(out, keep, self.min_score, header))
        age = self.get_clock().now().nanoseconds * 1e-9 - frame['time']
        self.waiting = None
        self.log.append((time.monotonic(), (t1 - t0) * 1e3, (t2 - t1) * 1e3, age * 1e3, len(boxes),
                         len(frame['sweep_sizes'])))
        self.monitor.add(delay_ms=age * 1e3, model_ms=(t2 - t1) * 1e3, objects=len(boxes))

    def report(self):
        now, rows = time.monotonic(), [r for r in self.log if r[0] > time.monotonic() - 5]
        if rows:
            r = np.array(rows)
            m = np.median(r, 0)
            self.get_logger().info(
                f'{len(r) / (now - r[0, 0] + 1e-9):.1f} Hz of {self.received / 5:.1f} Hz clouds, '
                f'frame {m[1]:.0f} ms, model {m[2]:.0f} ms, delay after the cloud {m[3]:.0f} ms '
                f'(95 %: {np.percentile(r[:, 3], 95):.0f}), {m[4]:.0f} objects, {m[5]:.0f} sweeps')
        elif not self.received:
            self.get_logger().warning(
                'No clouds received. If the driver publishes "best effort", set reliable:=false')
        elif self.waiting:
            self.get_logger().warning(f'Waiting: {self.waiting}')
        self.received = 0


def main():
    rclpy.init()
    node = None
    try:
        node = SurroundNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
        try:
            if node is not None:
                node.worker.join(5)
                if hasattr(node.model, 'close'):
                    node.model.close()
        except KeyboardInterrupt:                          # launch may interrupt twice
            pass


if __name__ == '__main__':
    main()
