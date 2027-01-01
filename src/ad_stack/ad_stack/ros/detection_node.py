"""3D object detection and tracking on live LiDAR, optionally fused with one camera.

The KITTI-trained network expects a LiDAR about 1.73 m above the ground, x forward, with
intensity in 0..1. Use sensor_height, yaw and intensity_scale to adapt another sensor.
"""
import message_filters
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from .. import modules, se3  # noqa: F401  (modules registers the built-in algorithms)
from ..evaluate import load_config_file
from ..evaluate_detection import DEFAULTS
from ..external import build_detector
from ..geometry import wrap
from ..registry import build, load_plugins
from .convert import detections_msg, marker_msg, stamp_seconds, transform_matrix
from .debug import Monitor

KITTI_HEIGHT = 1.73


class PinholeCalibration:
    """Same interface as kitti_object.Calibration, filled from CameraInfo and TF."""

    def __init__(self, K, lidar_to_cam):
        self.K, self.T = K, lidar_to_cam

    def to_image(self, pts):
        uvw = se3.apply(self.T, pts) @ self.K.T
        depth = uvw[:, 2]
        return uvw[:, :2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)[:, None], depth


def image_array(msg):
    """Image message -> RGB array."""
    if msg.encoding not in ('bgr8', 'rgb8'):
        raise ValueError(f'Image encoding {msg.encoding} is not supported; use bgr8 or rgb8')
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :3 * msg.width]
    img = img.reshape(msg.height, msg.width, 3)
    return img if msg.encoding == 'rgb8' else img[..., ::-1]


class DetectionNode(Node):

    def __init__(self):
        super().__init__('detection')
        cfg = load_config_file(self.declare_parameter('config', 'detection_live.yaml').value)
        load_plugins(cfg.get('plugins'))
        c = {**DEFAULTS, **(cfg.get('detection') or {})}
        self.lidar = build_detector('detector3d', c['detector3d'], cfg.get('plugins'))
        self.camera = build_detector('camera_detector', c['camera_detector'], cfg.get('plugins'))
        self.fusion = build('fusion', c['fusion'])
        # Off when tracking_node follows: it knows the motion of the car and tracks in a fixed frame.
        track = self.declare_parameter('tracker', True).value
        self.tracker = build('tracker', cfg.get('tracker', 'kalman') if track else 'none')
        height = self.declare_parameter('sensor_height', KITTI_HEIGHT).value
        yaw = self.declare_parameter('yaw', 0.0).value                # degrees, sensor -> car
        self.scale = self.declare_parameter('intensity_scale', 1.0).value
        self.min_score = self.declare_parameter('min_score', 0.3).value
        self.to_car = se3.from_rpy(0, 0, height - KITTI_HEIGHT, 0, 0, yaw)
        self.yaw, self.last, self.warned = np.radians(yaw), None, set()

        self.det_pub = self.create_publisher(Detection3DArray, 'objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'objects_markers', 10)
        self.monitor = Monitor(self)
        reliable = self.declare_parameter('reliable', False).value
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        name = c['camera_detector']
        if (name['name'] if isinstance(name, dict) else name) == 'none':
            self.create_subscription(PointCloud2, 'points', self.on_data, qos)
        else:
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            subs = [message_filters.Subscriber(self, t, topic, qos_profile=qos) for t, topic in
                    ((PointCloud2, 'points'), (Image, 'image'), (CameraInfo, 'camera_info'))]
            self.sync = message_filters.ApproximateTimeSynchronizer(subs, 3, 0.05)
            self.sync.registerCallback(self.on_data)

    def warn_once(self, text):
        if text not in self.warned:
            self.warned.add(text)
            self.get_logger().warning(text)

    def on_data(self, cloud, image=None, info=None):
        now = stamp_seconds(cloud.header.stamp)
        dt = 0.1 if self.last is None else now - self.last
        self.last = now
        dt = dt if 0 < dt < 1.0 else 0.1
        names = {f.name for f in cloud.fields}
        has_i = 'intensity' in names
        if not has_i:
            self.warn_once('The cloud has no intensity; learned detectors will do worse')
        arr = point_cloud2.read_points(cloud, ['x', 'y', 'z'] + ['intensity'] * has_i,
                                       skip_nans=True)
        xyz = np.stack([arr[k].astype(float).ravel() for k in 'xyz'], 1)
        if not len(xyz):
            return
        inten = arr['intensity'].astype(float).ravel() * self.scale if has_i else np.zeros(len(xyz))
        if inten.max() > 1.5:
            self.warn_once('Intensity exceeds 1: set intensity_scale (0.0039 for 0..255)')
        points = np.c_[se3.apply(self.to_car, xyz), inten].astype(np.float32)
        boxes = self.lidar.detect(points)
        # Back into the sensor frame, where the camera calibration and TF apply.
        back = se3.inv(self.to_car)
        for b in boxes:
            b.x, b.y, b.z = map(float, se3.apply(back, np.array([[b.x, b.y, b.z]]))[0])
            b.yaw = wrap(b.yaw - self.yaw)
        if image is not None:
            try:
                tf = self.tf.lookup_transform(image.header.frame_id, cloud.header.frame_id, Time())
            except TransformException as e:
                self.warn_once(f'No transform to the camera yet: {e}')
                return
            calib = PinholeCalibration(np.array(info.k).reshape(3, 3),
                                       transform_matrix(tf.transform))
            boxes = self.fusion.fuse(boxes, self.camera.detect(image_array(image)), calib,
                                     (image.height, image.width))
        boxes = self.tracker.update([b for b in boxes if b.score >= self.min_score], dt)
        self.det_pub.publish(detections_msg(boxes, cloud.header))
        self.marker_pub.publish(marker_msg(boxes, cloud.header))
        self.monitor.add(delay_ms=(self.get_clock().now().nanoseconds * 1e-9 - now) * 1e3,
                         objects=len(boxes))


def main():
    rclpy.init()
    try:
        rclpy.spin(DetectionNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
