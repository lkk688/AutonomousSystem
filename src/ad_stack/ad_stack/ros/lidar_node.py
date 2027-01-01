"""Runs the configured LiDAR perception on a real sensor or rosbag (PointCloud2 input).

Tracking happens in the sensor frame, so velocities are relative to the vehicle.
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..evaluate import load_config
from ..modules.perception import LidarDetector
from ..pipeline import DEFAULT_STACK
from ..registry import build, load_plugins
from .convert import detections_msg, marker_msg, points_from_msg
from .debug import Monitor


class LidarNode(Node):

    def __init__(self):
        super().__init__('lidar_perception')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        self.min_range = self.declare_parameter('min_range', 2.5).value
        self.max_range = self.declare_parameter('max_range', 60.0).value
        # Best effort matches every driver, but losing one fragment of a large cloud loses the
        # whole cloud. Reliable needs a publisher that is reliable too.
        reliable = self.declare_parameter('reliable', False).value
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        load_plugins(cfg.get('plugins'))
        stack = {**DEFAULT_STACK, **(cfg.get('stack') or {})}
        self.detector = LidarDetector(stack)
        # Off when tracking_node follows: it knows the motion of the car and tracks in a fixed frame.
        track = self.declare_parameter('tracker', True).value
        self.tracker = build('tracker', stack['tracker'] if track else 'none')
        self.last = None
        self.det_pub = self.create_publisher(Detection3DArray, 'objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'objects_markers', 10)
        self.monitor = Monitor(self)
        self.create_subscription(PointCloud2, 'points', self.on_cloud, qos)

    def on_cloud(self, msg):
        now = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        dt = 0.1 if self.last is None else now - self.last
        self.last = now
        if not 0 < dt < 1.0:      # first frame, dropped frames or a looping rosbag
            dt = 0.1
        pts = points_from_msg(msg)
        r2 = (pts[:, :2] ** 2).sum(1)
        pts = pts[(r2 > self.min_range ** 2) & (r2 < self.max_range ** 2)]
        objects = self.tracker.update(self.detector.detect(pts), dt)
        self.det_pub.publish(detections_msg(objects, msg.header))
        self.marker_pub.publish(marker_msg(objects, msg.header))
        self.monitor.add(delay_ms=(self.get_clock().now().nanoseconds * 1e-9 - now) * 1e3,
                         points=len(pts), objects=len(objects))


def main():
    rclpy.init()
    try:
        rclpy.spin(LidarNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
