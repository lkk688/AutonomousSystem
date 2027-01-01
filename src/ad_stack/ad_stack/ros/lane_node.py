"""Lane lines from one forward camera, placed on a flat road in the frame of the car.

Publishes lanes_markers (lines on the road), lanes_image (the image with the lines drawn in) and
lane_path, the middle between the two lines beside the car, for a lane-keeping controller to follow.
"""
import cv2
import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from nav_msgs.msg import Path
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..evaluate import load_config_file
from ..external import build_detector
from ..modules.lanes import centre_line, to_ground
from ..registry import load_plugins
from .convert import plan_msg, stamp_seconds, transform_matrix
from .debug import Monitor
from .detection_node import image_array

COLORS = ((255, 60, 60), (70, 130, 255), (255, 210, 0), (230, 60, 230), (0, 220, 220), (255, 140, 0))


class LaneNode(Node):

    def __init__(self):
        super().__init__('lanes')
        cfg = load_config_file(self.declare_parameter('config', 'lanes_live.yaml').value)
        load_plugins(cfg.get('plugins'))
        name = self.declare_parameter('detector', '').value or cfg['use']
        if name not in cfg['detectors']:
            raise ValueError(f'Unknown detector "{name}"; the config has {sorted(cfg["detectors"])}')
        self.detector = build_detector('lane_detector', cfg['detectors'][name], cfg.get('plugins'))
        self.base = self.declare_parameter('base_frame', 'base_link').value
        self.ground = self.declare_parameter('ground', 0.0).value      # height of the road there
        # Lines farther apart than this are not taken for the two sides of one lane.
        self.max_width = self.declare_parameter('max_lane_width', 5.0).value
        reliable = self.declare_parameter('reliable', False).value
        compressed = self.declare_parameter('compressed', False).value
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.marker_pub = self.create_publisher(MarkerArray, 'lanes_markers', 5)
        self.image_pub = self.create_publisher(Image, 'lanes_image', 2)
        self.path_pub = self.create_publisher(Path, 'lane_path', 5)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.sync = message_filters.TimeSynchronizer(
            [message_filters.Subscriber(self, CompressedImage if compressed else Image, 'image',
                                        qos_profile=qos),
             message_filters.Subscriber(self, CameraInfo, 'camera_info', qos_profile=qos)], 3)
        self.sync.registerCallback(self.on_image)
        self.log, self.warned, self.monitor = [], False, Monitor(self)
        self.create_timer(5.0, self.report)

    def on_image(self, msg, info):
        if isinstance(msg, CompressedImage):
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        else:
            image = image_array(msg)
        lanes = self.detector.detect(image)
        if self.image_pub.get_subscription_count():
            self.publish_image(image, lanes, msg.header)
        try:
            tf = self.tf.lookup_transform(self.base, msg.header.frame_id, Time())
        except TransformException as e:
            if not self.warned:
                self.warned = True
                self.get_logger().warning(f'No transform to {self.base} yet: {e}')
            return
        T, K = transform_matrix(tf.transform), np.array(info.k).reshape(3, 3)
        lines = [to_ground(lane.points, K, T, self.ground) for lane in lanes]
        lines = [p for p in lines if len(p) > 1]
        header = Header(stamp=msg.header.stamp, frame_id=self.base)
        self.publish_lines(lines, header)
        middle = centre_line(lines, width=(2.4, self.max_width))
        if middle is not None:
            path = plan_msg(middle, header)
            for pose in path.poses:
                pose.pose.position.z = self.ground
            self.path_pub.publish(path)
        now = self.get_clock().now().nanoseconds * 1e-9
        self.log.append((now - stamp_seconds(msg.header.stamp), len(lines), middle is not None))
        self.monitor.add(delay_ms=self.log[-1][0] * 1e3, lines=len(lines), path=middle is not None)

    def publish_lines(self, lines, header):
        out = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
        for i, line in enumerate(lines):
            m = Marker(header=header, ns='lanes', id=i, type=Marker.LINE_STRIP)
            m.pose.orientation.w, m.scale.x = 1.0, 0.12
            m.color.r, m.color.g, m.color.b = (c / 255 for c in COLORS[i % len(COLORS)])
            m.color.a = 1.0
            m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in line]
            out.markers.append(m)
        self.marker_pub.publish(out)

    def publish_image(self, image, lanes, header):
        out = np.ascontiguousarray(image).copy()
        for i, lane in enumerate(lanes):
            cv2.polylines(out, [np.round(lane.points).astype(np.int32)], False,
                          COLORS[i % len(COLORS)], max(2, out.shape[1] // 250), cv2.LINE_AA)
        h, w = out.shape[:2]
        self.image_pub.publish(Image(header=header, height=h, width=w, encoding='rgb8', step=3 * w,
                                     data=out.tobytes()))

    def report(self):
        if self.log:
            age, count, path = np.array(self.log, float).T
            self.get_logger().info(f'{len(age) / 5:.1f} Hz, delay {np.median(age) * 1e3:.0f} ms, '
                                   f'{count.mean():.1f} lines, path in {path.mean():.0%} of images')
            self.log = []


def main():
    rclpy.init()
    try:
        rclpy.spin(LaneNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
