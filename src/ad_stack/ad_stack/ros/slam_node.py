"""Live LiDAR odometry and SLAM on a PointCloud2 topic (real sensor, rig_node or rosbag)."""
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from .. import se3
from ..evaluate import load_config_file
from ..registry import load_plugins
from ..slam import Slam
from .convert import (fill_pose, fill_transform, stamp_seconds, tf_broadcaster,
                      timed_points_from_msg)
from .debug import Monitor


class SlamNode(Node):

    def __init__(self):
        super().__init__('lidar_slam')
        cfg = load_config_file(self.declare_parameter('config', 'slam_live.yaml').value)
        load_plugins(cfg.get('plugins'))
        self.slam = Slam(cfg.get('slam'))
        reliable = self.declare_parameter('reliable', False).value
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.frame, self.warned = None, False
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        # The scan where SLAM placed it. RViz cannot wait long enough for the pose of the raw cloud.
        self.scan_pub = self.create_publisher(PointCloud2, 'scan_in_map', 2)
        self.path_pub = self.create_publisher(PathMsg, 'path', 2)
        self.map_pub = self.create_publisher(
            PointCloud2, 'map', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf, self.monitor = tf_broadcaster(self), Monitor(self)
        self.create_subscription(PointCloud2, 'points', self.on_cloud, qos)
        self.create_timer(self.declare_parameter('map_period', 5.0).value, self.publish_map)

    def on_cloud(self, msg):
        pts, t = timed_points_from_msg(msg)
        if len(pts) < 100:
            return
        if t is not None and t.max() - t.min() > 1e-3:
            t = (t - t.min()) / (t.max() - t.min())
        else:
            t = None
            if not self.warned:
                self.get_logger().warning('The cloud has no per-point time: deskewing is off')
                self.warned = True
        pose = self.slam.process(pts, t)
        first, self.frame = self.frame is None, msg.header.frame_id
        header = Header(stamp=msg.header.stamp, frame_id='odom')
        odom = Odometry(header=header, child_frame_id=self.frame)
        fill_pose(odom.pose.pose, pose)
        self.odom_pub.publish(odom)
        # map -> odom carries the loop-closure correction.
        s = self.slam
        fix = TransformStamped(header=Header(stamp=msg.header.stamp, frame_id='map'),
                               child_frame_id='odom')
        correction = s.key_poses[-1] @ se3.inv(s.odom[s.keys[-1]])
        fill_transform(fix.transform, correction)
        tf = TransformStamped(header=header, child_frame_id=self.frame)
        fill_transform(tf.transform, pose)
        self.tf.sendTransform([fix, tf])
        if self.scan_pub.get_subscription_count():
            self.scan_pub.publish(point_cloud2.create_cloud_xyz32(
                fix.header, se3.apply(correction @ pose, pts[::2]).astype('float32')))
        if first:
            self.publish_map()
        now = self.get_clock().now().nanoseconds * 1e-9
        self.monitor.add(delay_ms=(now - stamp_seconds(msg.header.stamp)) * 1e3, points=len(pts),
                         key_poses=len(self.slam.key_poses))

    def publish_map(self):
        if self.frame is None:
            return
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id='map')
        self.map_pub.publish(point_cloud2.create_cloud_xyz32(
            header, self.slam.global_map().pts.astype('float32')))
        path = PathMsg(header=header)
        for T in self.slam.key_poses:
            path.poses.append(PoseStamped(header=header, pose=fill_pose(PoseStamped().pose, T)))
        self.path_pub.publish(path)


def main():
    rclpy.init()
    try:
        rclpy.spin(SlamNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
