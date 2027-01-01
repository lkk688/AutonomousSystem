"""Merges the LiDARs of a rig (config/rigs.yaml) into one cloud in the vehicle frame."""
import message_filters
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header

from .. import se3
from ..rig import load_rig
from .convert import stamp_seconds, timed_cloud_msg, timed_points_from_msg


class RigNode(Node):

    def __init__(self):
        super().__init__('lidar_rig')
        self.lidars = load_rig(self.declare_parameter('rig', 'mkz_venus').value)
        self.frame = self.declare_parameter('frame', 'base_link').value
        # Remove returns from the vehicle itself: x_min, x_max, y_min, y_max.
        self.body = self.declare_parameter('body', [-1.4, 4.1, -1.2, 1.2]).value
        slop = self.declare_parameter('slop', 0.06).value
        reliable = self.declare_parameter('reliable', False).value
        qos = 5 if reliable else qos_profile_sensor_data
        self.pub = self.create_publisher(PointCloud2, 'points', 5)
        subs = [message_filters.Subscriber(self, PointCloud2, x.topic, qos_profile=qos)
                for x in self.lidars]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, 10, slop)
        self.sync.registerCallback(self.on_clouds)
        self.get_logger().info('Waiting for ' + ', '.join(x.topic for x in self.lidars))

    def on_clouds(self, *msgs):
        start = stamp_seconds(msgs[0].header.stamp)
        pts, times = [], []
        for msg, lidar in zip(msgs, self.lidars):
            p, t = timed_points_from_msg(msg)
            pts.append(se3.apply(lidar.pose, p))
            offset = stamp_seconds(msg.header.stamp) - start
            times.append((np.zeros(len(p)) if t is None else t) + offset)
        pts, times = np.vstack(pts), np.concatenate(times)
        x0, x1, y0, y1 = self.body
        ok = ~((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1))
        if not ok.any():
            return
        first = float(times[ok].min())
        ns = msgs[0].header.stamp.sec * 10 ** 9 + msgs[0].header.stamp.nanosec + int(first * 1e9)
        stamp = TimeMsg(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)
        self.pub.publish(timed_cloud_msg(pts[ok], times[ok] - first,
                                         Header(stamp=stamp, frame_id=self.frame)))


def main():
    rclpy.init()
    try:
        rclpy.spin(RigNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
