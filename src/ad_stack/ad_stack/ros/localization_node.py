"""Localization: ego_sensors -> odom and the transform to base_link. Starts at `initialpose`, which the
simulator sends and RViz can send too (2D Pose Estimate)."""
import numpy as np
from ad_msgs.msg import EgoSensors
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..evaluate import load_config
from ..geometry import State
from ..pipeline import DEFAULT_STACK
from ..registry import build, load_plugins
from .convert import pose_matrix, quaternion, stamp_seconds, tf_broadcaster
from .debug import Monitor
from .frames import LATCHED, NEWEST, EgoTrack, run


class LocalizationNode(Node):

    def __init__(self):
        super().__init__('localization')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        load_plugins(cfg.get('plugins'))
        self.method = build('localization', {**DEFAULT_STACK, **(cfg.get('stack') or {})}['localization'])
        self.last, self.frame, self.truth = None, None, EgoTrack()
        self.tf, self.monitor = tf_broadcaster(self), Monitor(self, 'waiting for initialpose')
        self.pub = self.create_publisher(Odometry, 'odom', 10)
        self.create_subscription(PoseWithCovarianceStamped, 'initialpose', self.on_start, LATCHED)
        self.create_subscription(EgoSensors, 'ego_sensors', self.on_sensors, NEWEST)
        # Only for the method ground_truth.
        self.create_subscription(Odometry, 'truth/odom', self.truth.add, NEWEST)

    def on_start(self, msg):
        T = pose_matrix(msg.pose.pose)
        self.method.reset(State(T[0, 3], T[1, 3], float(np.arctan2(T[1, 0], T[0, 0]))))
        self.frame, self.last = msg.header.frame_id or 'map', None

    def on_sensors(self, msg):
        if self.frame is None:
            return
        now = stamp_seconds(msg.header.stamp)
        dt = 0.1 if self.last is None else now - self.last
        self.last = now
        if not 0 < dt < 1.0:
            return
        state = self.method.step(dt, {
            'v': msg.speed, 'yaw_rate': msg.yaw_rate, 'truth': self.truth.state or State(),
            'gnss': (msg.position.x, msg.position.y) if msg.has_position else None})
        odom = Odometry(child_frame_id='base_link')
        odom.header.stamp, odom.header.frame_id = msg.header.stamp, self.frame
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(state.x), float(state.y)
        odom.pose.pose.orientation = quaternion(state.yaw)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = float(state.v), msg.yaw_rate
        self.pub.publish(odom)
        tf = TransformStamped(header=odom.header, child_frame_id='base_link')
        tf.transform.translation.x, tf.transform.translation.y = float(state.x), float(state.y)
        tf.transform.rotation = odom.pose.pose.orientation
        self.tf.sendTransform(tf)
        self.monitor.add(speed=state.v)


def main():
    run(LocalizationNode)


if __name__ == '__main__':
    main()
