"""Control: plan + odom -> control_command, once per odom message. Without a fresh plan it brakes.

The commands go to the simulator. To use them on a real car, a driver node would have to subscribe to
control_command; this package has none on purpose.
"""
import time

import numpy as np
from ad_msgs.msg import Control, Plan
from nav_msgs.msg import Odometry
from rclpy.node import Node

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..evaluate import load_config
from ..geometry import Path, WHEELBASE
from ..modules.control import tracking_error
from ..pipeline import DEFAULT_STACK
from ..registry import build, load_plugins
from .debug import Monitor
from .frames import LATEST_ONLY, EgoTrack, points_array, run


class ControlNode(Node):

    def __init__(self):
        super().__init__('control')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        load_plugins(cfg.get('plugins'))
        stack = {**DEFAULT_STACK, **(cfg.get('stack') or {})}
        self.lateral = build('lateral', stack['lateral'])
        self.longitudinal = build('longitudinal', stack['longitudinal'])
        self.timeout = self.declare_parameter('timeout', 0.5).value      # without a plan: brake
        self.brake = self.declare_parameter('emergency_deceleration', 4.0).value
        self.ego, self.plan, self.path, self.last, self.arrived = EgoTrack(), None, None, None, 0.0
        self.monitor = Monitor(self, 'waiting for odom and plan')
        self.pub = self.create_publisher(Control, 'control_command', 5)
        self.create_subscription(Plan, 'plan', self.on_plan, LATEST_ONLY)
        self.create_subscription(Odometry, 'odom', self.on_odom, LATEST_ONLY)

    def on_plan(self, msg):
        if len(msg.path) > 2:
            self.plan, self.path = msg, Path(points_array(msg.path))
            self.arrived = time.monotonic()

    def on_odom(self, msg):
        before = self.ego.time
        self.ego.add(msg)
        if self.plan is None:
            return
        ego, dt = self.ego.state, 0.1 if before is None else self.ego.time - before
        dt = dt if 0.001 < dt < 0.5 else 0.1
        steer = self.lateral.steer(ego, self.path, dt)
        lost = time.monotonic() - self.arrived > self.timeout
        if lost or self.plan.stop:
            acceleration = -self.brake if ego.v > 0.05 else 0.0
            self.get_logger().error('Braking: ' + ('no new plan' if lost else self.plan.reason),
                                    throttle_duration_sec=2)
        else:
            acceleration = self.longitudinal.accel(ego, self.plan.acceleration, self.plan.speed, dt)
        if not np.isfinite([steer, acceleration]).all():
            steer, acceleration = 0.0, -self.brake
        self.pub.publish(Control(header=msg.header, steering_angle=float(steer),
                                 acceleration=float(acceleration)))
        _, lateral, heading, _ = tracking_error(ego, self.path)
        # What the car does now; with a recording this is what the human driver did.
        turning = np.degrees(np.arctan(WHEELBASE * self.ego.yaw_rate / max(ego.v, 1.0)))
        self.monitor.plot(speed=ego.v, accel_command=acceleration, steer_command_deg=np.degrees(steer),
                          steer_from_motion_deg=turning, lateral_error=lateral,
                          heading_error_deg=np.degrees(heading))
        self.monitor.add(braking=float(lost or self.plan.stop))


def main():
    run(ControlNode)


if __name__ == '__main__':
    main()
