"""Where the car and its sensors are, for nodes that combine data of different times."""
import numpy as np
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException

from .. import se3
from ..geometry import State
from ..surround_input import PoseBuffer
from .convert import pose_matrix, stamp_seconds, transform_matrix

# For data that is soon out of date: never wait until a lost message is sent again.
NEWEST = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
# For input of slow work: skip what came in the meantime instead of falling behind.
LATEST_ONLY = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
# For data that is sent once: nodes that start later get it too.
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class EgoTrack:
    """The recent motion of the car, from Odometry messages."""

    def __init__(self):
        self.poses, self.frame, self.time, self.state, self.yaw_rate = PoseBuffer(), None, None, None, 0.0

    def add(self, msg):
        pose, self.frame, self.time = pose_matrix(msg.pose.pose), msg.header.frame_id, stamp_seconds(
            msg.header.stamp)
        self.poses.add(self.time, pose)
        self.yaw_rate = msg.twist.twist.angular.z
        self.state = State(pose[0, 3], pose[1, 3], float(np.arctan2(pose[1, 0], pose[0, 0])),
                           msg.twist.twist.linear.x)

    def at(self, time, reach=0.3):
        """Pose [4, 4] at a time; up to `reach` seconds after the newest message it assumes constant
        speed and turning. None if unknown."""
        if self.time is None:
            return None
        ahead = time - self.time
        if ahead <= 0:
            return self.poses.at(time)
        if ahead > reach:
            return None
        turn, way = self.yaw_rate * ahead, self.state.v * ahead
        return self.poses.at(self.time) @ se3.from_rpy(
            way * np.cos(turn / 2), way * np.sin(turn / 2), 0, 0, 0, np.degrees(turn))


class Mounts:
    """Fixed poses of the sensors on the car, from /tf_static."""

    def __init__(self, node, base='base_link'):
        self.base, self.buffer, self.error = base, Buffer(), None
        node.create_subscription(TFMessage, '/tf_static', self._add, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _add(self, msg):
        for t in msg.transforms:
            self.buffer.set_transform_static(t, 'static')

    def get(self, frame):
        if frame == self.base:
            return np.eye(4)
        try:
            return transform_matrix(self.buffer.lookup_transform(self.base, frame, Time()).transform)
        except TransformException as e:
            self.error = str(e)
            return None


def points_msg(xy, z=0.0):
    return [Point(x=float(x), y=float(y), z=float(z)) for x, y in xy]


def points_array(points):
    return np.array([(p.x, p.y) for p in points]).reshape(-1, 2)


def run(node_class):
    """main() of a node."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    try:
        rclpy.spin(node_class())
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        rclpy.try_shutdown()
