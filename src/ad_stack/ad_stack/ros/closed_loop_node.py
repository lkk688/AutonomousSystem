"""Runs the built-in simulator with a YAML-configured stack and publishes it for RViz.

This node only drives the simulated vehicle. It publishes no actuation commands.
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from ..evaluate import DT, load_config
from ..geometry import LIDAR_HEIGHT, ego_box
from ..pipeline import Pipeline
from ..simulator import Simulator
from .convert import detections_msg, marker_msg, path_msg, quaternion


class ClosedLoopNode(Node):

    def __init__(self):
        super().__init__('closed_loop')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        name = self.declare_parameter('scenario', '').value or next(iter(cfg['scenarios']))
        if name not in cfg['scenarios']:
            raise ValueError(f'Unknown scenario "{name}". Available: {list(cfg["scenarios"])}')
        self.cfg, self.scenario = cfg, cfg['scenarios'][name]
        self.restart()

        self.cloud_pub = self.create_publisher(PointCloud2, 'points', 5)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.path_pub = self.create_publisher(PathMsg, 'planned_path', 10)
        self.det_pub = self.create_publisher(Detection3DArray, 'objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'objects_markers', 10)
        self.ego_pub = self.create_publisher(MarkerArray, 'ego_marker', 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(DT, self.tick)
        self.get_logger().info(f'Running "{name}" with {cfg.get("stack") or "the default stack"}')

    def restart(self):
        self.sim = Simulator(self.scenario)
        self.pipe = Pipeline(self.cfg.get('stack') or {}, self.sim.ref, self.sim.target_speed,
                             self.sim.ego, self.cfg.get('plugins') or ())

    def tick(self):
        sim = self.sim
        s, _ = sim.ref.project(sim.ego.x, sim.ego.y)
        if s > sim.ref.length - 10 or sim.t > sim.duration or sim.min_gap() <= 0:
            why = 'collision' if sim.min_gap() <= 0 else 'finished'
            self.get_logger().info(f'Run {why} at t={sim.t:.1f} s, restarting')
            self.restart()
            sim = self.sim

        points = sim.lidar()
        out = self.pipe.step(DT, sim.measurements(), points, sim.boxes())

        stamp = self.get_clock().now().to_msg()
        world = Header(stamp=stamp, frame_id='map')
        tf = TransformStamped(header=world, child_frame_id='lidar')
        tf.transform.translation.x, tf.transform.translation.y = float(sim.ego.x), float(sim.ego.y)
        tf.transform.translation.z = LIDAR_HEIGHT
        tf.transform.rotation = quaternion(sim.ego.yaw)
        self.tf.sendTransform(tf)
        self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(
            Header(stamp=stamp, frame_id='lidar'), points.astype('float32')))

        ego = out['ego']
        odom = Odometry(header=world, child_frame_id='base_link')
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(ego.x), float(ego.y)
        odom.pose.pose.orientation = quaternion(ego.yaw)
        odom.twist.twist.linear.x = float(ego.v)
        self.odom_pub.publish(odom)
        self.path_pub.publish(path_msg(out['path'], world))
        self.det_pub.publish(detections_msg(out['objects'], world, z=0.8))
        self.marker_pub.publish(marker_msg(out['objects'], world, z=0.8))
        self.ego_pub.publish(marker_msg([ego_box(sim.ego)], world, z=0.8, color=(0.2, 0.4, 1.0)))

        sim.step(out['accel'], out['steer'], DT)


def main():
    rclpy.init()
    try:
        rclpy.spin(ClosedLoopNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
