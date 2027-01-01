"""Runs the built-in simulator with a YAML-configured stack and publishes it for RViz.

This node only drives the simulated vehicle. It publishes no actuation commands.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from ..draw import st_image
from ..evaluate import DT, load_config
from ..geometry import LIDAR_HEIGHT, ego_box
from ..modules.control import tracking_error
from ..pipeline import Pipeline
from ..simulator import Simulator
from .convert import (detections_msg, image_msg, marker_msg, path_msg, planner_markers, quaternion,
                      strip, tf_broadcaster)
from .debug import Monitor


LANE = 3.5                                                 # width of the lanes in the picture


class ClosedLoopNode(Node):

    def __init__(self):
        super().__init__('closed_loop')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        name = self.declare_parameter('scenario', '').value or next(iter(cfg['scenarios']))
        if name not in cfg['scenarios']:
            raise ValueError(f'Unknown scenario "{name}". Available: {list(cfg["scenarios"])}')
        self.cfg, self.scenario = cfg, cfg['scenarios'][name]
        self.monitor = Monitor(self)
        self.restart()

        self.cloud_pub = self.create_publisher(PointCloud2, 'points', 5)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.path_pub = self.create_publisher(PathMsg, 'planned_path', 10)
        self.det_pub = self.create_publisher(Detection3DArray, 'objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'objects_markers', 10)
        self.ego_pub = self.create_publisher(MarkerArray, 'ego_marker', 10)
        self.truth_pub = self.create_publisher(MarkerArray, 'truth_markers', 10)
        self.road_pub = self.create_publisher(MarkerArray, 'road_markers', 10)
        self.planner_pub = self.create_publisher(MarkerArray, 'planner_markers', 10)
        self.graph_pub = self.create_publisher(Image, 'st_graph', 2)
        self.tf = tf_broadcaster(self)
        self.create_timer(DT, self.tick)
        self.get_logger().info(f'Running "{name}" with {cfg.get("stack") or "the default stack"}')

    def restart(self):
        self.sim = Simulator(self.scenario)
        self.pipe = Pipeline(self.cfg.get('stack') or {}, self.sim.ref, self.sim.target_speed,
                             self.sim.ego, self.cfg.get('plugins') or ())
        if hasattr(self.pipe.speed_planner, 'keep_graph'):
            self.pipe.speed_planner.keep_graph = True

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
        tf = TransformStamped(header=world, child_frame_id='base_link')
        tf.transform.translation.x, tf.transform.translation.y = float(sim.ego.x), float(sim.ego.y)
        tf.transform.rotation = quaternion(sim.ego.yaw)
        mount = TransformStamped(header=Header(stamp=stamp, frame_id='base_link'),
                                 child_frame_id='lidar')
        mount.transform.translation.z = LIDAR_HEIGHT
        self.tf.sendTransform([tf, mount])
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
        self.ego_pub.publish(marker_msg([ego_box(sim.ego)], world, z=0.8, color=(0.2, 0.4, 1.0),
                                        ns='ego', notes=False))
        self.show_decision(out, world)

        sim.step(out['accel'], out['steer'], DT)


    def show_decision(self, out, world):
        """Everything that explains the behaviour, rather than the behaviour itself."""
        sim, pipe, ego = self.sim, self.pipe, out['ego']
        self.truth_pub.publish(marker_msg(sim.boxes(), world, z=0.8, color=(1.0, 1.0, 1.0), alpha=0.25,
                                          ns='truth', notes=False))
        s = np.arange(0, sim.ref.length, 2.0)
        self.road_pub.publish(MarkerArray(markers=[
            strip(world, 'road', i, sim.ref.to_xy(s, np.full(len(s), d)), (0.75, 0.75, 0.75), 0.12,
                  dashed=d == LANE / 2) for i, d in enumerate((-LANE / 2, LANE / 2, 1.5 * LANE))]))
        path_planner = pipe.path_planner
        self.planner_pub.publish(planner_markers(
            getattr(path_planner, 'candidates', ()), getattr(path_planner, 'last', None),
            out['objects'], world))
        graph = getattr(pipe.speed_planner, 'graph', None)
        if graph is not None and self.graph_pub.get_subscription_count():
            self.graph_pub.publish(image_msg(st_image(graph, ego.v), world))
        _, lateral, heading, _ = tracking_error(sim.ego, out['path'])
        gap = sim.min_gap()
        self.monitor.plot(
            speed=sim.ego.v, speed_setpoint=out['speed'], accel_command=out['accel'], accel=sim.accel,
            steer_command_deg=np.degrees(out['steer']), steer_deg=np.degrees(sim.steer),
            lateral_error=lateral, heading_error_deg=np.degrees(heading),
            localization_error=np.hypot(ego.x - sim.ego.x, ego.y - sim.ego.y),
            **({'gap': gap} if np.isfinite(gap) else {}),
            **{f'ms/{stage}': ms[-1] for stage, ms in pipe.runtime.items()})
        self.monitor.add(compute_ms=sum(ms[-1] for ms in pipe.runtime.values()),
                         objects=len(out['objects']))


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
