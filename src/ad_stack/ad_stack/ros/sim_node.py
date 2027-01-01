"""The built-in simulator as a node: publishes sensors and a route, obeys control_command.

With a map it also publishes the traffic lights, and it accepts a new route from routing_node. Then it goes
on after the goal is reached, until the next goal. With camera:=true it shows the lights to a front camera
instead, and traffic_light_node has to read them.

Unlike closed_loop_node, which computes everything in one step, the other nodes run on their own here. Their
delays are real, and a node may fail. Without commands for 0.5 s the simulated car brakes by itself.
"""
import time

import numpy as np
from ad_msgs.msg import Control, EgoSensors, Route as RouteMsg, TrafficLight, TrafficLights
from geometry_msgs.msg import Point, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import MarkerArray

from ..evaluate import DT, load_config
from ..geometry import LIDAR_HEIGHT, ego_box
from ..road_map import Route
from ..sim_camera import HEIGHT, MOUNT, WIDTH, K, camera_image
from ..simulator import Simulator
from .convert import fill_transform, image_msg, marker_msg, quaternion
from .debug import Monitor
from .frames import LATCHED, NEWEST, EgoTrack, points_msg, run
from .routing_node import route_msg


class SimNode(Node):

    def __init__(self):
        super().__init__('simulator')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        name = self.declare_parameter('scenario', '').value or next(iter(cfg['scenarios']))
        if name not in cfg['scenarios']:
            raise ValueError(f'Unknown scenario "{name}". Available: {list(cfg["scenarios"])}')
        self.name, self.scenario = name, cfg['scenarios'][name]
        self.seed = self.declare_parameter('seed', 0).value
        self.loop = self.declare_parameter('loop', True).value
        self.monitor, self.estimate = Monitor(self, 'waiting for the other nodes'), EgoTrack()
        self.cloud_pub = self.create_publisher(PointCloud2, 'points', 5)
        self.sensor_pub = self.create_publisher(EgoSensors, 'ego_sensors', 5)
        self.truth_pub = self.create_publisher(Odometry, 'truth/odom', 5)
        self.truth_markers = self.create_publisher(MarkerArray, 'truth_markers', 5)
        self.ego_pub = self.create_publisher(MarkerArray, 'ego_marker', 5)
        self.route_pub = self.create_publisher(RouteMsg, 'route', LATCHED)
        self.light_pub = self.create_publisher(TrafficLights, 'traffic_lights', 5)
        self.start_pub = self.create_publisher(PoseWithCovarianceStamped, 'initialpose', LATCHED)
        self.create_subscription(Control, 'control_command', self.on_command, NEWEST)
        self.create_subscription(Odometry, 'odom', self.estimate.add, NEWEST)
        self.create_subscription(RouteMsg, 'route', self.on_route, LATCHED)
        self.camera = self.declare_parameter('camera', False).value
        if self.camera:
            if 'map' not in self.scenario:
                raise ValueError('camera:=true needs a config with a map, such as town.yaml')
            self.image_pub = self.create_publisher(Image, 'camera/image', 2)
            self.info_pub = self.create_publisher(CameraInfo, 'camera/camera_info', 2)
        self.static_tf = StaticTransformBroadcaster(self)
        mount = TransformStamped(child_frame_id='lidar')
        mount.header.stamp, mount.header.frame_id = self.get_clock().now().to_msg(), 'base_link'
        mount.transform.translation.z = LIDAR_HEIGHT
        camera = TransformStamped(header=mount.header, child_frame_id='camera')
        fill_transform(camera.transform, MOUNT)
        self.static_tf.sendTransform([mount, camera])
        self.restart()
        self.create_timer(DT, self.tick)

    def restart(self):
        self.sim, self.running = Simulator(self.scenario, self.seed), False
        self.begin = time.monotonic() + 0.5                # the others forget the previous run first
        self.command, self.heard, self.lost, self.stamp = None, None, 0, None
        self.log = {'gap': [], 'loc': [], 'acc': [], 'lat_acc': [], 'delay': []}
        world, ego = self.world(), self.sim.ego
        start = PoseWithCovarianceStamped(header=world)
        start.pose.pose.position.x, start.pose.pose.position.y = float(ego.x), float(ego.y)
        start.pose.pose.orientation = quaternion(ego.yaw)
        self.start_pub.publish(start)
        speed, self.free = float(self.sim.target_speed), False           # free: goals come from outside
        self.sent = route_msg(self.sim.route, world, speed) if self.sim.map else RouteMsg(
            header=world, speed_limit=speed, points=points_msg(self.sim.ref.xy))
        self.route_pub.publish(self.sent)

    def on_route(self, msg):
        if self.sim.map and (msg.lanes, msg.goal) != (self.sent.lanes, self.sent.goal):
            self.sent, self.free = msg, True
            self.sim.set_route(Route(self.sim.map, msg.lanes, msg.goal))

    def world(self):
        return Header(stamp=self.get_clock().now().to_msg(), frame_id='map')

    def on_command(self, msg):
        self.command, self.heard = msg, time.monotonic()

    def ready(self):
        return (time.monotonic() > self.begin and self.count_publishers('control_command')
                and self.count_publishers('plan') and self.count_publishers('tracks')
                and self.count_publishers('objects') and self.cloud_pub.get_subscription_count()
                and self.sensor_pub.get_subscription_count()
                and (not self.camera or self.image_pub.get_subscription_count()))

    def drive(self):
        """What the car does with the last command."""
        if self.heard is None:                             # the other nodes have just started: coast
            return (0.0, 0.0) if self.sim.t < 1.0 else (-6.0, 0.0)
        silent = time.monotonic() - self.heard > 0.5
        self.lost += silent
        if silent:
            self.get_logger().error('No control commands: the car brakes', throttle_duration_sec=2)
        return (-6.0 if silent else self.command.acceleration), self.command.steering_angle

    def elapsed(self, stamp):
        """Seconds since the last step. The other nodes go by the time stamps, so a step has to be as long as it
        really took, also on a slow computer. Only after a long break the world has stood still."""
        last, self.stamp = self.stamp, stamp
        if last is None:
            return DT
        return float(np.clip(stamp.sec - last.sec + (stamp.nanosec - last.nanosec) * 1e-9, 0.01, 1.0))

    def tick(self):
        sim, world = self.sim, self.world()
        if not self.running:
            self.running = bool(self.ready())
            if not self.running:
                return
        else:
            sim.step(*self.drive(), self.elapsed(world.stamp))
            self.record()
            hit, goal = sim.min_gap() <= 0, sim.arrived()
            if hit or not self.free and (goal or sim.t > sim.duration):
                self.finish('COLLISION' if hit else 'goal' if goal else 'timeout')
                return
        ego, m = sim.ego, sim.measurements()
        sensors = EgoSensors(header=Header(stamp=world.stamp, frame_id='base_link'), speed=float(m['v']),
                             yaw_rate=float(m['yaw_rate']), has_position=m['gnss'] is not None)
        if sensors.has_position:
            sensors.position = Point(x=float(m['gnss'][0]), y=float(m['gnss'][1]))
        truth = Odometry(header=world, child_frame_id='base_link')
        truth.pose.pose.position.x, truth.pose.pose.position.y = float(ego.x), float(ego.y)
        truth.pose.pose.orientation = quaternion(ego.yaw)
        truth.twist.twist.linear.x, truth.twist.twist.angular.z = float(ego.v), float(sim.yaw_rate)
        self.truth_pub.publish(truth)
        self.sensor_pub.publish(sensors)
        if self.camera:
            seen = Header(stamp=world.stamp, frame_id='camera')
            self.info_pub.publish(CameraInfo(header=seen, width=WIDTH, height=HEIGHT, k=K.ravel().tolist()))
            self.image_pub.publish(image_msg(camera_image(sim)[0], seen))
        elif sim.map:
            self.light_pub.publish(TrafficLights(header=world, lights=[
                TrafficLight(name=k, state=v) for k, v in sim.signals().items()]))
        self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(
            Header(stamp=world.stamp, frame_id='lidar'), sim.lidar().astype('float32')))
        self.truth_markers.publish(marker_msg(sim.boxes(), world, z=0.8, color=(1.0, 1.0, 1.0),
                                              alpha=0.25, ns='truth', notes=False))
        self.ego_pub.publish(marker_msg([ego_box(ego)], world, z=0.8, color=(0.2, 0.4, 1.0), ns='ego',
                                        notes=False))

    def record(self):
        sim, log, now = self.sim, self.log, self.get_clock().now().nanoseconds * 1e-9
        log['gap'].append(sim.min_gap())
        log['acc'].append(sim.accel)
        log['lat_acc'].append(abs(sim.ego.v * sim.yaw_rate))
        where = self.estimate.at(now)
        error = np.nan if where is None else np.hypot(where[0, 3] - sim.ego.x, where[1, 3] - sim.ego.y)
        if self.command is not None:
            stamp = self.command.header.stamp
            log['delay'].append(now - stamp.sec - stamp.nanosec * 1e-9)
        log['loc'].append(error)
        self.monitor.add(speed=sim.ego.v, lost_commands=self.lost)
        self.monitor.plot(localization_error=error, **(
            {'gap': log['gap'][-1]} if np.isfinite(log['gap'][-1]) else {}))

    def finish(self, result):
        log = self.log
        self.get_logger().info(
            f'RESULT {self.name} {result} time {self.sim.t:.1f} s, min gap {min(log["gap"]):.2f} m, '
            f'localization {np.sqrt(np.nanmean(np.square(log["loc"]))):.2f} m, hardest braking '
            f'{min(log["acc"]):.1f}, cornering {max(log["lat_acc"]):.1f} m/s^2, command age '
            f'{np.median(log["delay"] or [np.nan]) * 1e3:.0f} ms, without command {self.lost * DT:.1f} s'
            + (f', broken rules: {", ".join(self.sim.violations) or "none"}' if self.sim.map else ''))
        if not self.loop:
            raise SystemExit
        self.restart()


def main():
    run(SimNode)


if __name__ == '__main__':
    main()
