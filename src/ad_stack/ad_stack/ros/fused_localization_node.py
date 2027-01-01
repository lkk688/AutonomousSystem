"""Live localization from IMU, wheel speed, GNSS and LiDAR (ad_stack/fusion.py).

In:  imu (sensor_msgs/Imu), wheel_speed (TwistWithCovarianceStamped, linear.x), gnss (NavSatFix), points (PointCloud2
     with a time per point, best from rig_node), initialpose. All are optional except the IMU.
Out: odom (in the frame map), the transforms map -> odom -> base_link, path, map, scan_in_map, gnss_path.
"""
import os
import threading
import traceback

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped, TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, NavSatFix, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from .. import se3
from ..evaluate import load_config_file
from ..fusion import Localizer
from ..geodesy import LocalFrame
from ..registry import load_plugins
from .convert import fill_pose, fill_transform, pose_matrix, stamp_seconds, tf_broadcaster, timed_points_from_msg
from .debug import Monitor
from .frames import Mounts, run

WAITING = 'waiting for IMU, and then for a start: initialpose, or drive 3 m with GNSS'


class FusedLocalizationNode(Node):

    def __init__(self):
        super().__init__('fused_localization')
        cfg = load_config_file(self.declare_parameter('config', 'fusion_live.yaml').value)
        load_plugins(cfg.get('plugins'))
        prior = self.declare_parameter('map', '').value
        self.loc = Localizer(cfg.get('fusion'), np.load(os.path.expanduser(prior))[:, :3] if prior else None)
        self.earth = LocalFrame(*cfg['origin']) if cfg.get('origin') else None
        if prior and not self.earth and self.loc.cfg['gnss']['use']:
            self.get_logger().warning('A prior map but no "origin" in the config: GNSS is not used')
        self.prior = bool(prior)
        reliable = self.declare_parameter('reliable', False).value
        self.period = 1.0 / self.declare_parameter('rate', 50.0).value
        self.sent, self.warned, self.ways = 0.0, False, {'path': [], 'gnss_path': []}
        self.tf, self.monitor = tf_broadcaster(self), Monitor(self, WAITING)
        self.mounts = Mounts(self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.scan_pub = self.create_publisher(PointCloud2, 'scan_in_map', 2)
        self.map_pub = self.create_publisher(PointCloud2, 'map', latched)
        self.way_pubs = {k: self.create_publisher(PathMsg, k, 2) for k in self.ways}
        sensor = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Imu, 'imu', self.on_imu, sensor)
        self.create_subscription(TwistWithCovarianceStamped, 'wheel_speed', self.on_wheels, sensor)
        self.create_subscription(NavSatFix, 'gnss', self.on_gnss, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, 'initialpose', self.on_start, 5)
        if self.loc.lidar:
            self.sweep, self.wake = None, threading.Condition()
            self.create_subscription(PointCloud2, 'points', self.on_points, QoSProfile(
                depth=2, reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT))
            threading.Thread(target=self.work, daemon=True).start()
        self.create_timer(1.0, self.publish_ways)
        if prior:
            self.publish_map()                                  # it does not change
        else:
            self.create_timer(5.0, self.publish_map)
        self.get_logger().info(f'{WAITING}; LiDAR {"on" if self.loc.lidar else "off"}, '
                               f'prior map {os.path.basename(prior) if prior else "none"}')

    def on_imu(self, msg):
        t, w, a = stamp_seconds(msg.header.stamp), msg.angular_velocity, msg.linear_acceleration
        self.loc.add_imu(t, [w.x, w.y, w.z], [a.x, a.y, a.z])
        if 0 <= t - self.sent < self.period * 0.9:
            return
        with self.loc.lock:                                     # one state, not parts of two
            if not self.loc.filter.ready or self.loc.correction is None:
                return
            step, fix = self.loc.filter.latest, self.loc.correction
            if step.t != t:
                return
            pose, x, cov = step.x.pose, step.x, step.cov
        self.sent = t
        place = fix @ pose
        odom = Odometry(header=Header(stamp=msg.header.stamp, frame_id='map'), child_frame_id='base_link')
        fill_pose(odom.pose.pose, place)
        v = x.R.T @ x.v
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = float(v[0]), float(v[1])
        odom.twist.twist.angular.z = float(step.gyro[2] - x.bg[2])
        order = [0, 1, 2, 6, 7, 8]
        odom.pose.covariance = cov[np.ix_(order, order)].ravel().tolist()
        self.odom_pub.publish(odom)
        tfs = []
        for parent, child, T in (('map', 'odom', fix), ('odom', 'base_link', pose)):
            tfs.append(TransformStamped(header=Header(stamp=msg.header.stamp, frame_id=parent), child_frame_id=child))
            fill_transform(tfs[-1].transform, T)
        self.tf.sendTransform(tfs)
        self.remember('path', place[:3, 3])
        now = self.get_clock().now().nanoseconds * 1e-9
        lidar = self.loc.lidar
        self.monitor.add(delay_ms=(now - t) * 1e3, speed=v[0], gyro_offset_deg_s=np.degrees(x.bg[2]),
                         rejected=self.loc.rejected,
                         **({'lidar_ms': lidar.ms, 'lidar_fit': lidar.fitness} if lidar else {}))

    def on_wheels(self, msg):
        self.loc.add_speed(stamp_seconds(msg.header.stamp), msg.twist.twist.linear.x)

    def on_gnss(self, msg):
        if msg.status.status < 0 or not np.isfinite([msg.latitude, msg.longitude, msg.altitude]).all():
            return
        if self.earth is None:
            if self.prior:
                return
            self.earth = LocalFrame(msg.latitude, msg.longitude, msg.altitude)
            self.get_logger().info(f'Origin of the map: {msg.latitude:.7f}, {msg.longitude:.7f}, {msg.altitude:.2f}')
        p = self.earth.to_local(msg.latitude, msg.longitude, msg.altitude)
        var = np.array(msg.position_covariance)[[0, 4, 8]]
        sigma = np.sqrt(var) if msg.position_covariance_type and (var > 0).all() else None
        self.loc.add_position(stamp_seconds(msg.header.stamp), p, sigma)
        self.remember('gnss_path', p)

    def on_start(self, msg):
        """A first pose, for example from RViz (2D Pose Estimate), which gives neither height nor tilt."""
        T, t = pose_matrix(msg.pose.pose), stamp_seconds(msg.header.stamp)
        with self.loc.lock:
            if not self.loc.local and self.loc.starter.calm:
                T[:3, :3] = self.loc.starter.level(float(np.arctan2(T[1, 0], T[0, 0])))
            newest = self.loc.filter.latest.t if self.loc.filter.ready else t
            self.loc.start(newest if abs(newest - t) < 1.0 else t, T, (1.0, 5.0))
        self.get_logger().info(f'Started at x {T[0, 3]:.1f}, y {T[1, 3]:.1f}')

    def on_points(self, msg):
        with self.wake:
            self.sweep = msg                                    # only the newest counts
            self.wake.notify()

    def work(self):
        try:
            self.match()
        except Exception:
            if self.context.ok():                               # not only because the node is stopping
                self.get_logger().fatal(traceback.format_exc())
                os._exit(1)

    def match(self):
        while True:
            with self.wake:
                self.wake.wait_for(lambda: self.sweep is not None)
                msg, self.sweep = self.sweep, None
            pts, t = timed_points_from_msg(msg)
            if len(pts) < 100:
                continue
            if t is None:
                t = np.zeros(len(pts))
                if not self.warned:
                    self.get_logger().warning('The cloud has no time per point: errors grow with the speed')
                    self.warned = True
            if msg.header.frame_id not in ('base_link', ''):
                mount = self.mounts.get(msg.header.frame_id)
                if mount is None:
                    self.get_logger().warning(f'No transform from {msg.header.frame_id} to base_link',
                                              throttle_duration_sec=5.0)
                    continue
                pts = se3.apply(mount, pts)
            start = stamp_seconds(msg.header.stamp)
            if self.loc.add_sweep(pts, start + t) and self.scan_pub.get_subscription_count():
                pose = self.loc.at(start + float(t.min() + t.max()) / 2)
                if pose is not None:
                    self.scan_pub.publish(point_cloud2.create_cloud_xyz32(
                        Header(stamp=msg.header.stamp, frame_id='map'), se3.apply(pose, pts[::3]).astype(np.float32)))

    def remember(self, name, p):
        way = self.ways[name]
        if not way or np.linalg.norm(p - way[-1]) > 0.5:
            way.append(np.array(p))
            del way[:-5000]

    def publish_ways(self):
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id='map')
        for name, way in self.ways.items():
            if self.way_pubs[name].get_subscription_count():
                self.way_pubs[name].publish(PathMsg(header=header, poses=[PoseStamped(
                    header=header, pose=fill_pose(PoseStamped().pose, se3.make(np.eye(3), p))) for p in way]))

    def publish_map(self):
        lidar, fix = self.loc.lidar, self.loc.correction
        if lidar is None or not len(lidar.map.pts) or fix is None:
            return
        self.map_pub.publish(point_cloud2.create_cloud_xyz32(
            Header(stamp=Time().to_msg(), frame_id='map'), se3.apply(fix, lidar.map.pts[:, :3]).astype(np.float32)))


def main():
    run(FusedLocalizationNode)


if __name__ == '__main__':
    main()
