"""Publishes the sensors of a simulated drive in real time: imu, wheel_speed, gnss, points, and truth/odom."""
import queue
import threading
import time

import numpy as np
from geometry_msgs.msg import TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus, PointCloud2
from std_msgs.msg import Header

from ..evaluate import load_config_file
from ..geodesy import LocalFrame
from ..sensor_sim import SensorDrive
from .convert import fill_pose, timed_cloud_msg
from .frames import run


class SensorPlayer(Node):

    def __init__(self):
        super().__init__('sensor_player')
        cfg = load_config_file(self.declare_parameter('config', 'fusion_sim.yaml').value)
        name = self.declare_parameter('case', 'LiDAR, GNSS 0.05 m').value
        if name not in cfg['cases']:
            raise ValueError(f'Unknown case "{name}"; expected one of {sorted(cfg["cases"])}')
        case = cfg['cases'][name] or {}
        self.drive = SensorDrive(cfg['dataset'], {**(cfg.get('sensors') or {}), **(case.get('sensors') or {})})
        self.earth = LocalFrame(*cfg.get('origin', [37.0, -122.0, 0.0]))       # made up
        self.pubs = {'imu': self.create_publisher(Imu, 'imu', 100),
                     'wheels': self.create_publisher(TwistWithCovarianceStamped, 'wheel_speed', 50),
                     'gnss': self.create_publisher(NavSatFix, 'gnss', 10),
                     'lidar': self.create_publisher(PointCloud2, 'points', 5)}
        self.truth = self.create_publisher(Odometry, 'truth/odom', 10)
        # Ray casting takes time: a thread works ahead.
        self.ready = queue.Queue(600)
        threading.Thread(target=self.prepare, daemon=True).start()
        self.zero, self.next, self.done = None, None, False
        self.create_timer(0.004, self.tick)
        self.get_logger().info(f'Playing "{name}", {self.drive.end:.0f} s')

    def prepare(self):
        for event in self.drive:
            self.ready.put(event)
        self.ready.put(None)

    def stamp(self, t):
        return Time(nanoseconds=int((self.zero + t) * 1e9)).to_msg()

    def tick(self):
        if self.zero is None:
            if self.ready.qsize() < 300:
                return
            self.zero = time.time() + 0.1
        while not self.done:
            if self.next is None:
                try:
                    self.next = self.ready.get_nowait()
                except queue.Empty:
                    return
                if self.next is None:
                    self.done = True
                    self.get_logger().info('End of the drive')
                    return
            if self.zero + self.next[0] > time.time():
                return
            (_, kind, data), self.next = self.next, None
            self.pubs[kind].publish(getattr(self, kind)(*data))

    def imu(self, t, gyro, accel):
        msg = Imu(header=Header(stamp=self.stamp(t), frame_id='imu'))
        w, a = msg.angular_velocity, msg.linear_acceleration
        w.x, w.y, w.z = (float(v) for v in gyro)
        a.x, a.y, a.z = (float(v) for v in accel)
        msg.orientation_covariance[0] = -1.0                    # no orientation
        return msg

    def wheels(self, t, speed):
        true = Odometry(header=Header(stamp=self.stamp(t), frame_id='map'), child_frame_id='base_link')
        fill_pose(true.pose.pose, self.drive.true(t))
        true.twist.twist.linear.x = self.drive.true_speed(t)
        self.truth.publish(true)
        msg = TwistWithCovarianceStamped(header=Header(stamp=self.stamp(t), frame_id='base_link'))
        msg.twist.twist.linear.x = float(speed)
        return msg

    def gnss(self, t, position, sigma):
        msg = NavSatFix(header=Header(stamp=self.stamp(t), frame_id='gnss'))
        msg.latitude, msg.longitude, msg.altitude = (float(v) for v in self.earth.to_earth(*position))
        msg.status.status = NavSatStatus.STATUS_GBAS_FIX
        msg.position_covariance = (np.eye(3) * sigma ** 2).ravel().tolist()
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        return msg

    def lidar(self, times, pts):
        start = float(times.min())
        return timed_cloud_msg(pts, times - start, Header(stamp=self.stamp(start), frame_id='base_link'))


def main():
    run(SensorPlayer)


if __name__ == '__main__':
    main()
