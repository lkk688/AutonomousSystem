"""Plays a KITTI raw drive as live sensors: LiDAR, colour camera, calibration and TF."""
import io
import os
import re
import zipfile

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

from .. import se3
from ..datasets import KittiRaw
from .convert import fill_transform


def camera_calibration(path):
    """Return (P [3, 4], LiDAR -> rectified camera [4, 4]) from a KITTI raw calibration zip."""
    with zipfile.ZipFile(path) as z:
        def rows(name):
            txt = z.read(next(n for n in z.namelist() if n.endswith(name))).decode()
            return {k: np.array(v.split(), float)
                    for k, v in re.findall(r'^(\w+): ([-+.\deE ]+)$', txt, re.M)}
        cam, velo = rows('calib_cam_to_cam.txt'), rows('calib_velo_to_cam.txt')
    rect = se3.make(cam['R_rect_00'].reshape(3, 3), np.zeros(3))
    return cam['P_rect_02'].reshape(3, 4), rect @ se3.make(velo['R'].reshape(3, 3), velo['T'])


class KittiPlayer(Node):

    def __init__(self):
        super().__init__('kitti_player')
        drive = self.declare_parameter('drive', '2011_09_26_drive_0009').value
        root = os.environ.get('KITTI_ROOT', '~/kitti')
        root = os.path.expanduser(self.declare_parameter('root', root).value)
        rate = self.declare_parameter('rate', 10.0).value
        self.loop = self.declare_parameter('loop', True).value
        self.data, self.i = KittiRaw(drive, root), 0
        names = self.data.zip.namelist()
        self.images = {os.path.basename(n)[:10]: n for n in names
                       if '/image_02/data/' in n and n.endswith('.png')}
        self.cloud_pub = self.create_publisher(PointCloud2, 'points', 5)
        if self.images:
            P, T = camera_calibration(os.path.join(root, f'{drive[:10]}_calib.zip'))
            # Put the offset of camera 2 into TF, so that camera_info is a plain pinhole camera.
            shift = se3.make(np.eye(3), np.linalg.solve(P[:, :3], P[:, 3]))
            self.K = P[:, :3]
            tf = TransformStamped(child_frame_id='camera')
            tf.header.frame_id, tf.header.stamp = 'velodyne', self.get_clock().now().to_msg()
            fill_transform(tf.transform, se3.inv(shift @ T))
            self.static_tf = StaticTransformBroadcaster(self)
            self.static_tf.sendTransform(tf)
            self.image_pub = self.create_publisher(Image, 'image', 5)
            self.info_pub = self.create_publisher(CameraInfo, 'camera_info', 5)
        else:
            self.get_logger().warning('This zip has no images: publishing the LiDAR only')
        self.create_timer(1.0 / rate, self.tick)

    def tick(self):
        if self.i >= len(self.data):
            if not self.loop:
                raise SystemExit
            self.i = 0
        name = self.data.scans[self.i]
        self.i += 1
        stamp = self.get_clock().now().to_msg()
        pts = np.frombuffer(self.data.zip.read(name), np.float32).reshape(-1, 4)
        fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                  for k, n in enumerate(('x', 'y', 'z', 'intensity'))]
        self.cloud_pub.publish(point_cloud2.create_cloud(
            Header(stamp=stamp, frame_id='velodyne'), fields, pts))
        png = self.images.get(os.path.basename(name)[:10])
        if png:
            raw = np.frombuffer(io.BytesIO(self.data.zip.read(png)).getbuffer(), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            header = Header(stamp=stamp, frame_id='camera')
            h, w = img.shape[:2]
            self.image_pub.publish(Image(header=header, height=h, width=w, encoding='bgr8',
                                         step=3 * w, data=img.tobytes()))
            info = CameraInfo(header=header, height=h, width=w, distortion_model='plumb_bob')
            info.d, info.k = [0.0] * 5, self.K.ravel().tolist()
            info.r = np.eye(3).ravel().tolist()
            info.p = np.c_[self.K, np.zeros(3)].ravel().tolist()
            self.info_pub.publish(info)


def main():
    rclpy.init()
    try:
        rclpy.spin(KittiPlayer())
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
