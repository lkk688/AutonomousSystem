"""Plays a nuScenes scene as live sensors: LiDAR, six JPEG cameras, calibration, odometry and TF."""
import json
import os
import threading
import time
from array import array

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from ..modules.surround import CAMERAS
from ..nuscenes_data import _pose
from .convert import fill_pose, fill_transform


def load_scene(root, scene, version='v1.0-trainval'):
    """All LiDAR and camera records of one scene, in the order of their time."""
    def table(name):
        with open(os.path.join(root, version, name + '.json')) as f:
            return json.load(f)
    scenes = table('scene')
    chosen = next((s for s in scenes if s['name'] == scene), None)
    if chosen is None:
        chosen = scenes[int(scene)] if scene.isdigit() and int(scene) < len(scenes) else None
    if chosen is None:
        raise ValueError(f'No scene "{scene}"; the first ones are {[s["name"] for s in scenes[:10]]}')
    samples = {s['token'] for s in table('sample') if s['scene_token'] == chosen['token']}
    data = [d for d in table('sample_data') if d['sample_token'] in samples]
    calib = {c['token']: c for c in table('calibrated_sensor')}
    want = {d['ego_pose_token'] for d in data}
    poses = {p['token']: _pose(p) for p in table('ego_pose') if p['token'] in want}
    events = []
    for d in data:
        name = d['filename'].split('/')[1]
        if (name in CAMERAS or name == 'LIDAR_TOP') and os.path.exists(
                os.path.join(root, d['filename'])):
            events.append({'time': d['timestamp'] * 1000, 'name': name, 'file': d['filename'],
                           'pose': poses[d['ego_pose_token']], 'size': (d['height'], d['width']),
                           'calib': calib[d['calibrated_sensor_token']]})
    return chosen['name'], sorted(events, key=lambda e: e['time'])


class NuScenesPlayer(Node):

    def __init__(self):
        super().__init__('nuscenes_player')
        root = os.environ.get('NUSCENES_ROOT', '~/nuscenes')
        self.root = os.path.expanduser(self.declare_parameter('root', root).value)
        scene = str(self.declare_parameter('scene', '0').value)
        self.rate = self.declare_parameter('rate', 1.0).value
        self.loop = self.declare_parameter('loop', True).value
        # Keep the recorded time stamps, to compare results with the annotations.
        self.original = self.declare_parameter('original_time', False).value
        self.jpeg = self.declare_parameter('compressed', True).value   # false: raw images
        version = self.declare_parameter('version', 'v1.0-trainval').value
        name, self.events = load_scene(self.root, scene, version)
        self.cloud_pub = self.create_publisher(PointCloud2, 'points', 5)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 100)
        self.image_pub, self.info_pub = {}, {}
        for c in CAMERAS:
            self.image_pub[c] = (
                self.create_publisher(CompressedImage, f'{c.lower()}/compressed', 5) if self.jpeg
                else self.create_publisher(Image, f'{c.lower()}/image', 5))
            self.info_pub[c] = self.create_publisher(CameraInfo, f'{c.lower()}/camera_info', 5)
        self.tf, self.static_tf = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        fixed, seen = [], set()
        for e in self.events:
            if e['name'] not in seen:
                seen.add(e['name'])
                tf = TransformStamped(child_frame_id=e['name'].lower())
                tf.header.frame_id = 'base_link'
                fill_transform(tf.transform, _pose(e['calib']))
                fixed.append(tf)
        self.static_tf.sendTransform(fixed)
        count = {n: sum(e['name'] == n for e in self.events) for n in sorted(seen)}
        self.get_logger().info(f'{name}: {count}')
        threading.Thread(target=self.play, daemon=True).start()

    def play(self):
        first = self.events[0]['time']
        while rclpy.ok():
            start, base = time.monotonic(), self.get_clock().now().nanoseconds
            for e in self.events:
                body = self.load(e)                        # read ahead of the due time
                due = (e['time'] - first) / self.rate
                wait = start + due * 1e-9 - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                if not rclpy.ok():
                    return
                ns = e['time'] if self.original else base + int(due)
                self.publish(e, body, TimeMsg(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9))
            if not self.loop:
                break
            time.sleep(0.5)
        self.get_logger().info('End of the scene')
        rclpy.try_shutdown()

    def load(self, e):
        with open(os.path.join(self.root, e['file']), 'rb') as f:
            body = f.read()
        if self.jpeg or e['name'] == 'LIDAR_TOP':
            return body
        import cv2
        image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        return array('B', cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes())   # fast to publish

    def publish(self, e, body, stamp):
        odom = Odometry(child_frame_id='base_link')
        odom.header = Header(stamp=stamp, frame_id='odom')
        fill_pose(odom.pose.pose, e['pose'])
        self.odom_pub.publish(odom)
        tf = TransformStamped(header=odom.header, child_frame_id='base_link')
        fill_transform(tf.transform, e['pose'])
        self.tf.sendTransform(tf)
        name, header = e['name'], Header(stamp=stamp, frame_id=e['name'].lower())
        if name == 'LIDAR_TOP':
            fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                      for k, n in enumerate(('x', 'y', 'z', 'intensity', 'ring'))]
            pts = np.frombuffer(body, np.float32).reshape(-1, 5)
            self.cloud_pub.publish(point_cloud2.create_cloud(header, fields, pts))
            return
        K = np.array(e['calib']['camera_intrinsic'])
        info = CameraInfo(header=header, height=e['size'][0], width=e['size'][1],
                          distortion_model='plumb_bob')
        info.d, info.k, info.r = [0.0] * 5, K.ravel().tolist(), np.eye(3).ravel().tolist()
        info.p = np.c_[K, np.zeros(3)].ravel().tolist()
        self.info_pub[name].publish(info)
        if self.jpeg:
            msg = CompressedImage(header=header, format='jpeg', data=body)
        else:
            h, w = e['size']
            msg = Image(header=header, height=h, width=w, encoding='rgb8', step=3 * w)
            msg.data = body
        self.image_pub[name].publish(msg)


def main():
    rclpy.init()
    try:
        rclpy.spin(NuScenesPlayer())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
