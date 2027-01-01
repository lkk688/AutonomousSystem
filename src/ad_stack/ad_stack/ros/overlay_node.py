"""Draws tracked 3D objects into the camera images: a quick check of calibration and timing.

Works with every node that publishes `objects`. With `cameras` (e.g. cam_front) it reads
<camera>/compressed or <camera>/image, and shows several cameras in rows of three; without, it reads
`image` and `camera_info`. Nothing is decoded while nobody looks at `objects_image`.
"""
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray

from ..draw import box_corners, draw_box
from .convert import COLORS, image_msg, pose_matrix, stamp_seconds, transform_matrix
from .detection_node import image_array


class OverlayNode(Node):

    def __init__(self):
        super().__init__('overlay')
        names = [c for c in self.declare_parameter('cameras', ['']).value if c]
        compressed = self.declare_parameter('compressed', bool(names)).value
        reliable = self.declare_parameter('reliable', True).value
        # Width of each camera in the picture.
        self.width = self.declare_parameter('width', 640 if len(names) > 1 else 1280).value
        self.max_age = self.declare_parameter('max_image_age', 0.15).value
        qos = QoSProfile(depth=3, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.images, self.infos = {c: deque(maxlen=12) for c in names or ['']}, {}
        kind = CompressedImage if compressed else Image
        for c in self.images:
            image = f'{c}/compressed' if compressed else f'{c}/image'
            self.create_subscription(kind, image if c else 'image',
                                     lambda m, c=c: self.images[c].append(m), qos)
            self.create_subscription(CameraInfo, f'{c}/camera_info' if c else 'camera_info',
                                     lambda m, c=c: self.infos.__setitem__(c, m), qos)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Image, 'objects_image', 2)
        self.create_subscription(Detection3DArray, 'objects', self.on_objects, 1)
        self.warned = False

    def on_objects(self, msg):
        if not self.pub.get_subscription_count():
            return
        tiles = [self.tile(c, msg) for c in self.images]
        known = [t for t in tiles if t is not None]
        if not known:
            return
        blank = np.zeros_like(known[0])
        tiles = [blank if t is None or t.shape != blank.shape else t for t in tiles]
        tiles += [blank] * (-len(tiles) % 3 if len(tiles) > 1 else 0)
        n = min(3, len(tiles))
        picture = np.vstack([np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)])
        self.pub.publish(image_msg(picture, Header(stamp=msg.header.stamp, frame_id='')))

    def tile(self, camera, msg):
        """The image of one camera closest in time to the objects, with the boxes."""
        now, info = stamp_seconds(msg.header.stamp), self.infos.get(camera)
        images = [(abs(stamp_seconds(m.header.stamp) - now), i, m)
                  for i, m in enumerate(list(self.images[camera]))]
        if not images or info is None or min(images)[0] > self.max_age:
            return None
        raw = min(images)[2]
        try:
            tf = self.tf.lookup_transform(raw.header.frame_id, msg.header.frame_id, Time())
        except TransformException as e:
            if not self.warned:
                self.warned = True
                self.get_logger().warning(f'No transform to the camera yet: {e}')
            return None
        if isinstance(raw, CompressedImage):
            image = cv2.imdecode(np.frombuffer(raw.data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            image = image[..., ::-1]
        else:
            image = image_array(raw)
        scale = self.width / info.width
        image = cv2.resize(image, (self.width, round(info.height * scale)),
                           interpolation=cv2.INTER_AREA)
        K, T = np.diag([scale, scale, 1]) @ np.array(info.k).reshape(3, 3), transform_matrix(tf.transform)
        for d in msg.detections:
            pose, size = pose_matrix(d.bbox.center), d.bbox.size
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            label = d.results[0].hypothesis.class_id if d.results else ''
            color = tuple(int(255 * c) for c in COLORS.get(label, (0.8, 0.8, 0.8)))
            name = ' '.join([label] * (label != 'unknown') + [f'#{d.id}'] * (d.id not in ('', '-1')))
            draw_box(image, box_corners(pose[:3, 3], (size.x, size.y, size.z), yaw), K, T, color, name)
        if camera:
            cv2.putText(image, camera, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return np.ascontiguousarray(image)


def main():
    rclpy.init()
    try:
        rclpy.spin(OverlayNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
