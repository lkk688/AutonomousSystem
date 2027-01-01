"""Traffic lights from a front camera: image + camera_info + odom -> traffic_lights.

Where the lights hang comes from the map in the config (see road_map.py) or, with lights_from:=nuscenes, from the
nuScenes map expansion. Without a map, the lights are found and drawn in lights_image, but they have no
name, so nothing is published for the planner.
"""
import os

import cv2
import numpy as np
from ad_msgs.msg import TrafficLight, TrafficLights
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..evaluate import load_config, load_config_file
from ..registry import build, load_plugins
from ..se3 import inv
from .convert import image_msg, stamp_seconds
from .debug import Monitor
from .detection_node import image_array
from .frames import NEWEST, EgoTrack, Mounts, run

COLORS = {'red': (255, 60, 50), 'yellow': (255, 210, 0), 'green': (60, 255, 120), 'unknown': (190, 190, 190)}


def draw(image, readings, states):
    """The image with a frame around each light; thin and grey: where the map expects it."""
    out = np.ascontiguousarray(image).copy()
    k = max(1, round(out.shape[1] / 900))
    for r in readings:
        if r.expected is not None:
            a = np.round(r.expected).astype(int).tolist()
            cv2.rectangle(out, a[:2], a[2:], (150, 150, 150), 1)
        a = np.round(r.box).astype(int).tolist()
        cv2.rectangle(out, a[:2], a[2:], COLORS[r.state], k, cv2.LINE_AA)
        cv2.putText(out, f'{r.state} {r.score:.0%}', (a[0], a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k,
                    COLORS[r.state], k, cv2.LINE_AA)
    for i, (name, state) in enumerate(states.items()):
        cv2.putText(out, f'{name[:12]}: {state}', (8, 22 * k * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k,
                    COLORS[state], k, cv2.LINE_AA)
    return out


class TrafficLightNode(Node):

    def __init__(self):
        super().__init__('traffic_light_recognition')
        name = self.declare_parameter('config', 'lights_live.yaml').value
        cfg = load_config_file(name)
        load_plugins(cfg.get('plugins'))
        source = self.declare_parameter('lights_from', 'map').value       # map, nuscenes or none
        self.heads = None
        if source == 'map':
            cfg = load_config(name)
            if cfg.get('road_map') is None:
                raise ValueError(f'{name} has no map; use lights_from:=none')
            self.heads = cfg['road_map'].heads()
        elif source == 'nuscenes':
            from ..nuscenes_data import light_heads
            root = os.path.expanduser(os.environ.get('NUSCENES_ROOT', '~/nuscenes'))
            self.heads = light_heads(root, str(self.declare_parameter('scene', '0').value))
        elif source != 'none':
            raise ValueError(f'lights_from must be map, nuscenes or none, not "{source}"')
        spec = (cfg.get('stack') or {}).get('lights')
        if not isinstance(spec, dict):                     # such as `simulator`: use what needs no weights
            spec = {'name': 'camera', 'params': {'detector': 'lamps'}}
        self.reader = build('lights', spec)
        if not hasattr(self.reader, 'read'):
            raise ValueError('The entry `lights` of the config has to be a camera')
        self.ego, self.mounts, self.info, self.waiting = EgoTrack(), Mounts(self), None, None
        self.pub = self.create_publisher(TrafficLights, 'traffic_lights', 5)
        self.image_pub = self.create_publisher(Image, 'lights_image', 2)
        self.monitor = Monitor(self, 'waiting for image, camera_info' + (' and odom' if self.heads else ''))
        reliable = self.declare_parameter('reliable', False).value
        compressed = self.declare_parameter('compressed', False).value
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage if compressed else Image, 'image', self.on_image, qos)
        self.create_subscription(CameraInfo, 'camera_info', self.on_info, qos)
        self.create_subscription(Odometry, 'odom', self.on_odom, NEWEST)

    def on_info(self, msg):
        self.info = msg

    def on_odom(self, msg):
        self.ego.add(msg)
        if self.waiting is not None and self.ego.time >= stamp_seconds(self.waiting.header.stamp):
            self.process()

    def on_image(self, msg):
        """With a map, wait for the position of the car at that moment."""
        self.waiting = msg
        known = self.ego.time is not None and self.ego.time >= stamp_seconds(msg.header.stamp)
        if self.heads is None or known:
            self.process()

    def process(self):
        msg, self.waiting = self.waiting, None
        t = stamp_seconds(msg.header.stamp)
        K = None if self.info is None else np.array(self.info.k).reshape(3, 3)
        camera = None
        if self.heads is not None:
            pose, mount = self.ego.at(t), self.mounts.get(msg.header.frame_id)
            if pose is None or mount is None or K is None:
                return
            camera = inv(pose @ mount)
        if isinstance(msg, CompressedImage):
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        else:
            image = image_array(msg)
        readings, states = self.reader.read(t, np.ascontiguousarray(image), self.heads, K, camera)
        if self.heads is not None:
            out = TrafficLights(lights=[TrafficLight(name=k, state=v) for k, v in states.items()])
            out.header.stamp, out.header.frame_id = msg.header.stamp, self.ego.frame
            self.pub.publish(out)
        if self.image_pub.get_subscription_count():
            self.image_pub.publish(image_msg(draw(image, readings, states), msg.header))
        now = self.get_clock().now().nanoseconds * 1e-9
        self.monitor.add(delay_ms=(now - t) * 1e3, lights=len(readings), known=len(states))


def main():
    run(TrafficLightNode)


if __name__ == '__main__':
    main()
