"""Tracking in a frame that does not move with the car: objects (Detection3DArray from any perception node)
+ odom -> tracks, with real velocities."""
from collections import deque

import numpy as np
from ad_msgs.msg import Route, TrackedObject, TrackedObjects
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Header
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from .. import modules, se3  # noqa: F401  (modules registers the built-in algorithms)
from ..evaluate import load_config
from ..geometry import Box
from ..pipeline import DEFAULT_STACK
from ..registry import build, load_plugins
from .convert import fill_pose, marker_msg, pose_matrix, stamp_seconds
from .debug import Monitor
from .frames import LATCHED, NEWEST, EgoTrack, Mounts, run


class TrackingNode(Node):

    def __init__(self):
        super().__init__('tracking')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        load_plugins(cfg.get('plugins'))
        self.spec = {**DEFAULT_STACK, **(cfg.get('stack') or {})}['tracker']
        self.min_score = self.declare_parameter('min_score', 0.3).value
        self.ego, self.mounts, self.waiting = EgoTrack(), Mounts(self), deque(maxlen=5)
        self.restart()
        self.monitor = Monitor(self, 'waiting for objects, odom and /tf_static')
        self.pub = self.create_publisher(TrackedObjects, 'tracks', 5)
        self.marker_pub = self.create_publisher(MarkerArray, 'tracks_markers', 5)
        self.create_subscription(Odometry, 'odom', self.on_odom, NEWEST)
        self.create_subscription(Detection3DArray, 'objects', self.on_objects, NEWEST)
        self.create_subscription(Route, 'route', self.restart, LATCHED)

    def restart(self, _=None):
        self.tracker, self.last = build('tracker', self.spec), None

    def on_odom(self, msg):
        self.ego.add(msg)
        while self.waiting and self.process(self.waiting[0]):
            self.waiting.popleft()

    def on_objects(self, msg):
        if self.waiting or not self.process(msg):          # the pose for this time is not here yet
            self.waiting.append(msg)

    def process(self, msg):
        now = stamp_seconds(msg.header.stamp)
        pose, mount = self.ego.at(now), self.mounts.get(msg.header.frame_id)
        if pose is None or mount is None:
            # Too old for the stored poses: give up on it.
            return self.ego.time is not None and now < self.ego.time - 1.0
        T, boxes = pose @ mount, []
        for d in msg.detections:
            best = d.results[0].hypothesis if d.results else None
            if best is not None and best.score < self.min_score:
                continue
            P, size = T @ pose_matrix(d.bbox.center), d.bbox.size
            boxes.append(Box(*P[:2, 3], float(np.arctan2(P[1, 0], P[0, 0])), size.x, size.y, size.z,
                             z=P[2, 3], label=best.class_id if best else 'unknown',
                             score=best.score if best else 1.0))
        dt = 0.1 if self.last is None else now - self.last
        self.last = now
        tracks = self.tracker.update(boxes, dt if 0 < dt < 1 else 0.1)
        header = Header(stamp=msg.header.stamp, frame_id=self.ego.frame)
        out = TrackedObjects(header=header)
        for b in tracks:
            o = TrackedObject(id=int(b.id), label=b.label, score=float(b.score))
            fill_pose(o.pose, se3.from_rpy(b.x, b.y, b.z, 0, 0, np.degrees(b.yaw)))
            o.size.x, o.size.y, o.size.z = float(b.length), float(b.width), float(b.height)
            o.velocity.x, o.velocity.y = float(b.vx), float(b.vy)
            out.objects.append(o)
        self.pub.publish(out)
        self.marker_pub.publish(marker_msg(tracks, header))
        self.monitor.add(delay_ms=(self.get_clock().now().nanoseconds * 1e-9 - now) * 1e3,
                         objects=len(tracks))
        return True


def main():
    run(TrackingNode)


if __name__ == '__main__':
    main()
