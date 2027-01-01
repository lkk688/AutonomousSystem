"""Prediction, decision and planning: tracks + traffic_lights + odom + route -> plan. If the perception falls
silent, the plan is to stop. Nothing here moves a vehicle; see control_node."""
import time

import numpy as np
from ad_msgs.msg import Plan, Route as RouteMsg, TrackedObjects, TrafficLights
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from visualization_msgs.msg import MarkerArray

from .. import modules  # noqa: F401  (registers the built-in algorithms)
from ..draw import st_image
from ..evaluate import load_config
from ..geometry import Box, Path
from ..pipeline import DEFAULT_STACK, Planner
from ..registry import load_plugins
from ..road_map import Route
from .convert import (decision_markers, image_msg, map_markers, path_msg, planner_markers, pose_matrix,
                      road_markers, stamp_seconds)
from .debug import Monitor
from .frames import LATCHED, LATEST_ONLY, NEWEST, EgoTrack, points_array, points_msg, run


class PlanningNode(Node):

    def __init__(self):
        super().__init__('planning')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        load_plugins(cfg.get('plugins'))
        self.stack = {**DEFAULT_STACK, **(cfg.get('stack') or {})}
        self.map, self.lights, self.lights_seen = cfg.get('road_map'), {}, -np.inf
        self.timeout = self.declare_parameter('timeout', 0.5).value      # without tracks: stop
        self.brake = self.declare_parameter('emergency_deceleration', 4.0).value
        self.ego, self.planner, self.path, self.seen, self.warned = EgoTrack(), None, None, None, False
        self.monitor = Monitor(self, 'waiting for route, odom and tracks')
        self.pub = self.create_publisher(Plan, 'plan', 5)
        self.path_pub = self.create_publisher(PathMsg, 'planned_path', 5)
        self.marker_pub = self.create_publisher(MarkerArray, 'planner_markers', 5)
        self.road_pub = self.create_publisher(MarkerArray, 'road_markers', LATCHED)
        self.graph_pub = self.create_publisher(Image, 'st_graph', 2)
        self.create_subscription(TrafficLights, 'traffic_lights', self.on_lights, NEWEST)
        self.create_subscription(RouteMsg, 'route', self.on_route, LATCHED)
        self.create_subscription(Odometry, 'odom', self.ego.add, NEWEST)
        self.create_subscription(TrackedObjects, 'tracks', self.on_tracks, LATEST_ONLY)
        self.create_timer(0.1, self.watch)

    def on_route(self, msg):
        if msg.lanes and self.map is None:
            self.get_logger().error('This route needs a map, but the config has none')
            return
        route = Route(self.map, msg.lanes, msg.goal) if msg.lanes else None
        ref = route.path if route else Path(points_array(msg.points))
        self.frame, self.path, self.seen = msg.header.frame_id, None, None
        self.planner = Planner(self.stack, ref, msg.speed_limit, route)
        if hasattr(self.planner.speed_planner, 'keep_graph'):
            self.planner.speed_planner.keep_graph = True
        self.road_pub.publish(map_markers(self.map, msg.header) if route else
                              road_markers(ref, msg.header))

    def on_lights(self, msg):
        self.lights, self.lights_seen = {v.name: v.state for v in msg.lights}, time.monotonic()

    def on_tracks(self, msg):
        ego = self.ego.state
        if self.planner is None or ego is None:
            return
        if not self.frame == self.ego.frame == msg.header.frame_id:
            self.get_logger().error(f'Route, odom and tracks need the same frame, not {self.frame}, '
                                    f'{self.ego.frame}, {msg.header.frame_id}', throttle_duration_sec=5)
            return
        t0 = time.perf_counter()
        late = float(np.clip(self.ego.time - stamp_seconds(msg.header.stamp), 0, 0.5))
        objects = []
        for o in msg.objects:                              # where they are at the time of the pose
            P, v = pose_matrix(o.pose), o.velocity
            objects.append(Box(P[0, 3] + v.x * late, P[1, 3] + v.y * late,
                               float(np.arctan2(P[1, 0], P[0, 0])), o.size.x, o.size.y, o.size.z,
                               v.x, v.y, o.id, P[2, 3], o.label, o.score))
        planner = self.planner
        lights = self.lights if time.monotonic() - self.lights_seen < self.timeout else {}
        objects, self.path, acceleration, speed = planner.step(self.ego.time, ego, objects, lights)
        decided = planner.decided
        self.seen, self.warned = time.monotonic(), False
        self.publish(msg.header, acceleration, speed, reason=decided.reason, indicator=decided.indicator)
        markers = planner_markers(getattr(planner.path_planner, 'candidates', ()),
                                  getattr(planner.path_planner, 'last', None), objects, msg.header)
        markers.markers += decision_markers(decided, ego, self.map, lights, msg.header)
        self.marker_pub.publish(markers)
        graph = getattr(planner.speed_planner, 'graph', None)
        if graph is not None and self.graph_pub.get_subscription_count():
            self.graph_pub.publish(image_msg(st_image(graph, ego.v), msg.header))
        now = self.get_clock().now().nanoseconds * 1e-9
        self.monitor.add(compute_ms=(time.perf_counter() - t0) * 1e3, objects=len(objects),
                         delay_ms=(now - stamp_seconds(msg.header.stamp)) * 1e3)
        self.monitor.plot(plan_acceleration=acceleration, plan_speed=speed)

    def watch(self):
        if self.seen is None or time.monotonic() - self.seen < self.timeout:
            return
        if not self.warned:
            self.warned = True
            self.get_logger().error('No tracks any more: planning to stop')
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.frame)
        self.publish(header, -self.brake, 0.0, stop=True, reason='no tracks')

    def publish(self, header, acceleration, speed, stop=False, reason='', indicator=''):
        self.pub.publish(Plan(header=header, path=points_msg(self.path.xy), speed=float(speed),
                              acceleration=float(acceleration), stop=stop, reason=reason,
                              indicator=indicator))
        self.path_pub.publish(path_msg(self.path, header))


def main():
    run(PlanningNode)


if __name__ == '__main__':
    main()
