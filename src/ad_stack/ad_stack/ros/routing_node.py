"""Finds the way over the map: goal_pose (the "2D Goal Pose" tool of RViz) + odom -> route.

The arrow decides the direction, so it chooses between the two sides of a road.
"""
import numpy as np
from ad_msgs.msg import Route as RouteMsg
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Header

from ..evaluate import load_config
from ..road_map import Route, match_start
from .convert import pose_matrix
from .frames import LATCHED, NEWEST, EgoTrack, points_msg, run


def route_msg(route, header, speed_limit):
    """A route over the map as a message; the points are only for display."""
    return RouteMsg(header=header, speed_limit=float(speed_limit), lanes=route.lanes,
                    goal=float(route.goal_s), points=points_msg(route.planned().path.xy))


class RoutingNode(Node):

    def __init__(self):
        super().__init__('routing')
        cfg = load_config(self.declare_parameter('config', 'full_stack.yaml').value)
        self.map, self.ego = cfg.get('road_map'), EgoTrack()
        self.speed = self.declare_parameter('speed_limit', 10.0).value
        if self.map is None:
            self.get_logger().info('The config has no map: routes come from elsewhere')
            return
        self.pub = self.create_publisher(RouteMsg, 'route', LATCHED)
        self.create_subscription(Odometry, 'odom', self.ego.add, NEWEST)
        self.create_subscription(PoseStamped, 'goal_pose', self.on_goal, 5)

    def on_goal(self, msg):
        if self.ego.state is None:
            self.get_logger().error('No route: the position of the car is not known yet')
            return
        if msg.header.frame_id != self.ego.frame:
            self.get_logger().error(f'No route: the goal is in "{msg.header.frame_id}", the map in '
                                    f'"{self.ego.frame}"')
            return
        goal, ego = pose_matrix(msg.pose), self.ego.state
        try:
            route = self.find((ego.x, ego.y, ego.yaw),
                              (goal[0, 3], goal[1, 3], float(np.arctan2(goal[1, 0], goal[0, 0]))))
        except ValueError as e:
            self.get_logger().error(f'No route: {e}')
            return
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.ego.frame)
        self.pub.publish(route_msg(route, header, self.speed))
        self.get_logger().info('New route: ' + ', '.join(route.lanes))

    def find(self, start, goal):
        here, there = match_start(self.map, *start), match_start(self.map, *goal)
        if here is None or there is None:
            raise ValueError(('the car' if here is None else 'the goal') + ' is not on a lane in this direction')
        if here[0] == there[0] and there[1] < here[1] + 10:
            raise ValueError('the goal is behind the car or too close')
        return Route(self.map, self.map.find_route(here[0], there[0]), there[1])


def main():
    run(RoutingNode)


if __name__ == '__main__':
    main()
