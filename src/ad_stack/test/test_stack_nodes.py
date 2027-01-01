"""The stack as separate ROS nodes, and the prediction between tracking and planning."""
import time

import numpy as np
import pytest
import yaml

from ad_stack.evaluate import run
from ad_stack.geometry import Box, Path
from ad_stack.registry import build

ROAD = [[30, 0.0], [90, 0.03], [40, 0.0]]
REF = Path.from_segments(ROAD)


def on_road(s, d, speed, aside=0.0):
    (x, y), yaw = REF.to_xy(s, d), float(REF.at(s)[2])
    return Box(x, y, yaw, 4.5, 1.9, vx=speed * np.cos(yaw) - aside * np.sin(yaw),
               vy=speed * np.sin(yaw) + aside * np.cos(yaw))


def test_cars_are_predicted_along_the_road_and_pedestrians_are_not():
    predict = build('prediction', 'lane_follow').predict
    car, oncoming, walker = predict([on_road(50, 0, 8), on_road(90, 3.5, -8), on_road(60, -4, 0, 1.4)],
                                    REF)
    for box, s, d in ((car, 50 + 8 * 4, 0), (oncoming, None, 3.5)):
        x, y, vx, vy, yaw = (float(v[0]) for v in box.motion([4.0]))
        found = REF.project(x, y)
        assert abs(found[1] - d) < 0.3 and (s is None or abs(found[0] - s) < 0.5)
        assert abs(np.hypot(vx, vy) - 8) < 1.0
        assert abs(np.sin(yaw - REF.at(found[0])[2])) < 0.1             # it turned with the road
    assert walker.future is None
    straight = on_road(50, 0, 8)
    x, y = straight.motion([4.0])[:2]
    assert abs(REF.project(x[0], y[0])[1]) > 5                          # constant velocity leaves it


def test_prediction_avoids_braking_for_oncoming_traffic_in_a_curve():
    scenario = {'road': ROAD, 'target_speed': 10.0, 'agents': [{'s': 120, 'd': 3.5, 'speed': -8.0}]}
    stack = {'localization': 'ground_truth', 'perception': 'oracle', 'path_planner': 'lane_follow'}
    plain = run(scenario, {**stack, 'prediction': 'constant_velocity'})
    better = run(scenario, {**stack, 'prediction': 'lane_follow'})
    assert plain['min_acc'] < -2 < -0.5 < better['min_acc']
    assert plain['result'] == better['result'] == 'goal'


def test_route_from_a_recording():
    pytest.importorskip('rclpy')
    from ad_stack import se3
    from ad_stack.ros.nuscenes_player import driven_route
    poses = [se3.make(np.eye(3), np.array([x, 0, 0])) for x in (0, 0, 0, 2, 5, 9, 9, 9)]
    route = driven_route(poses, step=0.5, beyond=10)
    assert np.allclose(np.diff(route[:, 0]), 0.5) and route[-1, 0] > 18 and not route[:, 1].any()


@pytest.fixture
def stack(tmp_path):
    """All nodes in this process, on a short road."""
    pytest.importorskip('ad_msgs')
    rclpy = pytest.importorskip('rclpy')
    from rclpy.executors import MultiThreadedExecutor

    from ad_stack.ros import (control_node, lidar_node, localization_node, planning_node, sim_node,
                              tracking_node)
    config = tmp_path / 'short.yaml'
    config.write_text(yaml.safe_dump({'scenarios': {'short': {
        'road': [[90, 0.0]], 'target_speed': 8.0, 'duration': 25.0, 'agents': [{'s': 45, 'd': -4.0}]}}}))
    rclpy.init(args=['--ros-args', '-p', f'config:={config}', '-p', 'lidar_perception:tracker:=false',
                     '-p', 'lidar_perception:reliable:=true'], domain_id=117)
    nodes = {k: c() for k, c in (
        ('localization', localization_node.LocalizationNode), ('lidar', lidar_node.LidarNode),
        ('tracking', tracking_node.TrackingNode), ('planning', planning_node.PlanningNode),
        ('control', control_node.ControlNode), ('sim', sim_node.SimNode))}
    results, executor = [], MultiThreadedExecutor(6)
    nodes['sim'].finish = lambda result: (results.append(result), nodes['sim'].timer_stop())
    nodes['sim'].timer_stop = lambda: [t.cancel() for t in nodes['sim'].timers]
    for n in nodes.values():
        executor.add_node(n)

    def spin(until, seconds):
        end = time.monotonic() + seconds
        while not until() and time.monotonic() < end:
            executor.spin_once(0.05)
        return until()
    yield nodes, results, spin, executor
    executor.shutdown()
    for n in nodes.values():
        n.destroy_node()
    rclpy.shutdown()


def test_separate_nodes_drive_the_road(stack):
    nodes, results, spin, _ = stack
    assert spin(lambda: results, 30) == ['goal']
    log = nodes['sim'].log
    assert min(log['gap']) > 0.5 and nodes['sim'].lost == 0
    assert np.sqrt(np.nanmean(np.square(log['loc']))) < 1.0


def test_a_slow_simulator_keeps_the_time(stack):
    """If its steps were shorter than they took, the others would think that the car has driven farther."""
    nodes, results, spin, _ = stack
    sim = nodes['sim'].sim
    fast, calls = sim.lidar, []

    def lidar():
        calls.append(1)
        time.sleep(0.25 * (len(calls) % 3 == 0))             # the computer is busy with something else
        return fast()
    sim.lidar = lidar
    assert spin(lambda: results, 30) == ['goal']
    assert np.sqrt(np.nanmean(np.square(nodes['sim'].log['loc']))) < 1.0


def test_the_car_stops_when_the_perception_dies(stack):
    nodes, results, spin, executor = stack
    sim = nodes['sim'].sim
    assert spin(lambda: sim.t > 2.5, 20) and sim.ego.v > 6
    executor.remove_node(nodes['lidar'])
    assert spin(lambda: sim.ego.v < 0.1, 8) and not results
    assert nodes['control'].plan.stop and nodes['control'].plan.reason == 'no tracks'
