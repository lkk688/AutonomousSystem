"""The stack as separate ROS nodes, and the prediction between tracking and planning."""
import numpy as np
import pytest
import yaml

from ad_stack.evaluate import run
from ad_stack.geometry import Box, Path, State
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


@pytest.mark.parametrize('pauses', [(0.1,), (0.1, 0.1, 0.35)], ids=['steady', 'stalling'])
def test_the_simulator_keeps_the_time(pauses, tmp_path):
    """If its steps were shorter than they took, localization would think that the car has driven farther. Time and
    messages are passed on by hand here, so the speed of the computer does not matter."""
    pytest.importorskip('ad_msgs')
    rclpy = pytest.importorskip('rclpy')
    from ad_msgs.msg import Control
    from rclpy.time import Time
    from std_msgs.msg import Header

    from ad_stack.ros import localization_node, sim_node
    config = tmp_path / 'short.yaml'
    config.write_text(yaml.safe_dump({'scenarios': {'short': {'road': [[200, 0.0]], 'target_speed': 8.0}}}))
    rclpy.init(args=['--ros-args', '-p', f'config:={config}'], domain_id=117)
    try:
        sim, localization = sim_node.SimNode(), localization_node.LocalizationNode()
        now, states = [100.0], []
        sim.world = lambda: Header(stamp=Time(seconds=now[0]).to_msg(), frame_id='map')
        sim.ready, sim.begin = lambda: True, 0.0
        sim.sensor_pub.publish = localization.on_sensors
        localization.pub.publish = states.append
        sim.start_pub.publish = localization.on_start
        sim.restart()
        sim.begin = 0.0
        errors = []
        for i in range(80):
            sim.on_command(Control(acceleration=0.0, steering_angle=0.0))
            sim.tick()
            if states:
                errors.append(states[-1].pose.pose.position.x - sim.sim.ego.x)
            now[0] += pauses[i % len(pauses)]
        assert len(errors) > 70 and sim.sim.ego.x > 50
        assert np.abs(errors).max() < 1.5 and np.sqrt(np.mean(np.square(errors))) < 0.6
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize('planner', ['idm', 'st_dp'])
def test_nobody_brakes_for_traffic_from_behind(planner):
    """A faster car comes from behind on the left and is expected to cut in."""
    road = Path.from_segments([[200, 0.0]])
    ego = State(50.0, 0.0, 0.0, 6.0)

    def acceleration(x, y, vx, vy):
        other = Box(x, y, 0.0, 4.5, 1.9, vx=vx, vy=vy)
        return build('speed_planner', planner).plan(ego, road, [other], 8.0)[0]
    assert acceleration(41.0, 1.6, 8.0, -0.8) >= 0
    assert acceleration(44.0, 0.0, 9.0, 0.0) >= 0                # right behind us, and close
    assert acceleration(60.0, 0.0, 1.0, 0.0) < -1                # in front it still counts
