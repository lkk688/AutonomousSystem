"""Map, routing, traffic rules and the town scenarios."""
import os
import time

import numpy as np
import pytest

from ad_stack.evaluate import load_config, run
from ad_stack.geometry import Box, State
from ad_stack.registry import build
from ad_stack.road_map import Route, match_start

CFG = load_config(os.path.join(os.path.dirname(__file__), '..', 'config', 'town.yaml'))
TOWN = CFG['road_map']


def drive(name, **stack):
    return run(CFG['scenarios'][name], {**CFG['stack'], **stack})


def car(lane, s, speed):
    x, y, yaw, _ = TOWN.lanes[lane].path.at(s)
    return Box(x, y, yaw, 4.6, 1.9, vx=speed * np.cos(yaw), vy=speed * np.sin(yaw), id=7)


def decide(route, s, speed, objects=(), signals=None, rules=None, t=0.0):
    x, y, yaw, _ = route.path.at(s)
    return rules.decide(t, State(x, y, yaw, speed), list(objects), signals or {})


def rules_for(route, *names):
    rules = build('decision', {'name': 'rules', 'params': {'rules': names}})
    rules.start(route.path, 10.0, route)
    return rules


def test_map_connects_lanes_and_finds_conflicts():
    for name, lane in TOWN.lanes.items():
        if lane.junction:
            assert len(TOWN.before[name]) == len(TOWN.next[name]) == 1
    assert TOWN.beside['mid_e_right'] == {'left': 'mid_e_left'}
    crossing = {b for b, _, _ in TOWN.conflicts['a_e_left']}
    assert 'a_w_straight_left' in crossing and 'a_w_left' not in crossing
    assert TOWN.gives_way('a_e_left', 'a_w_straight_left')                  # left turn
    assert TOWN.gives_way('t_s_left', 't_e_left')                           # side road
    assert not TOWN.gives_way('b_e_left', 'b_w_straight_left')              # all-way stop
    assert match_start(TOWN, 50, -5, 0.1)[0] == 'mid_e_right'
    assert match_start(TOWN, 50, -5, np.pi) is None


def test_route_changes_lanes_and_keeps_distances():
    route = Route(TOWN, TOWN.find_route('mid_e_right', 'b_north_out'), 50.0)
    assert route.lanes == ['mid_e_right', 'mid_e_left', 'b_e_left', 'b_north_out']
    assert not route.final and route.target(40) == 'mid_e_left'
    before = route.path.at(30.0)
    route.change(40.0, 30.0)
    assert np.allclose(route.path.at(30.0), before, atol=1e-6) and route.final
    assert np.linalg.norm(np.diff(route.path.xy, axis=0), axis=1).max() < 0.7
    assert abs(route.path.at(75.0)[1] - -1.75) < 0.01
    assert [n for n, _, _ in route.spans] == ['mid_e_right', 'mid_e_left', 'b_e_left', 'b_north_out']
    with pytest.raises(ValueError, match='No way'):
        TOWN.find_route('west_w_left', 'mid_e_left')


def test_traffic_light():
    route = Route(TOWN, ['west_e_right', 'a_e_straight_right', 'mid_e_right'])
    line = route.spans[0][2]

    def reason(colour, distance, rules=None):
        rules = rules or rules_for(route, 'traffic_light')
        return decide(route, line - 3.96 - distance, 10.0, signals={'a_main': colour}, rules=rules).reason
    assert reason('red', 40) == 'red light' and reason('green', 40) == ''
    assert reason('yellow', 40) == 'yellow light' and reason('yellow', 8) == ''
    rules = rules_for(route, 'traffic_light')
    assert reason('yellow', 8, rules) == reason('yellow', 1, rules) == ''    # no second thoughts
    assert decide(route, line - 30, 10.0, rules=rules).reason == 'unknown light'


def test_stop_sign_waits_for_those_who_came_first():
    route = Route(TOWN, ['mid_e_right', 'b_e_straight_right', 'east_e_right'])
    s, rules = route.spans[0][2] - 5.5, rules_for(route, 'stop_sign')
    other = car('b_north_in', TOWN.lanes['b_north_in'].path.length - 3, 0.0)
    late = car('b_south_in', TOWN.lanes['b_south_in'].path.length - 3, 0.0)
    late.id = 8

    def at(t, *objects):
        return decide(route, s, 0.0, objects, rules=rules, t=t).reason
    assert at(0, other) == at(1, other) == 'stop sign'
    assert at(3, other, late) == 'others go first'
    inside = car('b_s_straight', 14.0, 4.0)
    assert at(4, inside, late) == 'others go first'
    assert at(5, late) == '' and at(6, other) == ''                          # its turn, whoever comes


def test_give_way_depends_on_arrival_time():
    route = Route(TOWN, ['west_e_left', 'a_e_left', 'a_north_out'])
    lights = {'a_main': 'green', 'a_side': 'red'}

    def reason(*objects, signals=lights):
        return decide(route, route.spans[0][2] - 10, 5.0, objects, signals,
                      rules_for(route, 'give_way')).reason
    length = TOWN.lanes['mid_w_left'].path.length
    assert reason() == '' and reason(car('mid_w_left', length - 20, 8.0)) == 'give way'
    assert reason(car('mid_w_left', length - 130, 5.0)) == ''                # far away
    assert reason(car('mid_w_left', length - 5, 0.0)) == ''                  # stands
    assert reason(car('a_south_in', 80, 8.0)) == ''                          # has a red light


def test_objects_are_expected_to_stop_at_red():
    predict = build('prediction', 'lane_map')
    predict.road_map = TOWN
    side = car('a_south_in', 60, 8.0)
    end = TOWN.lanes['a_south_in'].path.xy[-1][1]
    predict.signals = {'a_side': 'red'}
    assert predict.predict([side], None)[0].motion([6.0])[1][0] < end - 2
    predict.signals = {'a_side': 'green'}
    assert predict.predict([side], None)[0].motion([6.0])[1][0] > end


def test_standing_car_learns_the_offset_of_the_gyro():
    def error(name):
        rng, f = np.random.default_rng(1), build('localization', name)
        f.reset(State())
        for i in range(300):
            out = f.step(0.1, {'v': 0.0, 'yaw_rate': 0.01 + rng.normal(0, 0.005),
                               'gnss': rng.normal(0, 0.4, 2) if i % 2 else None, 'truth': None})
        return abs(np.degrees(out.yaw))
    assert error('ekf_bias') < 1.5 < 10 < error('ekf')


@pytest.mark.parametrize('name', ['red_light', 'side_road', 'broken_down', 'crosswalk'])
def test_rules_drive_without_violations(name):
    row = drive(name)
    assert (row['result'], row['violations']) == ('goal', '-') and row['min_gap_m'] > 0.4


def test_the_referee_notices_broken_rules():
    assert 'red light' in drive('red_light', decision='none')['violations']
    assert 'stop sign' in drive('all_way_stop', decision='none')['violations']


def test_a_goal_from_outside_starts_a_new_route():
    """Simulator, routing, localization and planning as nodes; no perception is needed for the route."""
    pytest.importorskip('ad_msgs')
    rclpy = pytest.importorskip('rclpy')
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import SingleThreadedExecutor

    from ad_stack.ros import planning_node, routing_node
    config = os.path.join(os.path.dirname(__file__), '..', 'config', 'town.yaml')
    rclpy.init(args=['--ros-args', '-p', f'config:={config}'], domain_id=118)
    routing, planning = routing_node.RoutingNode(), planning_node.PlanningNode()
    routing.ego.state, routing.ego.frame = State(50, -5.2, 0.0, 0.0), 'map'
    executor = SingleThreadedExecutor()
    executor.add_node(planning)
    try:
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.pose.position.x, goal.pose.position.y = 182.0, 60.0
        goal.pose.orientation.z = goal.pose.orientation.w = np.sqrt(0.5)      # north
        routing.on_goal(goal)
        end = time.monotonic() + 10
        while planning.planner is None and time.monotonic() < end:
            executor.spin_once(0.1)
        assert planning.planner.decision.route.lanes[-1] == 'b_north_out'
        with pytest.raises(ValueError, match='behind'):
            routing.find((100, -5, 0), (60, -5, 0))
    finally:
        executor.shutdown()
        routing.destroy_node()
        planning.destroy_node()
        rclpy.shutdown()


def test_the_car_slows_down_early_for_a_red_light():
    route = Route(TOWN, ['west_e_right', 'a_e_straight_right', 'mid_e_right'], 60)
    line = TOWN.lanes['west_e_right'].path.length

    def speed(gap, colour, v=10.0):
        rules = rules_for(route, 'traffic_light')
        return decide(route, line - 3.96 - gap, v, signals={'a_main': colour}, rules=rules).speed
    assert speed(70, 'red') > 9.9                                # far away: nothing to do yet
    assert 7.0 < speed(40, 'red') < 9.0                          # further than the planner looks at this speed
    assert speed(40, 'green') > 9.9
    assert speed(25, 'red') < speed(40, 'red')
    assert speed(6, 'red', 1.0) > 1.0                            # but it does not stop long before the line


def test_slowing_down_early_does_not_upset_the_order_at_a_stop():
    """A car that stands long before the line thinks that its turn has come too soon."""
    row = drive('all_way_stop', speed_planner='idm')
    assert row['result'] == 'goal' and row['violations'] == '-'
