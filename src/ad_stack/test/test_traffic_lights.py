"""Traffic lights: classifying, matching with the map, memory, and driving by what the camera sees."""
import os

import cv2
import numpy as np
import pytest

from ad_stack.evaluate import load_config, run
from ad_stack.modules.traffic_lights import (STATES, LightReader, Memory, Reading, crop, match, project, square,
                                             suppress, tiles)
from ad_stack.registry import build
from ad_stack.road_map import Head
from ad_stack.se3 import from_rpy, inv
from ad_stack.sim_camera import LAMPS, K, MOUNT, camera_image
from ad_stack.simulator import Simulator

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config')
TOWN = load_config(os.path.join(CONFIG, 'town.yaml'))


def light(state, height=45):
    image = np.full((120, 120, 3), (150, 170, 190), np.uint8)
    w = height * 4 // 11
    x, y = 60 - w // 2, 60 - height // 2
    cv2.rectangle(image, (x, y), (x + w, y + height), (25, 25, 25), -1)
    for i, name in enumerate(STATES[:3]):
        color = LAMPS[name] if name == state else (40, 40, 40)
        cv2.circle(image, (60, int(y + (i + 0.5) * height / 3)), int(w * 0.36), color, -1)
    return image, np.array([x, y, x + w, y + height], float)


@pytest.mark.parametrize('state', STATES)
def test_colours_are_told_apart_and_lamps_are_found(state):
    image, box = light(state)
    assert build('light_classifier', 'colour').classify([crop(image, box)])[0][0] == state
    found = build('camera_detector', 'lamps').detect(image)
    assert len(found) == (state != 'unknown')
    if found:
        assert np.abs(found[0].box - box).max() < 12


def test_crops_at_the_border_and_squares():
    image = np.full((50, 80, 3), 200, np.uint8)
    c = crop(image, [-10, -10, 10, 30], margin=0)
    assert c.shape == (40, 20, 3) and not c[:10].any() and not c[:, :10].any() and (c[10:, 10:] == 200).all()
    s = square(c, 32)
    assert s.shape == (32, 32, 3) and not s[:, :7].any() and s[20, 20].all()


def test_tiles_cover_the_image_and_double_boxes_go():
    seen = np.zeros((720, 1280), bool)
    for x, y in tiles(720, 1280, 416):
        assert 0 <= x <= 1280 - 416 and 0 <= y <= 720 - 416
        seen[y:y + 416, x:x + 416] = True
    assert seen.all() and tiles(300, 200, 416) == [(0, 0)]
    boxes = np.array([[0, 0, 10, 20], [1, 1, 11, 21], [40, 0, 50, 20.0]])
    assert suppress(boxes, np.array([0.5, 0.9, 0.7])) == [1, 2]


def test_a_common_offset_does_not_mix_up_the_lights():
    expected = np.array([[100, 50, 110, 75], [140, 50, 150, 75], [180, 50, 190, 75.0]])
    found = expected[[2, 0, 1]] + [35, -12, 35, -12]                  # almost one light further
    assert sorted(match(expected, found, 80.0)) == [(0, 1), (1, 2), (2, 0)]
    assert match(expected, found + 300, 80.0) == []
    assert match(expected[:1], expected[:1] * 1 + [0, -60, 0, 60], 80.0) == []      # much larger: not a light
    one = match(expected, found[:2], 80.0)
    assert sorted(one) == [(0, 1), (2, 0)]


def test_only_lights_that_shine_at_the_camera_count():
    cam = inv(from_rpy(0, 0, 0, 0, 0, 0) @ MOUNT)
    heads = [Head('a', np.array([40, 2, 5.5]), np.pi), Head('behind', np.array([40, -2, 5.5]), 0.0),
             Head('side', np.array([40, 4, 5.5]), np.pi / 2), Head('past', np.array([-20, 0, 5.5]), np.pi)]
    (head, box, away), = project(heads, K, cam, (720, 1280))
    assert head.name == 'a' and box[0] < 640 and box[3] < 360 and 38 < away < 41


def test_memory_outvotes_one_wrong_reading_and_forgets():
    memory = Memory(window=0.5, hold=1.0)

    def see(t, state, score=0.9):
        return memory.update(t, [Reading('a', np.zeros(4), state, score)])
    for i in range(5):
        assert see(0.1 * i, 'red') == {'a': 'red'}
    assert see(0.5, 'green') == {'a': 'red'}
    assert see(0.6, 'unknown') == {'a': 'red'}
    for i in range(7, 12):
        state = see(0.1 * i, 'green')
    assert state == {'a': 'green'}
    assert memory.update(1.9, []) == {'a': 'green'} and memory.update(2.3, []) == {}


def test_reader_needs_a_detector_to_cope_with_a_wrong_heading():
    sim = Simulator(TOWN['scenarios']['red_light'])
    sim.ego.x = -30.0
    image, k, mount = camera_image(sim)
    heads, right = sim.map.heads(), sim.signals()
    turned = from_rpy(sim.ego.x, sim.ego.y, 0, 0, 0, np.degrees(sim.ego.yaw) + 3.0)

    def states(detector, pose):
        return LightReader(detector, 'colour').read(0.0, image, heads, k, inv(pose @ mount))[1]
    exact = from_rpy(sim.ego.x, sim.ego.y, 0, 0, 0, np.degrees(sim.ego.yaw))
    assert states('map', exact)['a_main'] == states('lamps', exact)['a_main'] == right['a_main']
    assert 'a_main' not in states('map', turned)
    assert states('lamps', turned)['a_main'] == right['a_main']
    with pytest.raises(ValueError, match='detector'):
        LightReader('map').read(0.0, image)


@pytest.mark.parametrize('name', ['red_light', 'yellow_light'])
def test_the_car_obeys_what_the_camera_sees(name):
    stack = {**TOWN['stack'], 'lights': {'name': 'camera', 'params': {'detector': 'lamps'}}}
    row = run(TOWN['scenarios'][name], stack)
    assert row['result'] == 'goal' and row['violations'] == '-'


def test_bdd_split_keeps_drives_together(tmp_path):
    import json

    from ad_stack.bdd_lights import load
    names = ['a-1', 'a-2', 'b-1', 'c-1', 'c-2', 'd-1']
    (tmp_path / 'samples.json').write_text(json.dumps({'samples': [
        {'filepath': f'data/{n}.jpg', 'metadata': {'width': 100, 'height': 50}, 'timeofday': {'label': 'night'},
         'detections': {'detections': [{'label': 'car'}, {
             'label': 'traffic light', 'bounding_box': [0.1, 0.2, 0.1, 0.4], 'trafficLightColor': 'R'}]}}
        for n in names]}))
    parts = [load(tmp_path, s) for s in ('train', 'test')]
    drives = [{os.path.basename(f['file'])[0] for f in p} for p in parts]
    assert drives == [{'a', 'c'}, {'b', 'd'}]
    assert parts[0][0]['states'] == ['red'] and parts[0][0]['boxes'].tolist() == [[10, 10, 20, 30]]


def test_node_waits_for_the_position_and_publishes():
    pytest.importorskip('ad_msgs')
    rclpy = pytest.importorskip('rclpy')
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo
    from std_msgs.msg import Header
    from tf2_msgs.msg import TFMessage

    from ad_stack.ros.convert import fill_transform, image_msg, quaternion
    from ad_stack.ros.traffic_light_node import TrafficLightNode
    sim = Simulator(TOWN['scenarios']['red_light'])
    sim.ego.x = -40.0
    rclpy.init(args=['--ros-args', '-p', f'config:={CONFIG}/town.yaml'], domain_id=118)
    try:
        node, sent = TrafficLightNode(), []
        node.pub.publish = sent.append

        def header(t, frame):
            out = Header(frame_id=frame)
            out.stamp.sec, out.stamp.nanosec = int(t), int(round(t % 1 * 1e9))
            return out
        mount = TransformStamped(header=header(0, 'base_link'), child_frame_id='camera')
        fill_transform(mount.transform, MOUNT)
        node.mounts._add(TFMessage(transforms=[mount]))
        image, k, _ = camera_image(sim)
        node.on_info(CameraInfo(k=k.ravel().tolist()))
        for t in (9.9, 10.1):
            odom = Odometry(header=header(t, 'map'))
            odom.pose.pose.position.x, odom.pose.pose.position.y = float(sim.ego.x), float(sim.ego.y)
            odom.pose.pose.orientation = quaternion(sim.ego.yaw)
            node.on_odom(odom)
            if t < 10:
                node.on_image(image_msg(image, header(10.0, 'camera')))
                assert not sent                             # the position at 10.0 is not known yet
        assert {v.name: v.state for v in sent[0].lights}['a_main'] == sim.signals()['a_main']
        assert sent[0].header.stamp.sec == 10
    finally:
        rclpy.shutdown()
