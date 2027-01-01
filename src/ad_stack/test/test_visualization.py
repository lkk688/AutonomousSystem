"""The pictures and markers that explain what the stack does."""
import glob
import os

import numpy as np
import pytest
import yaml

from ad_stack import draw
from ad_stack.geometry import Box, Path, State
from ad_stack.modules.planning import Lattice, StDp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROAD = Path(np.c_[np.arange(0, 200, 0.5), np.zeros(400)])
CAR = Box(40, 0.0, 0.0, 4.5, 1.9)


def test_lattice_shows_all_candidates_and_which_ones_collide():
    planner = Lattice()
    planner.plan(State(5, 0, 0, 10), ROAD, [CAR])
    assert [c[0] for c in planner.candidates] == list(planner.offsets)
    hit = {c[0]: c[2] for c in planner.candidates}
    assert hit[0.0] and not hit[planner.last]
    cost = {c[0]: c[1] for c in planner.candidates}
    assert min(cost, key=cost.get) == planner.last


def test_st_graph_matches_the_decision():
    plain, drawn = StDp(), StDp()
    drawn.keep_graph = True
    ego = State(5, 0, 0, 10)
    result = drawn.plan(ego, ROAD, [CAR], 10.0)
    assert result == plain.plan(ego, ROAD, [CAR], 10.0) and plain.graph is None
    t, s = drawn.graph['plan'].T
    assert t[0] == s[0] == 0 and len(t) == drawn.nt + 1 and (np.diff(s) >= 0).all()
    first_speed = ego.v + result[0] * drawn.DT
    assert np.isclose(s[1], (ego.v + first_speed) / 2 * drawn.DT)
    column = np.round(s[1:] / drawn.DS).astype(int)
    assert np.isfinite(drawn.graph['penalty'][np.arange(drawn.nt), column]).all()     # not in red
    image = draw.st_image(drawn.graph, ego.v)
    assert image.shape == (420, 560, 3) and (image == (190, 40, 40)).all(-1).any()


def test_no_safe_plan_can_be_drawn():
    planner = StDp()
    planner.keep_graph = True
    assert planner.plan(State(5, 0, 0, 10), ROAD, [Box(11, 0, 0, 4.5, 1.9)], 10.0) == (-7.0, 0.0)
    draw.st_image(planner.graph)


def test_boxes_land_in_the_image():
    K, T = np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]]), np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]        # x forward -> camera z forward

    def drawn(centre, size=(4, 2, 1.5)):
        image = np.zeros((360, 640, 3), np.uint8)
        seen = draw.draw_box(image, draw.box_corners(centre, size, 0.0), K, T, (0, 255, 0))
        rows, cols = np.nonzero(image.any(-1))
        assert seen == (len(rows) > 0)
        return (cols.min(), cols.max(), rows.min(), rows.max()) if seen else None
    left, right, top, bottom = drawn((20, 0, 0))
    # The near face, 18 m away, is 2 m wide and 1.5 m high.
    assert np.allclose([left, right], [320 - 28, 320 + 28], atol=2)
    assert np.allclose([top, bottom], [180 - 21, 180 + 21], atol=2)
    assert drawn((20, 5, 0))[1] < 300                      # an object on the left is on the left
    assert drawn((-20, 0, 0)) is None                      # behind the camera
    assert drawn((1, 2, 0)) is not None                    # partly behind: cut, not mirrored
    assert drawn((1, 2, 0))[1] < 320


def test_layouts_and_launch_files_belong_together():
    for path in glob.glob(f'{HERE}/launch/*.launch.py'):
        name = os.path.basename(path).split('.')[0]
        with open(path) as f:
            assert f"rviz('{name}'" in f.read()
        with open(f'{HERE}/rviz/{name}.rviz') as f:
            layout = yaml.safe_load(f)
        assert layout['Visualization Manager']['Global Options']['Fixed Frame']


def test_markers():
    pytest.importorskip('rclpy')
    from std_msgs.msg import Header

    from ad_stack.ros.convert import marker_msg, planner_markers
    moving = Box(1, 2, 0, 4, 2, vx=3.0, vy=4.0, id=7, label='car')
    marks = {m.ns: m for m in marker_msg([moving], Header()).markers[1:]}
    assert marks['text'].text == 'car #7 5.0 m/s'
    a, b = marks['velocity'].points
    assert np.allclose([b.x - a.x, b.y - a.y], [3, 4])
    planner = Lattice()
    planner.plan(State(5, 0, 0, 10), ROAD, [CAR, moving])
    kinds = [m.ns for m in planner_markers(planner.candidates, planner.last, [CAR, moving],
                                           Header()).markers[1:]]
    assert kinds.count('candidates') == kinds.count('cost') == 10 and kinds.count('prediction') == 1
