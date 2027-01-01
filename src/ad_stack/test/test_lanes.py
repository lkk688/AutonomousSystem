import sys

import numpy as np
import pytest

from ad_stack import culane, external, modules  # noqa: F401
from ad_stack.modules import lanes
from ad_stack.registry import build

cv2 = pytest.importorskip('cv2')
K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
CAMERA = np.array([[0.0, 0, 1, 1.5], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]])


def road(offsets=(1.75, -1.75), bend=0.0):
    """Image of a flat road with painted lines at these distances to the left."""
    image = np.full((720, 1280, 3), 90, np.uint8)
    image[:360] = 200
    x = np.linspace(4, 60, 200)
    for y0 in offsets:
        side = []
        for edge in (0.08, -0.08):
            p = np.c_[x, y0 + edge + bend * x ** 2, np.zeros_like(x)]
            c = (p - CAMERA[:3, 3]) @ CAMERA[:3, :3]
            uv = c @ K.T
            side.append(uv[:, :2] / uv[:, 2:])
        poly = np.r_[side[0], side[1][::-1]]
        cv2.fillPoly(image, [np.round(poly * 16).astype(np.int32)], (255, 255, 255), cv2.LINE_AA, 4)
    return image


def test_classical_detector_finds_the_lane_in_metres():
    found = build('lane_detector', {'name': 'classical', 'params': {'horizon': 0.5}}).detect(road())
    assert len(found) == 2
    ground = [lanes.to_ground(lane.points, K, CAMERA, max_range=25) for lane in found]
    assert sorted(round(float(np.median(g[:, 1])), 1) for g in ground) == pytest.approx(
        [-1.75, 1.75], abs=0.15)
    middle = lanes.centre_line(ground)
    assert np.abs(middle[:, 1]).max() < 0.2


def test_ground_projection_drops_the_sky():
    p = np.array([[640.0, 100.0], [640.0, 360.0 + 1000 * 1.6 / 20]])
    assert lanes.to_ground(p, K, CAMERA) == pytest.approx(np.array([[21.5, 0, 0]]))


def test_centre_line_needs_two_plausible_sides():
    x = np.linspace(5, 40, 30)
    left, right, far = (np.c_[x, np.full(30, y)] for y in (1.5, -2.0, -6.0))
    assert lanes.centre_line([left, right, far])[:, 1] == pytest.approx(-0.25)
    assert lanes.centre_line([left]) is None
    assert lanes.centre_line([left, far]) is None


def test_view_maps_back_to_the_image():
    image = np.zeros((900, 1600, 3), np.uint8)
    image[600:610, 300:310] = 255
    view = lanes.View.of(image.shape, 0.54, lanes.CULANE)
    cut = view.cut(image, 0.4, (320, 1600))[..., 0].astype(float)
    y, x = (np.average(np.arange(n), weights=cut.sum(a)) for n, a in ((320, 1), (1600, 0)))
    back = view.pixels([(x + 0.5) / 1600], [0.4 + 0.6 * (y + 0.5) / 320])[0] - 0.5
    assert back == pytest.approx([304.5, 604.5], abs=0.1)


def test_similar_lines_are_suppressed():
    xs = np.stack([np.full(72, v) for v in (0.5, 0.52, 0.7, 0.2)])
    keep = lanes.ClrNet.suppress(np.zeros(4), np.ones(4), xs)
    assert keep == [0, 2, 3]
    # Lines that do not overlap in height are never the same.
    assert lanes.ClrNet.suppress(np.array([0, 0.6]), np.array([0.4, 0.3]), xs[:2]) == [0, 1]


def test_culane_score():
    y = np.arange(590, 300, -10.0)
    a, b, c = (np.c_[np.full(len(y), v), y] for v in (400.0, 405.0, 900.0))
    assert culane.compare([a], [b]) == (1, 0, 0)
    assert culane.compare([a, c], [b]) == (1, 1, 0)
    assert culane.compare([c], [b]) == (0, 1, 1)
    assert culane.compare([], [b]) == (0, 0, 1)
    out = culane.summary(['normal', 'crossroad'], [(1, 0, 1), (0, 3, 0)])
    assert out['normal'] == pytest.approx(2 / 3) and out['crossroad'] == 3


def test_lane_detector_in_a_child_process():
    spec = {'name': 'classical', 'params': {'horizon': 0.5}}
    want = build('lane_detector', spec).detect(road())
    there = external.build_detector('lane_detector', {**spec, 'python': sys.executable})
    try:
        got = there.detect(road())
        assert [g.score for g in got] == [w.score for w in want]
        assert all((g.points == w.points).all() for g, w in zip(got, want))
        assert there.detect(np.zeros((720, 1280, 3), np.uint8)) == []
    finally:
        there.close()


def test_networks_have_the_right_outputs():
    torch = pytest.importorskip('torch')
    pytest.importorskip('torchvision')
    from ad_stack.nn import lane_nets
    with torch.inference_mode():
        out = lane_nets.UltraFast().eval()(torch.zeros(1, 3, 320, 1600))
        assert [tuple(o.shape[1:]) for o in out] == [(200, 72, 4), (100, 81, 4), (2, 72, 4),
                                                     (2, 81, 4)]
        for upwards in (False, True):
            net = lane_nets.ClrNet('resnet18', upwards=upwards).eval()
            assert net(torch.zeros(1, 3, 320, 800)).shape == (1, 192, 75)
        # Both conventions describe the same straight line.
        a, b = (lane_nets._LineHead((320, 800), up) for up in (False, True))
        assert torch.allclose(a.line(torch.tensor([[0.2, 0.3, 0.4]])),
                              b.line(torch.tensor([[0.8, 0.3, 0.4]])), atol=1e-4)


def test_road_lines_from_a_small_map(tmp_path):
    pytest.importorskip('shapely')
    import json

    from ad_stack import nuscenes_map
    pts = {'a': (0, 0), 'b': (100, 0), 'c': (100, 10), 'd': (0, 10), 'e': (0, 5), 'f': (100, 5)}
    data = {'node': [{'token': k, 'x': x, 'y': y} for k, (x, y) in pts.items()],
            'line': [{'token': 'l', 'node_tokens': ['e', 'f']}],
            'polygon': [{'token': 'p', 'exterior_node_tokens': list('abcd'), 'holes': []}],
            'road_divider': [{'line_token': 'l'}], 'lane_divider': [], 'ped_crossing': [],
            'road_segment': [{'polygon_token': 'p'}], 'lane': []}
    path = tmp_path / 'm.json'
    path.write_text(json.dumps(data))
    pose = np.eye(4)                                       # LiDAR at (50, 5) looking along +x
    pose[:2, :2], pose[:2, 3] = [[0, 1], [-1, 0]], (50, 5)
    found = nuscenes_map.RoadMap(path).around(pose)
    assert len(found['divider']) == 1 and np.abs(found['divider'][0][:, 0]).max() < 1e-9
    assert np.ptp(found['divider'][0][:, 1]) == pytest.approx(60)
    assert sorted(float(np.median(b[:, 0])) for b in found['boundary']) == pytest.approx([-5, 5])
    assert not found['crossing']


def test_map_precision():
    from ad_stack.nuscenes_map import _match, _precision
    line = np.c_[np.zeros(20), np.linspace(0, 10, 20)]
    hit = _match([line + [0.7, 0], line, line + [5, 0]], np.array([0.5, 0.9, 0.8]), [line])
    assert hit.tolist() == [[False, True, False]] * 3      # each label counts once
    assert _precision(np.array([True, False, True]), np.array([0.9, 0.8, 0.7]), 2) == pytest.approx(
        0.5 + 0.5 * 2 / 3)
