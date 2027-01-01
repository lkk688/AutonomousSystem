import numpy as np
import pytest

from ad_stack import modules  # noqa: F401
from ad_stack import rotated
from ad_stack.geometry import Box
from ad_stack.kitti_eval import average_precision, prepare
from ad_stack.kitti_object import Calibration, Label, image_box
from ad_stack.modules.camera import Detection2D, merge_riders
from ad_stack.registry import build

SHAPE = (375, 1242)


@pytest.fixture
def calib(tmp_path):
    f = tmp_path / 'calib.txt'
    f.write_text('P2: 720 0 610 0 0 720 175 0 0 0 1 0\nR0_rect: 1 0 0 0 1 0 0 0 1\n'
                 'Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0\n')
    return Calibration(f)


def car(x, y, score=1.0, yaw=0.0, label='Car'):
    return Box(x, y, yaw, 4.0, 1.7, 1.5, z=-0.9, label=label, score=score)


def scene(calib, truth, dets):
    labels = [Label(b.label, 0.0, 0, image_box(b, calib, SHAPE), b) for b in truth]
    return prepare(dets, labels, calib, SHAPE)


def test_rotated_overlap():
    a = np.array([[0, 0, 4, 2, 0.3], [0, 0, 2, 2, 0], [0, 0, 4, 2, 0], [0, 0, 2, 2, 0]], float)
    b = np.array([[0, 0, 4, 2, 0.3], [1, 1, 2, 2, 0], [9, 0, 4, 2, 1], [0, 0, 2, 2, np.pi / 4]],
                 float)
    # The last pair is a square on its own copy turned by 45 degrees: a regular octagon.
    assert rotated.intersection(a, b) == pytest.approx([8, 1, 0, 8 * (np.sqrt(2) - 1)])
    assert rotated.overlap_matrix(a[:1], b)[0, 2] == 0


def test_nms_in_groups_equals_comparing_all_boxes():
    rng = np.random.default_rng(0)
    b = np.c_[rng.uniform(0, 25, (400, 2)), rng.uniform(1, 5, (400, 2)), rng.uniform(-4, 4, 400)]
    s = rng.random(400)
    want = rotated.nms(b, s, 0.1, group=400).tolist()
    assert 16 < len(want) < 400
    assert rotated.nms(b, s, 0.1).tolist() == rotated.nms(b, s, 0.1, group=1).tolist() == want


def test_nms_keeps_the_best_box():
    boxes = np.array([[0, 0, 4, 2, 0], [0.3, 0, 4, 2, 0.1], [10, 0, 4, 2, 0]], float)
    assert rotated.nms(boxes, np.array([0.5, 0.9, 0.3]), 0.1).tolist() == [1, 2]


def test_image_round_trip(calib):
    b = car(20, 2)
    x1, y1, x2, y2 = image_box(b, calib, SHAPE)
    uv, _ = calib.to_image(np.array([[b.x, b.y, b.z]]))
    assert x1 < uv[0, 0] < x2 and y1 < uv[0, 1] < y2
    assert image_box(car(-20, 0), calib, SHAPE) is None


def test_average_precision(calib):
    truth = [[car(10 + 5 * (k % 3), 3 * (k % 2))] for k in range(80)]
    perfect = [scene(calib, t, t) for t in truth]
    assert average_precision(perfect, 'Car', 'moderate')[0] == pytest.approx(100, abs=3)
    shifted = [scene(calib, t, [car(t[0].x + 1.5, t[0].y)]) for t in truth]
    assert average_precision(shifted, 'Car', 'moderate')[0] == 0
    # A confident false alarm in every frame halves the precision.
    noisy = [scene(calib, t, t + [car(40, -8, 2.0)]) for t in truth]
    assert average_precision(noisy, 'Car', 'moderate')[0] == pytest.approx(50, abs=3)
    # Finding half of the cars with perfect precision gives half of the area.
    half = [scene(calib, t, t if k % 2 else []) for k, t in enumerate(truth)]
    assert average_precision(half, 'Car', 'moderate')[0] == pytest.approx(50, abs=4)


def test_vans_are_neither_right_nor_wrong_for_cars(calib):
    frames = [scene(calib, [car(15, 0), car(15, 5, label='Van')], [car(15, 0), car(15, 5)])
              for _ in range(50)]
    assert average_precision(frames, 'Car', 'moderate')[0] == pytest.approx(100, abs=3)


def test_person_on_bicycle_becomes_a_cyclist():
    person = Detection2D('Pedestrian', 0.8, np.array([10, 0, 30, 50.0]))
    bike = Detection2D('Bicycle', 0.6, np.array([5, 25, 40, 60.0]))
    walker = Detection2D('Pedestrian', 0.7, np.array([200, 0, 220, 50.0]))
    out = {d.label: d for d in merge_riders([person, bike, walker])}
    assert set(out) == {'Cyclist', 'Pedestrian'} and out['Pedestrian'] is walker
    assert out['Cyclist'].box.tolist() == [5, 0, 40, 60]


def test_fusion(calib):
    seen, missed = car(15, 0, 0.5), car(25, 6, 0.5)
    dets = [Detection2D('Car', 0.8, image_box(seen, calib, SHAPE))]
    a, b = build('fusion', 'score').fuse([seen, missed], dets, calib, SHAPE)
    assert a.score == pytest.approx(0.9) and b.score < 0.5
    unknown = car(15, 0, 0.1, label='Pedestrian')
    only, = build('fusion', 'camera_label').fuse([unknown, missed], dets, calib, SHAPE)
    assert (only.label, only.score) == ('Car', 0.8)


def test_cluster_detector_finds_a_car():
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(2, 40, 8000), rng.uniform(-15, 15, 8000), np.full(8000, -1.73)]
    k = 400
    rear = np.c_[np.full(k, 15.0), rng.uniform(-0.9, 0.9, k), rng.uniform(-1.5, -0.2, k)]
    side = np.c_[rng.uniform(15, 19.3, k), np.full(k, 0.9), rng.uniform(-1.5, -0.2, k)]
    pts = np.c_[np.vstack([ground, rear, side]), np.zeros(8000 + 2 * k)]
    cars = [b for b in build('detector3d', 'cluster').detect(pts) if b.label == 'Car']
    assert len(cars) == 1
    assert (cars[0].x, cars[0].y) == pytest.approx((17.2, 0.0), abs=0.4)


def test_pointpillars_shapes_and_onnx_agree(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from ad_stack.nn import pointpillars
    torch.manual_seed(0)
    ckpt, onnx = tmp_path / 'm.pth', tmp_path / 'm.onnx'
    torch.save({'model_state': pointpillars.PointPillars().state_dict()}, ckpt)
    pointpillars.export(ckpt, onnx)
    pts = np.random.default_rng(0).uniform([0, -30, -2, 0], [60, 30, 0, 1], (3000, 4))
    results = []
    for weights in (ckpt, onnx):
        det = build('detector3d', {'name': 'pointpillars',
                                   'params': {'weights': str(weights), 'device': 'cpu'}})
        features, cell = det.pillars(pts)
        assert features.shape == (len(cell), 32, 10)
        results.append(det.run(features, cell))
    assert [r.shape for r in results[0]] == [(321408, 3), (321408, 7), (321408, 2)]
    assert all(np.abs(a - b).max() < 1e-3 for a, b in zip(*results))


def test_centerpoint_targets_decode_to_the_same_boxes():
    pytest.importorskip('torch')
    from ad_stack.modules.detection3d import CenterPoint
    from ad_stack.nn import centerpoint
    boxes = np.array([[20.0, 3.0, -0.9, 4.1, 1.7, 1.5, 0.4], [35.0, -10.0, -0.7, 0.8, 0.6, 1.7, -2.5]])
    heat, reg, mask = centerpoint.targets(boxes, [0, 1])
    assert mask.sum() == 2 and (heat == 1).sum() == 2
    det = CenterPoint.__new__(CenterPoint)
    det.th = 0.99
    box, score, label = det.decode(heat, reg)
    assert label.tolist() == [0, 1]
    assert box[:, [0, 1, 2, 3, 4, 5, 6]] == pytest.approx(boxes, abs=1e-4)


def test_pasted_objects_do_not_overlap():
    pytest.importorskip('torch')
    from ad_stack.nn.train_centerpoint import BEV, SAMPLES, Training, inside
    rng = np.random.default_rng(0)
    db = {c: [] for c in SAMPLES}
    for c in SAMPLES:
        for _ in range(30):
            b = np.r_[rng.uniform([5, -25], [60, 25]), -0.9, 4, 1.7, 1.5, rng.uniform(-3, 3)]
            db[c].append((b, np.c_[np.tile(b[:3], (8, 1)), np.zeros((8, 2))]))
    data = Training.__new__(Training)
    data.db = db
    old = np.array([[20.0, 0, -0.9, 4, 1.7, 1.5, 0]])
    points = rng.uniform([0, -30, -2, 0, 0], [60, 30, 0, 1, 63], (5000, 5))
    p, boxes, labels = data.paste_objects(points, old, np.array([0]), rng)
    assert len(boxes) == len(labels) > 10
    overlap = rotated.overlap_matrix(boxes[:, BEV], boxes[:, BEV])
    assert np.abs(overlap - np.diag(np.diag(overlap))).max() < 1e-9
    assert all(inside(p, b).sum() == 8 for b in boxes[1:])      # old points were removed


def test_centerpoint_onnx_agrees(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from ad_stack.nn import centerpoint, pointpillars
    ckpt, onnx = tmp_path / 'c.pth', tmp_path / 'c.onnx'
    torch.save({'model_state': centerpoint.CenterPoint().state_dict()}, ckpt)
    pointpillars.export(ckpt, onnx)
    pts = np.random.default_rng(0).uniform([0, -30, -2, 0], [60, 30, 0, 1], (3000, 4))
    out = []
    for w in (ckpt, onnx):
        d = build('detector3d', {'name': 'centerpoint', 'params': {'weights': str(w), 'device': 'cpu'}})
        out.append(d.run(*d.pillars(pts)))
    assert [x.shape for x in out[0]] == [(3, 248, 216), (8, 248, 216)]
    assert np.abs(out[0][1] - out[1][1]).max() < 1e-3


def test_ring_numbers():
    from ad_stack.kitti_object import ring_numbers
    az = np.tile(np.linspace(0.01, 2 * np.pi - 0.01, 200), 3)          # three full turns
    ring = ring_numbers(np.c_[np.cos(az), np.sin(az), np.zeros((600, 2))])
    assert ring.tolist() == [0] * 200 + [1] * 200 + [2] * 200
