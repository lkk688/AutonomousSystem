import os
import sys

import numpy as np
import pytest

from ad_stack import external, se3
from ad_stack.modules.surround import OccupancyLss
from ad_stack.nuscenes_data import OccupancyMetric, global_boxes

PLUGIN = '''
import numpy as np
from ad_stack.registry import register

@register('surround_model', 'toy')
class Toy:
    def __init__(self, gain=1.0):
        print('text on stdout must not break the connection')
        self.gain = gain

    def run(self, frame):
        if frame['scene'] == 'bad':
            raise ValueError('cannot handle this scene')
        return {'boxes': frame['points'] * self.gain, 'reasoning': 'h\\u00e9llo', 'n': len(frame['points'])}
'''


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    (tmp_path / 'toy_plugin.py').write_text(PLUGIN)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    return ['toy_plugin']


def test_remote_model_round_trip_and_errors(plugin):
    spec = {'name': 'toy', 'python': sys.executable, 'params': {'gain': 2.0}}
    model = external.build_model(spec, plugin)
    pts = np.random.default_rng(0).normal(size=(200000, 5)).astype(np.float32)
    out = model.run({'points': pts, 'scene': 'ok'})
    assert np.array_equal(out['boxes'], pts * 2) and out['boxes'].dtype == np.float32
    assert out['reasoning'] == 'h\u00e9llo' and out['n'] == 200000
    with pytest.raises(RuntimeError, match='cannot handle this scene'):
        model.run({'points': pts[:1], 'scene': 'bad'})
    assert model.run({'points': pts[:3], 'scene': 'ok'})['n'] == 3        # still usable
    model.close()
    assert model.process.poll() == 0


def test_libraries_of_the_parent_do_not_reach_the_child(plugin, tmp_path, monkeypatch):
    wrong = tmp_path / 'lib' / 'site-packages'
    wrong.mkdir(parents=True)
    (wrong / 'numpy.py').write_text('raise ImportError("numpy for another Python")')
    monkeypatch.setenv('PYTHONPATH', f'{wrong}/:{tmp_path}')
    own = os.path.dirname(os.path.dirname(sys.executable)) + '/lib/site-packages/own'
    monkeypatch.setenv('LD_LIBRARY_PATH', f'{wrong}/torch/lib:{own}:/opt/some/lib')
    model = external.build_model({'name': 'toy', 'python': sys.executable}, plugin)
    assert model.run({'points': np.ones((2, 5)), 'scene': 'ok'})['n'] == 2
    with open(f'/proc/{model.process.pid}/environ') as f:
        assert f'LD_LIBRARY_PATH={own}:/opt/some/lib' in f.read().split('\0')
    model.close()


def test_remote_model_reports_a_failed_start(plugin):
    with pytest.raises(RuntimeError, match='Bad params'):
        external.build_model({'name': 'toy', 'python': sys.executable, 'params': {'x': 1}}, plugin)


def test_expand_requires_the_variable(monkeypatch):
    monkeypatch.setenv('AD_TEST', '/x')
    assert external.expand({'a': ['${AD_TEST}/y', 3]}) == {'a': ['/x/y', 3]}
    with pytest.raises(ValueError, match='AD_MISSING'):
        external.expand('${AD_MISSING}/y')


def test_global_boxes():
    record = {'token': 't', 'lidar_to_ego': se3.from_rpy(1, 0, 2, 0, 0, 90),
              'ego_to_global': se3.from_rpy(100, 50, 0, 0, 0, 90)}
    out = {'boxes': np.array([[10.0, 0, -1, 4, 2, 1.5, 0.0, 3, 0]] * 2), 'scores': np.array([0.2, 0.9]),
           'labels': np.array([8, 0])}
    first, second = global_boxes(out, record)
    assert (first['detection_name'], second['detection_name']) == ('car', 'pedestrian')
    # Turned by 180 degrees in total, so the box is behind and drives backwards.
    assert first['translation'] == pytest.approx([90, 51, 1])
    assert first['velocity'] == pytest.approx([-3, 0], abs=1e-9)
    assert first['size'] == [2, 4, 1.5] and first['attribute_name'] == 'vehicle.moving'
    w, x, y, z = first['rotation']
    assert abs(z) == pytest.approx(1) and w == pytest.approx(0, abs=1e-9)


def test_occupancy_metric():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 18, (20, 20, 16))
    visible = rng.random(truth.shape) < 0.5
    m = OccupancyMetric()
    m.add(truth, truth, visible)
    assert m.result()['mIoU'] == 1 and m.result()['geo_IoU'] == 1
    m = OccupancyMetric()
    m.add(np.where(visible, 17, truth), truth, visible)
    assert m.result()['mIoU'] == 0 and m.result()['geo_IoU'] == 0


def test_occupancy_voxels_use_the_newest_sweep():
    pts = np.array([[0.1, 0.1, 0.0, 9, 0], [0.1, 0.1, 0.0, 9, 0], [5, 5, 1, 9, 0.5]], np.float32)
    v = OccupancyLss.voxels(OccupancyLss, {'points': pts, 'sweep_sizes': np.array([2, 1]), 'lidar_to_ego': np.eye(4)})
    assert v.shape == (3, 200, 200, 16) and v[0].sum() == 1
    assert v[1].max() == pytest.approx(np.log(3)) and v[0, 100, 100, 2] == 1


def test_messages_keep_types_and_shapes(tmp_path):
    data = {'empty': np.zeros((0, 3), np.float32), 'flip': np.arange(6).reshape(2, 3)[:, ::-1],
            'text': 'h\u00e9llo', 'none': '', 'number': 2.5, 'flag': True, 'names': np.array(['a', 'bcd'])}
    with open(tmp_path / 'm', 'wb') as f:
        external.send(f, data)
        with pytest.raises(TypeError):
            external.send(f, {'x': np.array([None])})
    with open(tmp_path / 'm', 'rb') as f:
        out = external.receive(f)
        with pytest.raises(EOFError):
            external.receive(f)
    assert list(out) == list(data)
    for k, v in data.items():
        assert np.array_equal(out[k], v) and np.asarray(out[k]).dtype == np.asarray(v).dtype
    out['flip'][0, 0] = 9                                  # received arrays can be modified


def test_voxel_means_match_a_plain_loop():
    torch = pytest.importorskip('torch')
    from ad_stack.nn.bev_ops import voxel_means
    points = np.random.default_rng(1).uniform(-1.3, 1.3, (3000, 5)).astype(np.float32)
    for limit in (1000, 40):
        cells = {}
        for p in points:
            c = tuple(np.floor((p[:3] + 1) / np.float32(0.4)).astype(int))
            if min(c) < 0 or max(c) >= 5 or (c not in cells and len(cells) >= limit):
                continue
            cells.setdefault(c, []).append(p)
        mean, coords, count = voxel_means(torch.tensor(points), [-1.0] * 3, [0.4] * 3, [5] * 3,
                                          10, limit)
        assert len(coords) == len(cells) == min(limit, 125)
        for m, c, n in zip(mean.numpy(), coords.tolist(), count.tolist()):
            first = cells[tuple(c)][:10]
            assert n == len(first)
            assert np.allclose(m, np.mean(first, 0), atol=1e-5)
    assert len(voxel_means(torch.zeros(0, 5), [0] * 3, [1] * 3, [5] * 3, 10, 9)[0]) == 0


def test_bev_pool_matches_a_plain_loop():
    torch = pytest.importorskip('torch')
    from ad_stack.nn.bev_ops import bev_pool
    g = torch.rand(2, 3, 50, 3, generator=torch.manual_seed(0)) * 6 - 1
    x = torch.rand(2, 3, 50, 4)
    truth = torch.zeros(2, 2, 4, 3, 5)                     # batch, z, channel, x, y
    for b in range(2):
        for p, f in zip(g[b].view(-1, 3), x[b].view(-1, 4)):
            i, j, k = (int(v) for v in p)
            if i < 3 and j < 5 and k < 2:
                truth[b, k, :, i, j] += f
    out = bev_pool(g, x, torch.zeros(3), torch.ones(3), [3, 5, 2])
    assert torch.allclose(out, truth.reshape(2, 8, 3, 5), atol=1e-5)


def test_detectors_in_a_child_process_give_the_same_boxes():
    rng = np.random.default_rng(0)
    car = rng.uniform([8, 2, -1.4], [12.2, 3.8, 0], (3000, 3))
    ground = np.c_[rng.uniform([0, -20], [40, 20], (8000, 2)), np.full(8000, -1.7)]
    points = np.c_[np.r_[car, ground], np.zeros(11000)].astype(np.float32)
    here = external.build_detector('detector3d', 'cluster')
    there = external.build_detector('detector3d', {'name': 'cluster', 'python': sys.executable})
    try:
        want = here.detect(points)
        assert want and there.detect(points) == want
        assert there.detect(points[:0]) == here.detect(points[:0]) == []
    finally:
        there.close()
