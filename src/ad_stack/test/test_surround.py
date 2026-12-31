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
