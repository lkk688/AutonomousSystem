"""Bookkeeping around the TensorRT engines, with stand-ins for the engines themselves."""
import sys
import types

import numpy as np

from ad_stack import se3
from ad_stack.modules.lanes import ClrNet
from ad_stack.modules.surround import StreamPetrEngine


class FakeImages:
    def max_shape(self, name):
        return 6, 320, 800, 3

    def run(self, images):
        assert images.shape == (6, 320, 800, 3) and images.dtype == np.uint8


class FakeHead:
    """Finds one car at a fixed place in front of the LiDAR and notes what the memory holds."""

    def run(self, **inputs):
        self.inputs = inputs
        scores, boxes = np.full((1, 900, 10), 1e-3, np.float32), np.zeros((1, 900, 10), np.float32)
        scores[0, 7, 0], boxes[0, 7, :3], boxes[0, 7, 6:] = 0.9, (10, 2, 0), (1, 0, 3, 0)
        return scores, boxes, np.full((1, 900, 256), 5, np.float32)


def test_streampetr_engine_moves_its_memory_with_the_car():
    model = StreamPetrEngine.__new__(StreamPetrEngine)
    model.images, model.head, model.start = FakeImages(), FakeHead(), np.ones((256, 3))
    model.order, model.max_objects = np.arange(10), 300
    model.memory_interval, model.scene, model.past = 0.5, None, []
    frame = {'images': np.zeros((6, 900, 1600, 3), np.uint8), 'scene': 'a',
             'intrinsics': np.tile(np.array([[1000., 0, 800], [0, 1000, 450], [0, 0, 1]]), (6, 1, 1)),
             'cam_to_lidar': np.tile(np.eye(4), (6, 1, 1)), 'lidar_to_ego': np.eye(4)}
    for i in range(7):                                     # 10 Hz, 1 m forward per frame
        pose = se3.make(np.eye(3), np.array([1000. + i, 0, 0]))
        out = model.run({**frame, 'ego_to_global': pose, 'time': 1.6e9 + 0.1 * i})
        seen = model.head.inputs
        if i == 0:
            assert np.allclose(seen['points'][0, :256], 1) and not seen['embedding'].any()
    assert out['labels'][0] == 0 and np.allclose(out['boxes'][0, [0, 1, 6, 7]], [10, 2, np.pi / 2, 3])
    # The memory of 0.5 s ago: the same car is now 5 m closer.
    assert np.allclose(seen['points'][0, 0], [5, 2, 0]) and np.allclose(seen['age'][0, 0], 0.5)
    assert np.allclose(seen['motion'][0, 0, :3, 3], [-5, 0, 0]) and seen['embedding'][0, 0, 0] == 5
    assert all(len(seen[k][0]) == 1024 for k in ('points', 'age', 'motion', 'velocity', 'embedding'))
    # Images: half size, and the lower 320 rows of 450.
    K = np.linalg.inv(np.linalg.inv(frame['cam_to_lidar'][0]) @ seen['image_to_lidar'][0, 0])
    assert np.allclose(K[:2, :3], [[500, 0, 400], [0, 500, 95]])
    model.run({**frame, 'scene': 'b', 'ego_to_global': np.eye(4), 'time': 1.6e9 + 1})
    assert not model.head.inputs['embedding'].any()        # a new scene starts empty


def test_clrnet_uses_an_engine_when_the_weights_are_one(tmp_path, monkeypatch):
    class Engine:
        def __init__(self, path):
            assert path.endswith('lanes.engine')

        def run(self, image):
            assert image.shape == (1, 3, 320, 800) and image.dtype == np.float32
            out = np.zeros((1, 192, 75), np.float32)
            out[0, 0] = np.r_[0.9, 0.0, 0.8, np.full(72, 0.5)]
            return [out]
    monkeypatch.setitem(sys.modules, 'ad_stack.nn.trt', types.SimpleNamespace(Engine=Engine))
    (tmp_path / 'lanes.engine').write_bytes(b'')
    lanes = ClrNet(str(tmp_path / 'lanes.engine')).detect(np.zeros((590, 1640, 3), np.uint8))
    assert len(lanes) == 1 and np.allclose(lanes[0].points[:, 0], 820, atol=2)
