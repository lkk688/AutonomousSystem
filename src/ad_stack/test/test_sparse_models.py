"""Parts that let recent models run without their compiled extensions, and the planning metric."""
import numpy as np
import pytest

from ad_stack import nuscenes_data, rotated
from ad_stack.external import expand

torch = pytest.importorskip('torch')


def test_sampling_equals_the_plain_formula():
    from ad_stack.nn.mmcv1 import deformable_aggregation
    torch.manual_seed(0)
    B, N, P, cams, groups, C = 2, 7, 5, 6, 4, 32
    sizes = [(16, 44), (8, 22)]
    maps = [torch.randn(B * cams, C, h, w) for h, w in sizes]
    points = torch.rand(B, N, P, cams, 2) * 3 - 1          # many outside, some just at the border
    weights = torch.rand(B, N, P, cams, len(sizes), groups)
    inside = ((points > 0) & (points < 1)).all(-1)[..., None, None]
    want = 0
    for s, m in enumerate(maps):
        grid = points.permute(0, 3, 1, 2, 4).reshape(B * cams, N, P, 2) * 2 - 1
        x = torch.nn.functional.grid_sample(m, grid, align_corners=False)
        w = (weights * inside)[..., s, :].permute(0, 3, 4, 1, 2).reshape(B * cams, groups, 1, N, P)
        want = want + (x.view(B * cams, groups, C // groups, N, P) * w).sum(-1).view(B, cams, C, N)
    packed = torch.cat([m.flatten(2).transpose(1, 2) for m in maps], 1).view(B, cams, -1, C)
    shapes = torch.tensor(sizes).expand(cams, -1, -1)
    got = deformable_aggregation(packed, shapes, None, points, weights)
    assert torch.allclose(got, want.sum(1).transpose(1, 2), atol=1e-5)


def test_flash_attention_mask_marks_used_keys():
    from ad_stack.nn.mmcv1 import FlashAttention
    torch.manual_seed(0)
    net = FlashAttention(16, 2).eval()
    q, k = torch.randn(2, 1, 16), torch.randn(2, 4, 16)
    used = torch.tensor([[True, True, False, False], [False] * 4])
    out = net(q, k, k, key_padding_mask=used)
    assert torch.allclose(out[:1], net(q[:1], k[:1, :2], k[:1, :2]), atol=1e-6)
    assert torch.allclose(out[1], q[1] + net.attn.out_proj.bias, atol=1e-6)   # nothing to attend to


def test_window_products():
    from ad_stack.nn import sparse_ops
    torch.manual_seed(0)
    k, v, q = torch.randn(3, 9, 2, 4)
    counts, offsets = torch.tensor([4, 5]), torch.tensor([0, 4])
    kv = sparse_ops.matmul_kv(k, v, offsets, counts)
    assert torch.allclose(kv[1, 0], k[4:, 0].T @ v[4:, 0], atol=1e-5)
    out = sparse_ops.matmul_qc(q, kv, offsets, counts)
    assert torch.allclose(out[6, 1], q[6, 1] @ kv[1, 1], atol=1e-5)
    index = torch.tensor([0, 2, 2])
    x = torch.tensor([[1.0], [2.0], [4.0]])
    assert sparse_ops.scatter_mean(x, index)[:, 0].tolist() == [1, 0, 3]
    assert sparse_ops.scatter_max(x, index)[0][:, 0].tolist() == [1, 0, 4]


def test_corner_check():
    from ad_stack.nn.bev_ops import corners_in_box
    box = torch.tensor([[0, 0, 0, 4, 2, 1, 0.0]] * 3)
    other = torch.tensor([[2.5, 0, 0, 2, 1, 1, 0.0], [4, 0, 0, 2, 1, 1, 0.0],
                          [2.6, 0, 0, 1, 1, 1, np.pi / 4]])
    assert corners_in_box(box, other).tolist() == [True, False, True]


def test_suppression_keeps_the_best_of_each_group():
    b = np.array([[0, 0, 4, 2, 0], [0.2, 0, 4, 2, 0.05], [10, 0, 4, 2, 0], [0, 5, 4, 2, 1.0]])
    assert rotated.nms(b, np.array([0.5, 0.9, 0.3, 0.4]), 0.2).tolist() == [1, 3, 2]


def drive(steps=8, speed=2.0, turn=0.0):
    index = []
    for k in range(steps):
        T = np.eye(4)
        T[:3, 3] = [speed * k, turn * k * k, 0]
        index.append({'token': str(k), 'scene': 'a', 'ego_to_global': T, 'lidar_to_ego': np.array(
            [[0, 1, 0, 1.0], [-1, 0, 0, 0], [0, 0, 1, 1.8], [0, 0, 0, 1]])})   # like nuScenes
    return index


def test_future_path_and_command():
    path, complete = nuscenes_data.future_path(drive(), 0)
    assert complete and np.allclose(path[:, 0], [2, 4, 6, 8, 10, 12]) and np.allclose(path[:, 1], 0)
    assert nuscenes_data.command(path) == 'straight'
    assert nuscenes_data.command(nuscenes_data.future_path(drive(turn=0.2), 0)[0]) == 'left'
    assert nuscenes_data.command(nuscenes_data.future_path(drive(turn=-0.2), 0)[0]) == 'right'
    assert not nuscenes_data.future_path(drive(), 5)[1]


class Nusc:
    """One car that stands on the road 8 m ahead of the start."""

    def get(self, table, token):
        if table == 'sample':
            return {'anns': ['car']}
        return {'num_lidar_pts': 5, 'translation': [8.0, 3.0, 1.0], 'size': [2.0, 4.0, 1.5],
                'rotation': [1, 0, 0, 0]}


def test_planning_metric():
    pytest.importorskip('shapely')
    pytest.importorskip('pyquaternion')
    index = drive()
    metric = nuscenes_data.PlanningMetric(Nusc(), index)
    truth = nuscenes_data.future_path(index, 0)[0]
    assert metric({'0': truth}) == pytest.approx({k: 0 for k in metric({'0': truth})}, abs=1e-9)
    out = metric({'0': truth + [0, 3.0]})                  # drives through the car
    assert out['L2_avg_m'] == pytest.approx(3.0) and out['collision_3s_%'] > 0
    assert metric({'5': truth}) == {}                      # too close to the end of the scene


def test_expand_default(monkeypatch):
    monkeypatch.delenv('AD_TEST_X', raising=False)
    assert expand({'python': '${AD_TEST_X:-}'}) == {'python': ''}
    monkeypatch.setenv('AD_TEST_X', '/bin/x')
    assert expand('${AD_TEST_X:-}/y') == '/bin/x/y'


def test_each_frame_continues_from_the_memory_half_a_second_earlier():
    from ad_stack.modules.surround import Sparse4D

    class InstanceBank:
        def reset(self):
            self.seen, self.count = [], torch.zeros(1, dtype=torch.long)
    bank, model = InstanceBank(), Sparse4D.__new__(Sparse4D)
    model.torch, model.memory_interval = torch, 0.5
    model._memories = lambda: [bank]
    model._reset()

    def frame(time):                                       # what run() does around the network
        model._recall(time)
        bank.seen.append(time)
        bank.count += 1                                    # in place, like the original code
        model.past.append((time, model._state()))
        return list(bank.seen), int(bank.count)
    out = [frame(round(0.1 * k, 1)) for k in range(12)]
    assert out[1] == ([0.1], 1)                            # nothing is old enough yet
    assert out[11] == ([0.1, 0.6, 1.1], 3) and out[10] == ([0.0, 0.5, 1.0], 3)
    model.memory_interval = 0                              # simply goes on from the last frame
    assert frame(1.2)[0] == [0.1, 0.6, 1.1, 1.2]
