import numpy as np
import pytest

from ad_stack import se3
from ad_stack.surround_input import FrameBuilder, PoseBuffer

MOUNT = se3.from_rpy(1.0, 0.0, 1.8, 0, 0, -90)
WORLD = np.random.default_rng(0).uniform([-40, -40, 0], [40, 40, 3], (500, 3))


def pose(t):
    return se3.from_rpy(8.0 * t, 0.5 * t, 0, 0, 0, 20 * t)


def cloud(t):
    xyz = se3.apply(se3.inv(pose(t) @ MOUNT), WORLD)
    return np.c_[xyz, np.full(len(xyz), 7.0)]


def drive(builder, times, step=0.02):
    for t in np.arange(times[0], times[-1] + step, step):
        builder.add_pose(t, pose(t))
    for t in times:
        builder.add_cloud(t, cloud(t))


def test_pose_buffer_interpolates_and_forgets():
    b = PoseBuffer(seconds=1.0, tolerance=0.1)
    assert b.at(0.0) is None
    for t in (0.2, 0.0, 0.1):                              # any order
        b.add(t, pose(t))
    assert np.allclose(b.at(0.05), pose(0.05), atol=2e-3)
    assert np.array_equal(b.at(0.25), pose(0.2)) and b.at(0.4) is None
    b.add(5.0, pose(5.0))
    assert b.times == [5.0]
    b.add(1.0, pose(1.0))                                  # a replay started again
    assert b.times == [1.0]


def test_earlier_clouds_line_up_with_the_newest():
    b = FrameBuilder(MOUNT, sweeps=3)
    times = np.arange(10) * 0.05
    drive(b, times)
    f = b.frame()
    assert len(f['sweep_sizes']) == 4 and f['time'] == times[-1]
    n = len(WORLD)
    assert np.array_equal(f['points'][:n, 4], np.zeros(n))
    truth = cloud(times[-1])[:, :3]
    k = f['sweep_sizes'][0]
    for i, size in enumerate(f['sweep_sizes'][1:], 1):
        part = f['points'][k:k + size]
        k += size
        assert np.allclose(part[:, 4], 0.05 * i, atol=1e-6)
        old = cloud(times[-1 - i])
        far = (np.abs(old[:, :2]) >= 1).any(1)
        assert np.abs(part[:, :3] - truth[far]).max() < 2e-3


def test_history_is_limited_and_restarts():
    b = FrameBuilder(MOUNT, sweeps=10, history=0.25)
    drive(b, np.arange(10) * 0.1)
    assert len(b.frame()['sweep_sizes']) == 3              # now, 0.1 s and 0.2 s ago
    first = b.frame()['scene']
    drive(b, [100.0])
    f = b.frame()
    assert f['scene'] != first and len(f['sweep_sizes']) == 11 and not f['points'][:, 4].any()


def test_closest_image_and_camera_motion():
    b = FrameBuilder(MOUNT, ['A', 'B'], slop=0.06)
    drive(b, np.arange(5) * 0.1)
    assert 'A' in b.missing(0.4) and b.frame() is None
    K, mount = np.diag([500.0, 500, 1]), se3.from_rpy(1.5, 0, 1.6, -90, 0, -90)
    for c in 'AB':
        b.set_camera(c, K, mount)
        for t, v in ((0.30, 1), (0.38, 2)):
            b.add_image(c, t, np.full((4, 6, 3), v, np.uint8))
    f = b.frame()
    assert (f['images'] == 2).all() and f['images'].shape == (2, 4, 6, 3)
    truth = se3.inv(pose(0.4) @ MOUNT) @ pose(0.38) @ mount
    assert np.allclose(f['cam_to_lidar'][0], truth, atol=1e-3)
    b.add_cloud(0.5, cloud(0.5))
    b.add_pose(0.5, pose(0.5))
    assert b.missing(0.5) == ['A image', 'B image']        # both are too old now


def test_latest_complete_cloud_is_used_when_poses_are_late():
    b = FrameBuilder(MOUNT)
    drive(b, np.arange(5) * 0.1)
    b.add_cloud(0.5, cloud(0.5))                           # its pose has not arrived yet
    assert b.missing(0.5) == ['vehicle pose'] and b.frame() is None
    clouds = b.latest(after=0.3)
    assert clouds[-1][0] == pytest.approx(0.4) and b.frame(clouds)['time'] == clouds[-1][0]
    assert b.latest(after=0.4) is None
    b.add_pose(0.5, pose(0.5))
    assert b.latest(after=0.4)[-1][0] == 0.5


def test_jpeg_images_stay_compressed():
    b = FrameBuilder(MOUNT, ['A', 'B'])
    drive(b, [0.0, 0.05])
    for c, data in (('A', b'first'), ('B', b'second!')):
        b.set_camera(c, np.eye(3), np.eye(4))
        b.add_image(c, 0.05, data)
    f = b.frame()
    assert f['jpeg_sizes'].tolist() == [5, 7] and f['jpeg'].tobytes() == b'firstsecond!'
    assert 'images' not in f


def test_scaling_on_the_gpu_matches_pillow():
    torch = pytest.importorskip('torch')
    from PIL import Image

    from ad_stack.nn.bev_ops import scale_images
    y, x = np.mgrid[:900, :1600]
    img = np.stack([(127 + 120 * np.sin(x / 9 + c) * np.cos(y / 13)) for c in range(3)], 2)
    img = img.astype(np.uint8)
    out, T = scale_images(torch.from_numpy(img).permute(2, 0, 1)[None], 0.48, (256, 704))
    ref = np.asarray(Image.fromarray(img).resize((768, 432)).crop((32, 176, 736, 432)))
    assert np.abs(out[0].permute(1, 2, 0).numpy() - ref).max() <= 1
    assert np.allclose(T[:2, 3], [-32, -176])


def test_gpu_images_and_unmerged_clouds():
    b = FrameBuilder(np.eye(4), ['A'], merge=False)
    b.set_camera('A', np.eye(3), np.eye(4))
    for t in (0.0, 0.1, 0.2):
        b.add_pose(t, np.eye(4))
        b.add_cloud(t, np.full((3, 4), 5.0))
    image = object()                                       # stands for a tensor on the GPU
    b.add_image('A', 0.2, image)
    frame = b.frame()
    assert frame['gpu_images'] == [image] and frame['sweep_sizes'].tolist() == [3]
