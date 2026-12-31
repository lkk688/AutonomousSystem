import numpy as np
import pytest

from ad_stack import modules, se3  # noqa: F401
from ad_stack.datasets import SimCity
from ad_stack.evaluate_slam import align, relative_error
from ad_stack.modules.loop_closure import ScanContext
from ad_stack.modules.registration import PointMap, downsample
from ad_stack.registry import available, build
from ad_stack.rig import load_rig
from ad_stack.slam import PoseGraph, Slam, deskew


def room(rng, n=6000):
    """Ground and four walls at different distances."""
    xy = rng.uniform(-15, 15, (n, 2))
    z = rng.uniform(0, 5, n)
    k = n // 5
    pts = np.c_[xy, z]
    pts[:k, 2] = 0
    pts[k:2 * k, 0], pts[2 * k:3 * k, 0] = 15, -13
    pts[3 * k:4 * k, 1], pts[4 * k:, 1] = 14, -12
    return pts + rng.normal(0, 0.01, (n, 3))


def test_se3_exp_log_inverse_and_adjoint():
    rng = np.random.default_rng(0)
    for scale in (1e-8, 1.0):
        xi, eta = rng.normal(size=(2, 6)) * scale
        T = se3.exp(xi)
        assert se3.log(T) == pytest.approx(xi, abs=1e-9)
        assert T @ se3.inv(T) == pytest.approx(np.eye(4), abs=1e-12)
        assert se3.exp(se3.adjoint(T) @ eta) == pytest.approx(T @ se3.exp(eta) @ se3.inv(T))


def test_constant_velocity_prediction_stays_a_rotation():
    a, b = np.eye(4), se3.exp([1, 0, 0, 0, 0, 0.02])
    for _ in range(200):
        a, b = b, se3.normalize(b @ se3.inv(a) @ b)
    assert b[:3, :3] @ b[:3, :3].T == pytest.approx(np.eye(3), abs=1e-9)


@pytest.mark.parametrize('name', available('registration'))
@pytest.mark.parametrize('origin', [0.0, 3000.0])
def test_registration_recovers_the_pose(name, origin):
    rng = np.random.default_rng(1)
    shift = se3.make(np.eye(3), [origin, -origin, 0])
    target = PointMap(0.4)
    target.add(se3.apply(shift, room(rng, 20000)))
    true = shift @ se3.from_rpy(0.4, -0.3, 0.05, 0.5, -0.5, 3.0)
    source = se3.apply(se3.inv(true), se3.apply(shift, room(rng)))
    est = build('registration', name).align(source, target, shift, 2.0)
    err = se3.inv(true) @ est
    assert np.linalg.norm(err[:3, 3]) < 0.08 and np.degrees(se3.angle(err)) < 0.4


def test_deskew_removes_motion_distortion():
    rng = np.random.default_rng(0)
    world, times = room(rng, 2000), rng.uniform(0, 1, 2000)
    motion = se3.exp([1.0, 0, 0, 0, 0, 0.05])
    xi = se3.log(motion)
    seen = np.array([se3.apply(se3.inv(se3.exp(xi * (t - 0.5))), p[None])[0]
                     for p, t in zip(world, times)])
    assert np.abs(seen - world).max() > 0.5
    assert np.abs(deskew(seen, times, motion) - world).max() < 0.06


def test_scan_context_recognises_a_place_after_turning():
    rng = np.random.default_rng(0)
    places = [room(rng) * [1, 1, s] + [dx, 0, 0] for s, dx in ((1, 0), (0.3, 6), (2, -7))]
    sc = ScanContext(min_gap=1, max_range=30, threshold=0.3)
    for p in places:
        sc.add(p, np.eye(4))
    turned = se3.apply(se3.inv(se3.from_rpy(0, 0, 0, 0, 0, 90)), places[0])
    sc.add(turned, np.eye(4))
    (index, yaw), = sc.find()
    assert index == 0 and np.degrees(yaw) == pytest.approx(90, abs=7)


def test_pose_graph_spreads_the_loop_error():
    rng = np.random.default_rng(0)
    step = se3.from_rpy(1, 0, 0, 0, 0, 9)                   # 40 steps make a circle
    true = [np.linalg.matrix_power(step, k) for k in range(41)]
    graph, est = PoseGraph(), [np.eye(4)]
    for k in range(40):
        noisy = step @ se3.exp(rng.normal(0, 0.01, 6) + [0, 0, 0, 0, 0, 0.004])
        graph.add(k, k + 1, noisy, 100.0)
        est.append(est[-1] @ noisy)

    def error(p):
        return np.mean([np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(p, true)])
    graph.add(0, 40, true[40], 100.0, robust=True)
    assert error(graph.optimize(est)) < 0.5 * error(est)


def test_inconsistent_loops_are_rejected():
    slam = Slam()
    slam.key_poses = [se3.from_rpy(2.0 * k, 0, 0, 0, 0, 0) for k in range(100)]
    true = se3.from_rpy(20, 0, 0, 0, 0, 0)
    assert slam._consistent(80, 90, true @ se3.from_rpy(1, 0, 0, 0, 0, 0))
    assert not slam._consistent(0, 90, np.eye(4))            # claims 180 m never happened


def test_metrics():
    true = [se3.from_rpy(x, 0, 0, 0, 0, 0) for x in np.arange(0, 200, 1.0)]
    est = [se3.from_rpy(1.01 * T[0, 3], 0, 0, 0, 0, 0) for T in true]
    assert relative_error(est, true)[0] == pytest.approx(1.0, abs=0.02)
    p = np.random.default_rng(0).normal(size=(20, 3))
    T = se3.from_rpy(1, 2, 3, 10, 20, 30)
    assert align(p, se3.apply(T, p)) == pytest.approx(T)


@pytest.mark.parametrize('rig', ['mkz_venus', 'mkz_mercury_1'])
def test_mkz_rig_matches_the_vehicle(rig):
    lidars = load_rig(rig)
    tilt = sorted(np.degrees(np.arccos(x.pose[2, 2])) for x in lidars)
    assert len(lidars) == 5 and tilt[2] < 5 and tilt[3] > 25          # two pucks tilt ~30 deg
    outer = [x for x in lidars if np.degrees(np.arccos(x.pose[2, 2])) > 25]
    assert all(np.sign(x.pose[1, 2]) == np.sign(x.pose[1, 3]) for x in outer)   # outwards


def test_simulated_road_is_closed():
    road = SimCity(frames=1).road
    assert np.linalg.norm(road.xy[-1] - road.xy[0]) < 0.05
    assert road.yaw[-1] - road.yaw[0] == pytest.approx(2 * np.pi, abs=0.02)


def test_slam_on_the_simulated_rig():
    data = SimCity(frames=70, azimuths=300)
    slam = Slam()
    for pts, times, _ in data:
        slam.process(pts, times)
    true = se3.inv(data.poses[0]) @ data.poses[-1]
    assert np.linalg.norm(true[:3, 3]) > 30
    assert np.linalg.norm(slam.trajectory()[-1][:3, 3] - true[:3, 3]) < 0.5


def test_unknown_option_is_reported():
    with pytest.raises(ValueError, match='Unknown slam entries'):
        Slam({'registraton': 'ndt'})


def test_downsample_keeps_one_point_per_voxel():
    pts = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [-0.1, 0.1, 0.1]])
    assert len(downsample(pts, 1.0)) == 2
