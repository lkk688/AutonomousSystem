"""Virtual cameras and the driver for camera simulators, without simulator and networks."""
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest

from ad_stack import se3
from ad_stack.fisheye import FTheta, VirtualRig, looking
from ad_stack.sim_driver import LIDAR_TO_EGO, Driver, RouteMemory, distances

pytest.importorskip('cv2')
WIDE = {'left': (67, (2.3, 0.9, 0.8)), 'front': (0, (1.7, 0, 1.2)), 'right': (-67, (2.3, -0.9, 0.8))}
NARROW = {'rear_left': (151, (1.8, 1, 0.9)), 'rear_right': (-151, (1.8, -1, 0.9))}


def cameras():
    return {n: FTheta(se3.make(looking(yaw), np.array(t, float)), [0, f], (960, 540), (1920, 1080))
            for group, f in ((WIDE, 940), (NARROW, 1570)) for n, (yaw, t) in group.items()}


def test_virtual_cameras_see_points_where_they_are():
    cams = cameras()
    rig = VirtualRig(cams)
    rng = np.random.default_rng(0)
    for yaw in (0, 40, -60, 110, 175, -130):
        a, r = np.radians(yaw), 300.0                          # far away: no parallax between the cameras
        p = np.array([r * np.cos(a), r * np.sin(a), rng.uniform(-20, 20)])
        images = {}
        for n, c in cams.items():                              # one bright spot per real image
            img = np.zeros((1080, 1920, 3), np.uint8)
            uv, ok = c.project((p - c.T[:3, 3]) @ c.T[:3, :3])
            if ok:
                u, v = uv.round().astype(int)
                img[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5] = 255
            images[n] = img
        out, seen = rig.render(images), 0
        for img, K, T in zip(out, rig.intrinsics, rig.cam_to_ego):
            q = K @ ((p - T[:3, 3]) @ T[:3, :3])
            u, v = q[:2] / q[2]
            if q[2] > 0 and 5 < u < 795 and 5 < v < 445:
                spot = np.argwhere(img[..., 0] > 128)
                assert len(spot) and np.linalg.norm(spot.mean(0) - [v, u]) < 3
                seen += 1
        assert seen


def test_virtual_cameras_cover_everything_around():
    rig = VirtualRig(cameras())
    covered = [sum(mask for _, _, mask in parts) for parts in rig.maps]
    assert all(c[225].all() for c in covered)                  # the whole horizon
    assert covered[0].mean() > 0.99 and min(c.mean() for c in covered) > 0.5


def test_route_grows_without_changing_its_beginning():
    def view(x):                                               # what the simulator shows from x on
        s = x + np.arange(20) * 4.2
        return np.c_[s - x, 0.002 * s ** 2 - 0.002 * x ** 2]
    memory = RouteMemory()
    memory.add(view(0), np.eye(4))
    before, length = memory.path.at(30.0), memory.path.length
    for x in (1.0, 9.0, 17.0):
        pose = np.eye(4)
        pose[:2, 3] = x, 0.002 * x ** 2
        memory.add(view(x), pose)
    assert np.allclose(before[:2], memory.path.at(30.0)[:2], atol=0.05) and memory.path.length > length + 8
    assert abs(memory.path.project(0, 0)[1]) < 0.2 and memory.path.project(0, 0)[0] > 5


def test_distances():
    t = np.arange(1, 65) * 0.1
    assert np.isclose(distances(-5.0, 0, None, 10.0, t)[-1], 10.0, atol=0.5)        # stops and stays
    graph = {'plan': np.array([(0, 0), (0.5, 5.0), (1.0, 9.0)])}
    assert np.allclose(distances(0, 0, graph, 10.0, t)[[4, 9, 19]], [5.0, 9.0, 17.0])


@dataclass
class Frame:
    image: np.ndarray
    t_us: int


@dataclass
class Observation:
    t_us: int
    cameras: dict
    ego_history: np.ndarray
    speed_mps: float
    route: np.ndarray
    extra: dict = field(default_factory=dict)


@pytest.fixture
def driver(monkeypatch, tmp_path):
    """A driver whose model always sees the same car, standing at x = 40 in the world."""
    fake = types.ModuleType('cldrive.core.interfaces')
    fake.Plan = lambda **kw: types.SimpleNamespace(**kw)
    for name in ('cldrive', 'cldrive.core'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'cldrive.core.interfaces', fake)
    config = tmp_path / 'd.yaml'
    config.write_text('{scenes: none, plan_with: stack, model: {name: none}, '
                      'stack: {speed_planner: st_dp, path_planner: lane_follow}}')
    frames = []

    class Model:
        car = 1

        def run(self, frame):
            frames.append(frame)
            p = np.linalg.inv(frame['ego_to_global'] @ LIDAR_TO_EGO) @ [40, 0, 0.8, 1]
            box = [*p[:3], 4.5, 1.9, 1.6, np.pi / 2, 0, 0]
            return {'boxes': np.array([box] * self.car).reshape(-1, 9), 'scores': np.ones(self.car),
                    'labels': np.zeros(self.car, int)}
    monkeypatch.setattr('ad_stack.sim_driver.build_model', lambda spec: Model())
    d = Driver(str(config))
    d.frames, d.rigs = frames, {'clipgt-x': VirtualRig(cameras())}
    return d


def drive(d, steps=90, v=9.0):
    """The simulated car follows each plan exactly."""
    xs, x, history = [], 0.0, [(-0.1, -0.9), (0.0, 0.0)]
    blank = {n: np.zeros((270, 480, 3), np.uint8) for n in cameras()}
    for k in range(steps):
        now = round(k * 0.1, 1)
        h = np.array([(1e6 * (t + 5), q - x, 0, 0) for t, q in history[-16:]])
        obs = Observation(int(h[-1, 0]), {n: [Frame(i, int(h[-1, 0]))] for n, i in blank.items()}, h, v,
                          np.c_[np.arange(20) * 4.2, np.zeros(20)], {'scene_id': 'clipgt-x'})
        plan = d.act(obs)
        v, x = plan.xy[0, 0] / 0.1, x + plan.xy[0, 0]
        history.append((now + 0.1, x))
        xs.append(x)
    return np.array(xs)


def test_driver_stops_behind_a_standing_car_and_passes_without_one(driver):
    xs = drive(driver, 150)
    assert 22 < xs[-1] < 40 - 2.25 - 3.9 and xs[-1] - xs[-5] < 0.2
    poses = [f['ego_to_global'][0, 3] for f in driver.frames]
    assert np.allclose(poses[1:], xs[:-1], atol=0.02)                    # knows where it is
    driver.reset({})
    driver.model.car = 0
    assert drive(driver, 60)[-1] > 40


def test_recorded_drive_can_be_drawn(driver, tmp_path):
    from ad_stack.draw_sim import draw
    driver.out = str(tmp_path)
    drive(driver, 3)
    files = sorted(tmp_path.glob('ad_stack/x/*.npz'))
    assert len(files) == 3
    picture = draw(np.load(files[-1]))
    assert picture.shape[0] == 900 and (picture == (80, 200, 255)).all(-1).sum() > 100    # the box of the car


def test_predicted_motion_reaches_the_tracks(driver):
    boxes = np.array([[0.0, 20, -1, 4.5, 1.9, 1.6, np.pi / 2, 0, 0]])             # 20 m ahead, LiDAR axes
    way = np.c_[-np.arange(1, 13) * 1.0, np.full(12, 20.0)][None]                 # moves to the left
    driver.result = {'boxes': boxes, 'scores': np.ones(1), 'labels': np.zeros(1, int), 'futures': way}
    for _ in range(4):
        tracks = driver.objects(0.1)
    x, y = (float(v[0]) for v in tracks[0].motion([2.0])[:2])
    assert abs(x - 20.94) < 0.1 and abs(y - 4.0) < 0.1
