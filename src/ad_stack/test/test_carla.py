"""What surrounds CARLA: calibration, recorded drives and the metric. CARLA itself is not needed."""
import json

import numpy as np
import pytest
from ad_stack import se3
from ad_stack.carla_data import LIDAR_TO_EGO, CarlaDrive
from ad_stack.carla_record import inside
from ad_stack.carla_world import FLIP, Camera, Grid, Rig, to_rotation
from ad_stack.evaluate_carla import average_precision, boxes_of, score
from ad_stack.geometry import Box
from ad_stack.rig import ELEVATIONS


def carla_matrix(pitch, yaw, roll):
    """Rotation of carla.Transform.get_matrix()."""
    (cp, cy, cr), (sp, sy, sr) = np.cos(np.radians([pitch, yaw, roll])), np.sin(np.radians([pitch, yaw, roll]))
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr], [sp, -cp * sr, cp * cr]])


@pytest.mark.parametrize('rpy', [(0, 0, 90), (5, -10, 30), (-4, 29, -93), (1, 2, 179)])
def test_angles_for_carla(rpy):
    T = se3.from_rpy(1, 2, 3, *rpy)
    assert np.allclose(carla_matrix(*to_rotation(T)), (FLIP @ T @ FLIP)[:3, :3], atol=1e-9)


def test_rigs_load_and_can_share_a_car():
    both = Rig.load('mkz+nuscenes')
    assert len(both.lidars) == 6 and len(both.cameras) == 12 and both.cameras[0].name == 'mkz/CAM_FRONT'
    with pytest.raises(ValueError, match='mkz'):
        Rig.load('mkx')


def test_a_camera_is_cut_from_a_larger_picture():
    c = Camera.read('c', {'pose': [0] * 6, 'size': [1670, 900], 'focal': 1380, 'centre': [800, 300]})
    (w, h), left, top = c.margins
    assert w / 2 - left == 800 and h / 2 - top == 300 and w - left >= 1670 and h - top >= 900
    assert np.allclose(c.optical[:3, 2], [1, 0, 0]) and np.allclose(c.optical[:3, 1], [0, 0, -1])      # ahead, down


@pytest.mark.parametrize('model', ELEVATIONS)
def test_uneven_lidars_are_taken_from_a_finer_grid(model):
    want, grid = np.sort(ELEVATIONS[model]), Grid(ELEVATIONS[model])
    have = np.sort((grid.high - np.arange(grid.channels) * (grid.high - grid.low) / (grid.channels - 1))[grid.keep])
    assert all(np.abs(have - e).min() < 0.18 for e in want) and len(have) > 0.85 * len(want)


def test_points_on_the_road_do_not_hit_a_car():
    box, pose = Box(10, 0, 0.3, 4.5, 1.8, 1.5, z=0.75), np.eye(4)
    assert inside(np.array([[10, 0, 0.02], [10, 0, 0.1]]), box, pose) == 0
    assert inside(np.array([[10, 0, 0.8], [11, 0.2, 1.2], [14, 0, 1]]), box, pose) == 2


def test_average_precision():
    truth = np.array([[10, 0, 1, 0], [20, 5, 1, 0], [30, 0, 0, 0], [5, 5, 1, 1]], float)      # x, y, counts, kind
    good = np.array([[10.1, 0, .9, 0], [20, 5.2, .8, 0]])
    assert average_precision([(good, truth)], 'vehicle', 0.5) > 0.99
    assert average_precision([(np.r_[good, [[30, 0, .95, 0]]], truth)], 'vehicle', 0.5) > 0.99     # does not count
    assert average_precision([(np.r_[good, [[40, 9, .95, 0]]], truth)], 'vehicle', 0.5) < 0.8      # a false one does
    assert average_precision([(good[:1], truth)], 'vehicle', 0.5) < 0.6
    assert average_precision([(good[:0], truth)], 'vehicle', 0.5) == 0
    assert np.isnan(average_precision([(good, truth)], 'cyclist', 0.5))
    assert score([(good, truth)])['vehicle'] > 99


@pytest.fixture
def drive(tmp_path):
    """Two frames of a car that drives 1 m per frame past a pole at x = 20 m, seen in two steps per frame."""
    (tmp_path / 'frames').mkdir()
    poses, steps, times = [], [], []
    for k in range(2):
        rows = []
        for j in range(2):
            x = k + 0.5 * (j + 1)
            steps.append(se3.from_rpy(x, 0, 0, 0, 0, 0))
            times.append(0.1 * k + 0.05 * (j + 1))
            rows.append([20 - x, 3, 1, 0.9, 0])
        poses.append(steps[-1])
        np.savez(tmp_path / 'frames' / f'{k:05d}.npz', points=np.array(rows, np.float32),
                 step=np.array([0, 1], np.uint8), boxes=np.array([[20, 3, 1, 4, 2, 1.5, 0.5, 1, 0, 7]], float),
                 labels=np.array(['truck']), hits=np.array([12]))
    np.savez(tmp_path / 'motion.npz', pose=np.stack(poses), steps=np.stack(steps), step_time=times, time=times[1::2])
    meta = {'rig': 'mkz+nuscenes', 'lidars': [{'name': 'mkz/top'}, {'name': 'nuscenes/top'}],
            'cameras': {'mkz/CAM_FRONT': {}}, 'parked': [[30, 0, 1, 4, 2, 1.5, 0, 'car']]}
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    return str(tmp_path)


def test_points_are_freed_from_the_motion(drive):
    d = CarlaDrive(drive, 'mkz')
    assert np.allclose(d.points(1)[:, :3], [[18, 3, 1]] * 2)                     # the pole stands in one place
    f = d.surround(1, images=False)
    world = se3.apply(f['ego_to_global'] @ LIDAR_TO_EGO, f['points'][:, :3].astype(float))
    assert np.allclose(world, [[20, 3, 1]] * 4, atol=1e-5) and list(f['sweep_sizes']) == [2, 2]
    assert len(CarlaDrive(drive, 'nuscenes').points(1)) == 0
    with pytest.raises(ValueError, match='not with'):
        CarlaDrive(drive, 'other')


def test_true_objects_are_in_the_axes_of_the_car(drive):
    truck, parked = CarlaDrive(drive).objects(1)
    assert (truck.x, truck.y, truck.label, truck.score) == (18, 3, 'vehicle', 1.0)
    assert (parked.x, parked.score) == (28, 0.0)                                 # belongs to the map: does not count
    assert CarlaDrive(drive).objects(1, min_hits=20)[0].score == 0


def test_reflectivity_depends_on_the_thing():
    from ad_stack.reflectivity import reflect
    rng = np.random.default_rng(0)
    car = np.c_[rng.uniform(8, 12, 4000), rng.uniform(-.9, .9, 4000), rng.uniform(.5, 1.4, 4000)]
    road, wall = car * [1, 1, 0] + [0, 5, 0], car + [0, 9, 0]
    things = [(10, 0, .75, 4, 1.8, 1.5, 0, 'vehicle', n) for n in range(40)]
    for like, most in (('nuscenes', 120), ('kitti', 1)):
        paint = [np.median(reflect(np.r_[car, road, wall], [t], like)[:4000]) for t in things]
        other = reflect(np.r_[car, road, wall], things[:1], like)
        assert np.median(paint) < 0.5 * np.median(other[8000:]) and np.ptp(paint) > 0.1 * most
        assert other.min() >= 0 and other.max() <= most
    assert np.allclose(reflect(car, things[:1], seed=3), reflect(car, things[:1], seed=3))
    with pytest.raises(ValueError, match='kitti'):
        reflect(car, [], 'waymo')


def test_the_guard_sees_what_the_network_does_not():
    from ad_stack.modules.perception import CorridorGuard
    rng = np.random.default_rng(0)
    back = np.c_[rng.normal(10, .02, 300), rng.uniform(-1.2, 1.2, 300), rng.uniform(.1, 3, 300)]        # of a truck
    road = np.c_[rng.uniform(5, 30, 500), rng.uniform(-3, 3, 500), rng.normal(0, .03, 500)]
    wall = np.c_[rng.uniform(5, 30, 500), np.full(500, 2.5), rng.uniform(0, 3, 500)]
    guard = CorridorGuard()
    assert guard.add(np.r_[road, wall], []) == []
    (b,) = guard.add(np.r_[road, wall, back], [])
    assert abs(b.x - b.length / 2 - 10) < 0.2 and 1.8 < b.width < 2.4
    assert len(guard.add(np.r_[road, back], [Box(13.5, 0, 0, 7, 2.5)])) == 1                            # already known
    turn = np.c_[10 * np.sin(np.linspace(0, 1.5, 40)), 10 - 10 * np.cos(np.linspace(0, 1.5, 40))]
    assert guard.add(np.r_[road, back], [], turn) == []                                                  # we turn away
    assert len(guard.add(np.r_[road, back], [], np.c_[np.arange(0, 30, 0.5), np.zeros(60)])) == 1


def test_the_guard_follows_a_road_that_rises():
    from ad_stack.modules.perception import CorridorGuard
    rng = np.random.default_rng(0)
    x, y = rng.uniform(5, 30, 1500), rng.uniform(-3, 3, 1500)
    hill = np.c_[x, y, 0.025 * (x - 5) + rng.normal(0, .02, 1500)]                                      # 0.6 m at 30 m
    assert CorridorGuard().add(hill, []) == []
    for at in (8, 15, 25):
        back = np.c_[rng.normal(at, .02, 300), rng.uniform(-1.2, 1.2, 300), rng.uniform(.6, 3, 300)]
        (b,) = CorridorGuard().add(np.r_[hill[x < at], back], [])
        assert abs(b.x - b.length / 2 - at) < 0.2
        (b,) = CorridorGuard().add(back, [])                                                             # no road seen
        assert abs(b.x - b.length / 2 - at) < 0.2


def test_where_the_other_car_touches():
    from ad_stack.carla_drive import contact
    frame = type('F', (), {'pose': np.eye(4)})
    assert contact(frame, [Box(8.2, 0.5, 0, 8.4, 3.0)]) == 'front'
    assert contact(frame, [Box(-4.9, -1.0, 0, 7.0, 2.9), Box(20, 0, 0, 4, 2)]) == 'rear'
    assert contact(frame, [Box(1.0, 2.2, 1.57, 2.0, 3.0)]) == 'side'
    assert contact(frame, [Box(20, 0, 0, 4, 2)]) == 'unknown'


def test_results_of_surround_models():
    box = np.array([[0.0, 10, -1, 4, 2, 1.5, np.pi / 2, 0, 0]])                  # ahead, in the axes of the LiDAR
    (x, y, s, kind, yaw, *_), = boxes_of({'boxes': box, 'scores': [0.7], 'labels': [0]})
    assert np.allclose([x, y, s, kind, yaw], [10.94, 0, 0.7, 0, 0], atol=1e-6)
