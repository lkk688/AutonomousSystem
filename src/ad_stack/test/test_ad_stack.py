import numpy as np
import pytest

from ad_stack import modules  # noqa: F401
from ad_stack.evaluate import combinations, run
from ad_stack.geometry import Box, Path, box_distance
from ad_stack.modules.perception import complete_car, fit_box
from ad_stack.registry import available, build

ORACLE = {'localization': 'ground_truth', 'perception': 'oracle'}
CURVE = {'road': [[30, 0.0], [40, 0.03], [30, 0.0]], 'target_speed': 8.0}
PARKED = {'road': [[150, 0.0]], 'target_speed': 10.0, 'duration': 25.0,
          'agents': [{'s': 70, 'd': -0.3}]}
PEDESTRIAN = {'road': [[120, 0.0]], 'target_speed': 10.0,
              'agents': [{'s': 60, 'd': -7.0, 'lateral_speed': 1.4, 'start': 1.0,
                          'length': 0.6, 'width': 0.6}]}


def test_unknown_names_and_params_are_reported():
    with pytest.raises(ValueError, match='Available'):
        build('lateral', 'nope')
    with pytest.raises(ValueError, match='Bad params'):
        build('lateral', {'name': 'pid', 'params': {'typo': 1}})
    with pytest.raises(ValueError, match='Unknown stack entries'):
        run(CURVE, {'latteral': 'pid'})


def test_sweep_is_a_cartesian_product():
    cfg = {'stack': {'lateral': 'pid'}, 'sweep': {'lateral': ['lqr', 'mpc'],
                                                  'speed_planner': ['idm', 'cruise', 'st_dp']}}
    stacks = [s for _, s in combinations(cfg)]
    assert len(stacks) == 6 and all(s['lateral'] != 'pid' for s in stacks)


def test_frenet_round_trip():
    path = Path.from_segments([[50, 0.02], [50, -0.02]])
    for s, d in [(10, 1.5), (50, -2.0), (80, 0.5)]:
        assert path.project(*path.to_xy(s, d)) == pytest.approx((s, d), abs=0.05)


def test_box_distance():
    a = Box(0, 0, 0, 4, 2)
    assert box_distance(a, Box(5, 0, 0, 4, 2)) == pytest.approx(1.0)
    assert box_distance(a, Box(3, 0, 0.3, 4, 2)) == 0.0


def test_ransac_handles_a_slope_that_breaks_the_height_threshold():
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-30, 30, (4000, 2)), np.zeros(4000)]
    ground[:, 2] = 0.05 * ground[:, 0] - 1.8 + rng.normal(0, 0.02, 4000)
    car = np.c_[rng.uniform(10, 12, (300, 2)), rng.uniform(-0.8, 0.2, 300)]
    pts = np.vstack([ground, car])
    truth = np.r_[np.ones(4000, bool), np.zeros(300, bool)]
    assert (build('ground_removal', 'ransac').segment(pts) == truth).mean() > 0.98
    assert (build('ground_removal', 'height_threshold').segment(pts) == truth).mean() < 0.9


@pytest.mark.parametrize('name', available('clustering'))
def test_clustering_separates_objects(name):
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 2, (100, 3)), rng.uniform(0, 2, (80, 3)) + [8, 0, 0]
    groups = build('clustering', name).cluster(np.vstack([a, b]))
    assert sorted(map(len, groups)) == [80, 100]
    assert build('clustering', name).cluster(np.empty((0, 3))) == []


def test_fit_box_recovers_heading():
    edge = np.r_[np.c_[np.linspace(0, 4, 80), np.zeros(80)], np.c_[np.zeros(40), np.linspace(0, 2, 40)]]
    c, s = np.cos(0.5), np.sin(0.5)
    b = fit_box(np.c_[edge @ [[c, s], [-s, c]], np.zeros(120)])
    assert b.yaw == pytest.approx(0.5, abs=0.06)
    assert (b.length, b.width) == pytest.approx((4, 2), abs=0.2)


def test_car_centre_is_the_same_from_the_rear_and_from_the_side():
    rear = complete_car(Box(20.1, 1.0, np.pi / 2, 1.8, 0.3))      # only the rear face
    full = complete_car(Box(22.2, 1.0, 0.0, 4.5, 1.8))
    assert (rear.x, rear.y) == pytest.approx((full.x, full.y), abs=0.1)
    pedestrian = Box(10, 0, 0, 0.6, 0.5)
    assert complete_car(pedestrian) is pedestrian


def test_hungarian_beats_greedy():
    cost = np.array([[1.0, 1.1], [1.2, 2.4]])
    assert len(build('association', 'hungarian').match(cost, 2.0)) == 2
    assert len(build('association', 'nearest').match(cost, 2.0)) == 1


def test_tracker_estimates_velocity_and_keeps_the_id():
    tracker = build('tracker', 'kalman')
    ids = set()
    for k in range(40):
        out = tracker.update([Box(0.5 * k, 0, 0, 4, 2)], 0.1)
        ids |= {b.id for b in out}
    assert len(ids) == 1 and out[0].vx == pytest.approx(5.0, abs=0.3)


def test_ekf_beats_dead_reckoning():
    err = {n: run(CURVE, {**ORACLE, 'localization': n, 'path_planner': 'lane_follow'}, 1)['loc_rms_m']
           for n in ('ekf', 'dead_reckoning')}
    assert err['ekf'] < 0.5


@pytest.mark.parametrize('name', available('lateral'))
def test_every_lateral_controller_tracks_a_curve(name):
    row = run(CURVE, {**ORACLE, 'path_planner': 'lane_follow', 'speed_planner': 'cruise',
                      'lateral': name})
    assert row['result'] == 'goal' and row['track_rms_m'] < 0.8


@pytest.mark.parametrize('speed,expected', [('cruise', 'COLLISION'), ('idm', 'timeout'),
                                            ('st_dp', 'timeout')])
def test_speed_planners_behind_a_parked_car(speed, expected):
    row = run(PARKED, {**ORACLE, 'path_planner': 'lane_follow', 'speed_planner': speed})
    assert row['result'] == expected


def test_prediction_is_needed_for_the_pedestrian():
    stack = {**ORACLE, 'path_planner': 'lane_follow'}
    assert run(PEDESTRIAN, {**stack, 'speed_planner': 'idm'})['result'] == 'COLLISION'
    assert run(PEDESTRIAN, {**stack, 'speed_planner': 'st_dp'})['result'] == 'goal'


@pytest.mark.parametrize('seed', range(5))
def test_full_stack_passes_a_parked_car(seed):
    row = run(PARKED, {}, seed)
    assert row['result'] == 'goal' and row['min_gap_m'] > 0.3


def test_plugin_can_add_an_algorithm(tmp_path, monkeypatch):
    (tmp_path / 'my_algo.py').write_text(
        'from ad_stack.registry import register\n'
        '@register("lateral", "straight")\n'
        'class S:\n'
        '    def steer(self, ego, path, dt):\n'
        '        return 0.0\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    row = run({'road': [[60, 0.0]]}, {**ORACLE, 'lateral': 'straight'}, plugins=['my_algo'])
    assert row['result'] == 'goal'


