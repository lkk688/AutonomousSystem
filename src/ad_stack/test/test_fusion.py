"""Localization from IMU, wheels, GNSS and LiDAR, without ROS."""
import os

import numpy as np
import pytest
from ad_stack import se3
from ad_stack.evaluate import load_config_file
from ad_stack.evaluate_fusion import evaluate, run_case
from ad_stack.fusion import Filter, Localizer, Starter
from ad_stack.geodesy import LocalFrame
from ad_stack.sensor_sim import SensorDrive

ROAD = {'name': 'sim_city', 'params': {'rig': 'single_vlp16', 'azimuths': 300}}
IDEAL = {'gyro_offset': [0, 0, 0], 'accel_offset': [0, 0, 0], 'gyro_noise': 0, 'accel_noise': 0, 'wheel_noise': 0,
         'gnss_noise': 0.01, 'lidar': False}


def drive(frames=200, **sensors):
    return SensorDrive({**ROAD, 'params': {**ROAD['params'], 'frames': frames}}, {**IDEAL, **sensors})


def error(d, loc):
    return np.linalg.norm(loc.latest.x.p - d.true(loc.latest.t)[:3, 3])


def test_an_ideal_imu_alone_follows_the_road():
    d = drive()
    f = Filter({'imu': {'position': d.cfg['imu_position']}})
    f.start(d.t[0], d.true(d.t[0]), d.true_speed(d.t[0]))
    for _, kind, data in d:
        if kind == 'imu':
            f.add_imu(*data)
    assert error(d, f) < 0.3                                     # after 20 s and two corners


def test_late_measurements_count_as_if_they_had_been_in_time():
    d, out = drive(100, gyro_offset=[0, 0, 0.2], gnss_noise=0.05), []
    events = [(kind, data) for _, kind, data in d]
    fixes = [x for k, x in events if k == 'gnss']
    for late in (0.0, 0.5):
        f, waiting = Filter({k: {name: d.cfg[place]} for k, name, place in (
            ('imu', 'position', 'imu_position'), ('gnss', 'antenna', 'gnss_antenna'))}), list(fixes)
        f.start(d.t[0], d.true(d.t[0]), d.true_speed(d.t[0]))
        for kind, data in events:
            if kind == 'imu':
                f.add_imu(*data)
                while waiting and waiting[0][0] + late <= data[0] + 1e-6:
                    assert f.add_position(*waiting.pop(0))
        for w in waiting:
            f.add_position(*w)
        out.append(f.latest.x)
    assert np.allclose(out[0].p, out[1].p, atol=1e-6) and np.allclose(out[0].bg, out[1].bg, atol=1e-8)


def test_measurements_from_outside_the_memory_are_refused():
    f = Filter()
    f.start(0.0, np.eye(4))
    for t in np.arange(0.01, 5, 0.01):
        f.add_imu(t, [0, 0, 0], [0, 0, 9.81])
    assert not f.add_position(1.0, [0, 0, 1.5]) and not f.add_position(9.0, [0, 0, 1.5])
    assert f.at(1.0) is None and f.at(4.5) is not None


def test_a_standing_car_finds_the_gyro_offset_and_keeps_its_heading():
    f, offset = Filter(), np.radians([0.1, -0.2, 0.3])
    f.start(0.0, np.eye(4))
    for t in np.arange(0.01, 20, 0.01):
        f.add_imu(t, offset, [0, 0, 9.81])
        f.add_speed(t, 0.0)
    assert np.allclose(f.latest.x.bg, offset, atol=1e-4)
    assert se3.angle(f.latest.x.pose) < np.radians(0.1)           # it would be 7 degrees


@pytest.mark.parametrize('braking', [0.0, -2.0])
def test_up_is_found_while_the_car_brakes(braking):
    s, tilt = Starter(), se3.from_rpy(0, 0, 0, 2.0, -3.0, 0)[:3, :3]
    for t in np.arange(0, 1, 0.01):
        s.add_imu(t, [0, 0, 0], tilt.T @ [0, 0, 9.81] + [braking, 0, 0])
        s.add_speed(t, 10 + braking * t)
    assert s.calm and np.degrees(se3.angle(se3.make(tilt.T @ s.level(0.0), np.zeros(3)))) < 0.1


def test_gnss_that_jumps_for_a_second_is_ignored():
    d = drive(200, gnss_jump=[0.5, 0.55])
    f = Filter({'imu': {'position': d.cfg['imu_position']}, 'gnss': {'antenna': d.cfg['gnss_antenna']}})
    f.start(d.t[0], d.true(d.t[0]), d.true_speed(d.t[0]))
    worst = 0
    for _, kind, data in d:
        getattr(f, {'imu': 'add_imu', 'wheels': 'add_speed', 'gnss': 'add_position'}[kind])(*data)
        worst = max(worst, error(d, f))
    assert f.rejected['gnss'] >= 9 and worst < 0.2


def test_it_starts_by_itself_on_the_first_metres():
    row = run_case({'dataset': {**ROAD, 'params': {**ROAD['params'], 'frames': 200}}}, 'x', {})
    assert row['started_s'] < 6 and row['max_m'] < 0.5


def test_lidar_bridges_a_gap_in_gnss_and_a_map_needs_none():
    cfg = load_config_file(os.path.join(os.path.dirname(__file__), '..', 'config', 'fusion_sim.yaml'))
    for k in ('dataset', 'map_dataset'):
        cfg[k]['params'].update(azimuths=300, frames=300)
    names = 'IMU and wheels', 'LiDAR, GNSS with a gap', 'LiDAR, GNSS jumps 5 m', 'LiDAR and map, no GNSS'
    rows = evaluate({**cfg, 'cases': {n: cfg['cases'][n] for n in names}}, jobs=4)
    alone, gap, jump, prior = (r['rms_m'] for r in rows)
    assert alone > 0.5 and gap < 0.3 and jump < 0.3 and prior < 0.1


def test_wrong_names_are_errors():
    with pytest.raises(ValueError, match='sigmas'):
        Localizer({'gnss': {'sigmas': 1}})
    with pytest.raises(ValueError, match='gnss_nois'):
        drive(gnss_nois=1)
    with pytest.raises(ValueError, match='sensor'):
        evaluate({'dataset': ROAD, 'cases': {'a': {'sensor': {}}}})


def test_latitude_and_longitude():
    f = LocalFrame(37.0, -122.0, 10.0)
    assert np.allclose(f.to_local(*f.to_earth(1200, -3400, 5)), [1200, -3400, 5], atol=1e-6)
    assert np.allclose(f.to_local(37.01, -122.0, 10.0), [0, 1109.8, 0], atol=0.5)
    assert np.allclose(f.to_local(37.0, -121.99, 10.0), [890.1, 0, 0], atol=0.5)
