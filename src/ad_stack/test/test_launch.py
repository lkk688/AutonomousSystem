"""Starts the launch files as a user would: real processes that only share topics. Needs the installed package
(colcon build, source install/setup.bash) and takes about a minute and a half.
"""
import glob
import os
import re
import signal
import subprocess
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
rclpy = pytest.importorskip('rclpy')
try:
    from ament_index_python.packages import get_package_share_directory
    SHARE = get_package_share_directory('ad_stack')
except LookupError:
    pytest.skip('ad_stack is not installed', allow_module_level=True)


class Launch:
    """`ros2 launch ad_stack ...` in a ROS domain of its own, stopped with Ctrl-C at the end."""

    def __init__(self, folder, domain, name, *arguments):
        self.path, self.domain = os.path.join(folder, 'output.txt'), domain
        env = {**os.environ, 'ROS_DOMAIN_ID': str(domain), 'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST',
               'ROS_LOG_DIR': str(folder), 'PYTHONUNBUFFERED': '1',
               'PYTHONPATH': HERE + os.pathsep + os.environ.get('PYTHONPATH', '')}
        self.file = open(self.path, 'w')
        self.process = subprocess.Popen(['ros2', 'launch', 'ad_stack', f'{name}.launch.py', *arguments],
                                        stdout=self.file, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def output(self):
        with open(self.path, errors='replace') as f:
            return f.read()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(15)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)   # nodes that did not listen
        except ProcessLookupError:
            pass
        self.process.wait()
        self.file.close()


def problems(text):
    """Crashes, but not what follows from stopping the nodes at the end."""
    return [line for line in text.splitlines()
            if 'Traceback' in line or 'process has died' in line or '[ERROR]' in line or '[FATAL]' in line]


DRIVES = {
    'pedestrian': ('stack', 'scenario:=pedestrian'),
    'town': ('stack', 'config:=town.yaml', 'scenario:=all_way_stop'),
    'camera': ('stack', 'config:=town.yaml', 'scenario:=red_light', 'lights:=camera'),
}


@pytest.mark.parametrize('name', DRIVES)
def test_the_stack_reaches_the_goal(name, tmp_path):
    """Simulator, localization, perception, tracking, planning and control, each in its own process."""
    with Launch(tmp_path, 121 + list(DRIVES).index(name), *DRIVES[name], 'loop:=false') as run:
        end = time.monotonic() + 100
        while run.process.poll() is None and time.monotonic() < end:
            time.sleep(0.2)
        text = run.output()
    result = re.search(r'RESULT \w+ (\w+) .*', text)
    assert result, 'No result:\n' + text[-3000:]
    assert result[1] == 'goal', result[0]
    assert 'broken rules' not in result[0] or 'broken rules: none' in result[0], result[0]
    before = text[:result.start()]
    assert not problems(before), '\n'.join(problems(before))


class Listener:
    """A node in the ROS domain of a launch: hear(topic, type, function), wait(until, seconds)."""

    def __init__(self, domain):
        self.context = rclpy.context.Context()
        rclpy.init(context=self.context, domain_id=domain)
        self.node = rclpy.create_node('listener', context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)

    def hear(self, topic, kind, function):
        self.node.create_subscription(kind, topic, function, 50)

    def wait(self, until, seconds):
        end = time.monotonic() + seconds
        while not until() and time.monotonic() < end:
            self.executor.spin_once(0.1)
        return until()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown(context=self.context)


def test_the_car_stops_when_the_perception_dies(tmp_path):
    from ad_msgs.msg import Plan
    from nav_msgs.msg import Odometry
    speed, plans = [0.0], [None]
    with Listener(124) as listener, Launch(tmp_path, 124, 'stack', 'scenario:=curvy_road', 'loop:=false') as run:
        listener.hear('truth/odom', Odometry, lambda m: speed.append(m.twist.twist.linear.x))
        listener.hear('plan', Plan, lambda m: plans.append(m))
        assert listener.wait(lambda: len(speed) > 30 and speed[-1] > 6, 40), run.output()[-2000:]
        found = subprocess.run(['pgrep', '-g', str(run.process.pid), '-f', 'lib/ad_stack/lidar_node'],
                               capture_output=True, text=True).stdout.split()
        assert len(found) == 1
        os.kill(int(found[0]), signal.SIGKILL)
        assert listener.wait(lambda: speed[-1] < 0.1, 15)
        assert listener.wait(lambda: plans[-1].stop and plans[-1].reason == 'no tracks', 5)
        assert 'RESULT' not in run.output()                    # it stands on the road, not at the goal


# Launch file -> arguments that need no weights, and the nodes that have to report to /diagnostics.
# They get no input here: this finds wrong names, parameters and imports.
IDLE = {
    'closed_loop': (['scenario:=pedestrian'], ['closed_loop']),
    'detection': (['config:={tmp}/detection.yaml'], ['detection']),
    'fusion': (['rig:=mkz_venus'], ['fused_localization']),
    'lanes': (['detector:=classical'], ['lanes']),
    'lidar': ([], ['lidar_perception']),
    'lights': (['config:={tmp}/lights.yaml'], ['traffic_light_recognition']),
    'slam': (['rig:=mkz_venus'], ['lidar_slam']),
    'stack': (['source:=none'], ['lidar_perception', 'localization', 'tracking', 'planning', 'control']),
    'surround': (['config:={tmp}/surround.yaml'], ['surround']),
}
CONFIGS = {
    'detection': 'detection: {detector3d: cluster, camera_detector: none, fusion: none}\n',
    'lights': 'stack: {lights: {name: camera, params: {detector: lamps}}}\n',
    'surround': 'plugins: [fake_models]\nuse: fake\nmodels: {fake: {name: fake}}\n',
}


# ROS ignores parameters with unknown names, so ask the nodes whether the arguments have arrived.
ARRIVED = {
    'closed_loop': 'Running "pedestrian"',
    'fusion': 'Waiting for /pandar40/points',
    'slam': 'Waiting for /pandar40/points',
}


def test_fused_localization_follows_a_simulated_drive(tmp_path):
    """IMU, wheels, GNSS and LiDAR as messages; it starts by itself and stays near the truth."""
    from nav_msgs.msg import Odometry
    truth, rows = {}, []

    def seconds(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    with Listener(125) as listener, Launch(tmp_path, 125, 'fusion', 'simulate:=true') as run:
        listener.hear('truth/odom', Odometry, lambda m: truth.update({seconds(m): m.pose.pose.position}))
        listener.hear('odom', Odometry, lambda m: rows.append((seconds(m), m.pose.pose.position)))
        assert listener.wait(lambda: len(rows) > 400, 60), run.output()[-3000:]
        text = run.output()
    # The origin is the first GNSS position, so look at how the difference changes. The two do not come at the same
    # times: interpolate.
    times = sorted(truth)
    pairs = [tuple(getattr(p, c) - float(np.interp(t, times, [getattr(truth[s], c) for s in times])) for c in 'xy')
             for t, p in rows[100:] if times[0] < t < times[-1]]
    assert len(pairs) > 50
    assert max(max(c) - min(c) for c in zip(*pairs)) < 0.8
    assert not problems(text), '\n'.join(problems(text))


def test_every_launch_file_is_tested():
    assert {os.path.basename(p).split('.')[0] for p in glob.glob(f'{SHARE}/launch/*.launch.py')} == set(IDLE)


@pytest.mark.parametrize('name', IDLE)
def test_launch_files_start(name, tmp_path):
    from diagnostic_msgs.msg import DiagnosticArray
    for k, text in CONFIGS.items():
        (tmp_path / f'{k}.yaml').write_text(text)
    arguments, expected = IDLE[name]
    domain, heard = 131 + list(IDLE).index(name), set()
    with Listener(domain) as listener, Launch(
            tmp_path, domain, name, *(a.format(tmp=tmp_path) for a in arguments)) as run:
        listener.hear('/diagnostics', DiagnosticArray, lambda m: heard.update(s.name for s in m.status))
        listener.wait(lambda: set(expected) <= heard or run.process.poll() is not None, 40)
        text = run.output()
    missing = set(expected) - heard
    assert not missing, f'{missing} did not report:\n{text[-3000:]}'
    assert ARRIVED.get(name, '') in text, text[-3000:]
    assert not problems(text), '\n'.join(problems(text))
