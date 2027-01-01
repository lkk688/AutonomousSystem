"""Starts the launch files as a user would: real processes that only share topics. Needs the installed package
(colcon build, source install/setup.bash) and takes about a minute and a half.
"""
import glob
import os
import re
import signal
import subprocess
import time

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


# Launch file -> arguments that need no weights, and the nodes that have to report to /diagnostics.
# They get no input here: this finds wrong names, parameters and imports.
IDLE = {
    'closed_loop': (['scenario:=pedestrian'], ['closed_loop']),
    'detection': (['config:={tmp}/detection.yaml'], ['detection']),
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
    'slam': 'Waiting for /pandar40/points',
}


def test_every_launch_file_is_tested():
    assert {os.path.basename(p).split('.')[0] for p in glob.glob(f'{SHARE}/launch/*.launch.py')} == set(IDLE)


@pytest.mark.parametrize('name', IDLE)
def test_launch_files_start(name, tmp_path):
    from diagnostic_msgs.msg import DiagnosticArray
    for k, text in CONFIGS.items():
        (tmp_path / f'{k}.yaml').write_text(text)
    arguments, expected = IDLE[name]
    domain = 131 + list(IDLE).index(name)
    context = rclpy.context.Context()
    rclpy.init(context=context, domain_id=domain)
    node = rclpy.create_node('listener', context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    heard = set()
    node.create_subscription(DiagnosticArray, '/diagnostics',
                             lambda m: heard.update(s.name for s in m.status), 50)
    try:
        with Launch(tmp_path, domain, name, *(a.format(tmp=tmp_path) for a in arguments)) as run:
            end = time.monotonic() + 40
            while not set(expected) <= heard and time.monotonic() < end and run.process.poll() is None:
                executor.spin_once(0.1)
            text = run.output()
        missing = set(expected) - heard
        assert not missing, f'{missing} did not report:\n{text[-3000:]}'
        assert ARRIVED.get(name, '') in text, text[-3000:]
        assert not problems(text), '\n'.join(problems(text))
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=context)
