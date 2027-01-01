from glob import glob

from setuptools import find_packages, setup

package_name = 'ad_stack'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.txt')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Kaikai Liu',
    maintainer_email='kaikai.liu@sjsu.edu',
    description='Modular teaching stack for autonomous driving',
    license='MIT',
    entry_points={
        'console_scripts': [
            'evaluate = ad_stack.evaluate:main',
            'evaluate_slam = ad_stack.evaluate_slam:main',
            'evaluate_fusion = ad_stack.evaluate_fusion:main',
            'evaluate_detection = ad_stack.evaluate_detection:main',
            'evaluate_surround = ad_stack.evaluate_surround:main',
            'evaluate_lanes = ad_stack.evaluate_lanes:main',
            'evaluate_lights = ad_stack.evaluate_lights:main',
            'fetch_kitti = ad_stack.fetch_kitti:main',
            'closed_loop_node = ad_stack.ros.closed_loop_node:main',
            'rig_node = ad_stack.ros.rig_node:main',
            'slam_node = ad_stack.ros.slam_node:main',
            'fused_localization_node = ad_stack.ros.fused_localization_node:main',
            'sensor_player = ad_stack.ros.sensor_player:main',
            'detection_node = ad_stack.ros.detection_node:main',
            'kitti_player = ad_stack.ros.kitti_player:main',
            'surround_node = ad_stack.ros.surround_node:main',
            'sim_node = ad_stack.ros.sim_node:main',
            'localization_node = ad_stack.ros.localization_node:main',
            'tracking_node = ad_stack.ros.tracking_node:main',
            'planning_node = ad_stack.ros.planning_node:main',
            'routing_node = ad_stack.ros.routing_node:main',
            'control_node = ad_stack.ros.control_node:main',
            'overlay_node = ad_stack.ros.overlay_node:main',
            'traffic_light_node = ad_stack.ros.traffic_light_node:main',
            'lane_node = ad_stack.ros.lane_node:main',
            'nuscenes_player = ad_stack.ros.nuscenes_player:main',
            'lidar_node = ad_stack.ros.lidar_node:main',
        ],
    },
)
