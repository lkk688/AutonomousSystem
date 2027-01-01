"""Adds `rviz:=true` to a launch file."""
import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def rviz(layout, frame=None, topics=()):
    """layout: file in rviz/. frame: fixed frame, if it depends on the sensor. topics: launch
    arguments with the name of a topic that the layout shows, e.g. points."""
    path = os.path.join(get_package_share_directory('ad_stack'), 'rviz', f'{layout}.rviz')
    return [
        DeclareLaunchArgument('rviz', default_value='false', description='Open RViz'),
        Node(package='rviz2', executable='rviz2', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', path] + (['-f', frame] if frame else []), output='log',
             remappings=[(f'/{t}', LaunchConfiguration(t)) for t in topics])]
