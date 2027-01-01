from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        *rviz('closed_loop'),
        DeclareLaunchArgument('config', default_value='full_stack.yaml'),
        DeclareLaunchArgument('scenario', default_value='parked_car'),
        Node(package='ad_stack', executable='closed_loop_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'scenario': LaunchConfiguration('scenario')}]),
    ])
