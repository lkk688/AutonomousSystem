from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='full_stack.yaml'),
        DeclareLaunchArgument('points', default_value='/velodyne_points'),
        DeclareLaunchArgument('reliable', default_value='false',
                              description='Request reliable delivery of the point cloud'),
        Node(package='ad_stack', executable='lidar_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'reliable': ParameterValue(LaunchConfiguration('reliable'),
                                                     value_type=bool)}],
             remappings=[('points', LaunchConfiguration('points'))]),
    ])
