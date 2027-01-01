from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='full_stack.yaml'),
        DeclareLaunchArgument('points', default_value='/velodyne_points'),
        DeclareLaunchArgument('reliable', default_value='false',
                              description='Request reliable delivery of the point cloud'),
        DeclareLaunchArgument('frame', default_value='velodyne',
                              description='Frame of the clouds, for RViz'),
        *rviz('lidar', LaunchConfiguration('frame'), ['points']),
        DeclareLaunchArgument('kitti', default_value='',
                              description='Also play this KITTI raw drive as input'),
        Node(package='ad_stack', executable='kitti_player', output='screen',
             condition=IfCondition(PythonExpression(["'", LaunchConfiguration('kitti'), "' != ''"])),
             parameters=[{'drive': ParameterValue(LaunchConfiguration('kitti'), value_type=str)}],
             remappings=[('points', LaunchConfiguration('points'))]),
        Node(package='ad_stack', executable='lidar_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'reliable': ParameterValue(LaunchConfiguration('reliable'),
                                                     value_type=bool)}],
             remappings=[('points', LaunchConfiguration('points'))]),
    ])
