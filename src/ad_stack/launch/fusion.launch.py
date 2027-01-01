"""Localization from IMU, wheels, GNSS and LiDAR.

  ros2 launch ad_stack fusion.launch.py simulate:=true rviz:=true     # nothing else needed
  ros2 launch ad_stack fusion.launch.py imu:=/imu/data gnss:=/fix wheel_speed:=/wheel_speed points:=/velodyne_points
"""
from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    simulate, rig = LaunchConfiguration('simulate'), LaunchConfiguration('rig')
    topics = {'imu': '/imu/data', 'gnss': '/fix', 'wheel_speed': '/wheel_speed', 'points': '/velodyne_points'}
    points = PythonExpression(["'/rig/points' if '", rig, "' != '' else '", LaunchConfiguration('points'), "'"])
    remap = [(k, points if k == 'points' else LaunchConfiguration(k)) for k in topics]
    reliable = ParameterValue(PythonExpression(
        ["'", simulate, "' == 'true' or '", LaunchConfiguration('reliable'), "' == 'true'"]), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='fusion_live.yaml'),
        DeclareLaunchArgument('map', default_value='', description='Prior map: .npy from evaluate_slam --save-map'),
        DeclareLaunchArgument('simulate', default_value='false', description='Also play a simulated drive'),
        DeclareLaunchArgument('case', default_value='LiDAR, GNSS 0.05 m', description='A case of fusion_sim.yaml'),
        DeclareLaunchArgument('rig', default_value='', description='Merge the LiDARs of this rig from rigs.yaml first'),
        DeclareLaunchArgument('reliable', default_value='false'),
        *(DeclareLaunchArgument(k, default_value=v) for k, v in topics.items()),
        *rviz('fusion'),
        Node(package='ad_stack', executable='sensor_player', output='screen', condition=IfCondition(simulate),
             parameters=[{'case': ParameterValue(LaunchConfiguration('case'), value_type=str)}], remappings=remap),
        Node(package='ad_stack', executable='rig_node', output='screen',
             condition=IfCondition(PythonExpression(["'", rig, "' != ''"])),
             parameters=[{'rig': rig, 'reliable': reliable}], remappings=[('points', '/rig/points')]),
        Node(package='ad_stack', executable='fused_localization_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'map': ParameterValue(LaunchConfiguration('map'), value_type=str),
                          'reliable': reliable}], remappings=remap),
    ])
