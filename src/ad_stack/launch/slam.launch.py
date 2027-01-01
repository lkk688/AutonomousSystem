from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    rig, points = LaunchConfiguration('rig'), LaunchConfiguration('points')
    use_rig = PythonExpression(["'", rig, "' != ''"])
    reliable = ParameterValue(LaunchConfiguration('reliable'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='slam_live.yaml'),
        DeclareLaunchArgument('rig', default_value='',
                              description='Merge this rig from rigs.yaml first, e.g. mkz_venus'),
        DeclareLaunchArgument('points', default_value='/velodyne_points',
                              description='Input cloud when no rig is given'),
        DeclareLaunchArgument('reliable', default_value='false'),
        *rviz('slam'),
        DeclareLaunchArgument('kitti', default_value='',
                              description='Also play this KITTI raw drive as input'),
        Node(package='ad_stack', executable='kitti_player', output='screen',
             condition=IfCondition(PythonExpression(["'", LaunchConfiguration('kitti'), "' != ''"])),
             parameters=[{'drive': ParameterValue(LaunchConfiguration('kitti'), value_type=str)}],
             remappings=[('points', LaunchConfiguration('points'))]),
        Node(package='ad_stack', executable='rig_node', output='screen',
             condition=IfCondition(use_rig),
             parameters=[{'rig': rig, 'reliable': reliable}],
             remappings=[('points', '/rig/points')]),
        Node(package='ad_stack', executable='slam_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'), 'reliable': reliable}],
             remappings=[('points', PythonExpression(
                 ["'/rig/points' if '", rig, "' != '' else '", points, "'"]))]),
    ])
