from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    def value(name, kind):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)
    kitti = LaunchConfiguration('kitti')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='detection_live.yaml'),
        DeclareLaunchArgument('points', default_value='/points'),
        DeclareLaunchArgument('image', default_value='/image'),
        DeclareLaunchArgument('camera_info', default_value='/camera_info'),
        DeclareLaunchArgument('sensor_height', default_value='1.73'),
        DeclareLaunchArgument('intensity_scale', default_value='1.0'),
        DeclareLaunchArgument('reliable', default_value='false'),
        DeclareLaunchArgument('kitti', default_value='',
                              description='Also play this KITTI raw drive as input'),
        DeclareLaunchArgument('frame', default_value='velodyne',
                              description='Frame of the clouds, for RViz'),
        *rviz('detection', LaunchConfiguration('frame'), ['points']),
        Node(package='ad_stack', executable='overlay_node', output='screen',
             condition=IfCondition(LaunchConfiguration('rviz')),
             parameters=[{'reliable': value('reliable', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('image', 'camera_info')]),
        Node(package='ad_stack', executable='kitti_player', output='screen',
             condition=IfCondition(PythonExpression(["'", kitti, "' != ''"])),
             parameters=[{'drive': ParameterValue(kitti, value_type=str)}]),
        Node(package='ad_stack', executable='detection_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'sensor_height': value('sensor_height', float),
                          'intensity_scale': value('intensity_scale', float),
                          'reliable': value('reliable', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('points', 'image', 'camera_info')]),
    ])
