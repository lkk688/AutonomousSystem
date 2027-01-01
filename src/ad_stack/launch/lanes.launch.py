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
    scene = LaunchConfiguration('nuscenes')
    defaults = {'config': 'lanes_live.yaml', 'detector': '', 'image': '/cam_front/image',
                'camera_info': '/cam_front/camera_info', 'compressed': 'false',
                'base_frame': 'base_link', 'ground': '0.0',
                'max_lane_width': '5.0', 'reliable': 'true', 'rate': '1.0'}
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
        *rviz('lanes', LaunchConfiguration('base_frame')),
        DeclareLaunchArgument('nuscenes', default_value='',
                              description='Also play this nuScenes scene: a name or a number'),
        Node(package='ad_stack', executable='nuscenes_player', output='screen',
             condition=IfCondition(PythonExpression(["'", scene, "' != ''"])),
             parameters=[{'scene': value('nuscenes', str), 'rate': value('rate', float),
                          'compressed': value('compressed', bool)}]),
        Node(package='ad_stack', executable='lane_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'),
                          'detector': value('detector', str),
                          'compressed': value('compressed', bool),
                          'base_frame': LaunchConfiguration('base_frame'),
                          'ground': value('ground', float),
                          'max_lane_width': value('max_lane_width', float),
                          'reliable': value('reliable', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('image', 'camera_info')]),
    ])
