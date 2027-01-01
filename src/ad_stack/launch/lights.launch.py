"""Traffic lights from one camera. With nuscenes:=<scene> it also plays the recording, and the map expansion tells
where the lights hang."""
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
    played = PythonExpression(["'", scene, "' != ''"])
    defaults = {'config': 'lights_live.yaml', 'image': '/cam_front/image', 'compressed': 'false',
                'camera_info': '/cam_front/camera_info', 'reliable': 'true', 'rate': '1.0'}
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
        DeclareLaunchArgument('nuscenes', default_value='',
                              description='Also play this nuScenes scene: a name or a number'),
        DeclareLaunchArgument('lights_from', description='map (in the config), nuscenes, or none',
                              default_value=PythonExpression(["'nuscenes' if '", scene, "' else 'none'"])),
        *rviz('lights', 'base_link'),
        Node(package='ad_stack', executable='nuscenes_player', output='screen', condition=IfCondition(played),
             parameters=[{'scene': value('nuscenes', str), 'rate': value('rate', float),
                          'compressed': value('compressed', bool)}]),
        Node(package='ad_stack', executable='traffic_light_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'), 'scene': value('nuscenes', str),
                          'lights_from': value('lights_from', str), 'reliable': value('reliable', bool),
                          'compressed': value('compressed', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('image', 'camera_info')]),
    ])
