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
    defaults = {'config': 'surround_live.yaml', 'model': '', 'points': '/points', 'odom': '/odom',
                'intensity_scale': '1.0', 'min_score': '0.3', 'compressed': 'true',
                'reliable': 'true', 'max_image_age': '0.25', 'tracker': 'true', 'rate': '1.0', 'original_time': 'false',
                'loop': 'true'}
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
        DeclareLaunchArgument('nuscenes', default_value='',
                              description='Also play this nuScenes scene: a name or a number'),
        Node(package='ad_stack', executable='nuscenes_player', output='screen',
             condition=IfCondition(PythonExpression(["'", scene, "' != ''"])),
             parameters=[{'scene': value('nuscenes', str), 'rate': value('rate', float),
                          'original_time': value('original_time', bool),
                          'loop': value('loop', bool)}]),
        Node(package='ad_stack', executable='surround_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'), 'model': value('model', str),
                          'intensity_scale': value('intensity_scale', float),
                          'min_score': value('min_score', float),
                          'compressed': value('compressed', bool),
                          'max_image_age': value('max_image_age', float),
                          'reliable': value('reliable', bool), 'tracker': value('tracker', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('points', 'odom')]),
    ])
