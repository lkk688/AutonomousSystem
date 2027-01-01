from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.parameter_descriptions import ParameterValue


def isaac(context):
    if LaunchConfiguration('image_backend').perform(context) != 'isaac':
        return []
    from ad_stack.modules.surround import CAMERAS
    from ad_stack.ros.image_sources import isaac_nodes
    return [ComposableNodeContainer(
        name='isaac_images', namespace='', package='rclcpp_components', output='screen',
        executable='component_container_mt', composable_node_descriptions=isaac_nodes(CAMERAS))]


def generate_launch_description():
    def value(name, kind):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)
    scene = LaunchConfiguration('nuscenes')
    defaults = {'config': 'surround_live.yaml', 'model': '', 'points': '/points', 'odom': '/odom',
                'intensity_scale': '1.0', 'min_score': '0.3', 'compressed': 'true',
                'reliable': 'true', 'max_image_age': '0.25', 'tracker': 'true', 'rate': '1.0',
                'original_time': 'false', 'loop': 'true', 'image_backend': 'ros',
                'command': 'straight'}
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
        *rviz('surround', topics=['points']),
        Node(package='ad_stack', executable='overlay_node', output='screen',
             condition=IfCondition(LaunchConfiguration('rviz')),
             parameters=[{'cameras': ['cam_front_left', 'cam_front', 'cam_front_right',
                                      'cam_back_left', 'cam_back', 'cam_back_right'],
                          'compressed': value('compressed', bool),
                          'reliable': value('reliable', bool)}]),
        DeclareLaunchArgument('nuscenes', default_value='',
                              description='Also play this nuScenes scene: a name or a number'),
        Node(package='ad_stack', executable='nuscenes_player', output='screen',
             condition=IfCondition(PythonExpression(["'", scene, "' != ''"])),
             parameters=[{'scene': value('nuscenes', str), 'rate': value('rate', float),
                          'original_time': value('original_time', bool),
                          'compressed': value('compressed', bool),
                          'loop': value('loop', bool)}]),
        OpaqueFunction(function=isaac),
        Node(package='ad_stack', executable='surround_node', output='screen',
             parameters=[{'config': LaunchConfiguration('config'), 'model': value('model', str),
                          'intensity_scale': value('intensity_scale', float),
                          'min_score': value('min_score', float),
                          'compressed': value('compressed', bool),
                          'image_backend': LaunchConfiguration('image_backend'),
                          'command': LaunchConfiguration('command'),
                          'max_image_age': value('max_image_age', float),
                          'reliable': value('reliable', bool), 'tracker': value('tracker', bool)}],
             remappings=[(t, LaunchConfiguration(t)) for t in ('points', 'odom')]),
    ])
