"""The whole stack, one node per task:

  simulator or player -> localization -> perception -> tracking -> planning -> control -> simulator

With config:=town.yaml there is a map: choose a goal with "2D Goal Pose" in RViz, and routing finds the way.

With source:=nuscenes the recorded car does not obey: the stack only shows what it would do.
"""
from ad_stack.ros.rviz import rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGUMENTS = {
    'source': ('sim', 'sim, nuscenes, or none for real sensors or a rosbag'),
    'perception': ('lidar', 'lidar (clustering), detection (KITTI networks) or surround'),
    'lights': ('sim', 'sim: the simulator tells the colours; camera: read them from images. '
                      'Needs a config with a map'),
    'config': ('full_stack.yaml', 'Algorithms of every node, and the scenarios'),
    'scenario': ('', 'For source:=sim; default: the first one in the config'),
    'seed': ('0', 'For source:=sim: noise of the sensors'),
    'loop': ('true', 'Repeat; false ends the launch after one run'),
    'scene': ('0', 'For source:=nuscenes: name or number'),
    'points': ('/points', 'Topic of the cloud'),
    'frame': ('', 'Fixed frame for RViz; default map, or odom for nuscenes'),
    'detection_config': ('detection_live.yaml', 'For perception:=detection'),
    'sensor_height': ('1.73', 'For perception:=detection'),
    'yaw': ('0.0', 'For perception:=detection: degrees from the sensor to the car; nuScenes needs 90'),
    'model': ('', 'For perception:=surround: name in surround_live.yaml'),
}


def nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGUMENTS}
    for key, allowed in (('source', ('sim', 'nuscenes', 'none')),
                         ('perception', ('lidar', 'detection', 'surround')),
                         ('lights', ('sim', 'camera'))):
        if a[key] not in allowed:
            raise ValueError(f'{key} must be one of {allowed}, not "{a[key]}"')
    loop, config = a['loop'].lower() == 'true', {'config': a['config']}

    def node(name, *params, remap=(), **kw):
        return Node(package='ad_stack', executable=name, output='screen', parameters=list(params),
                    remappings=list(remap), **kw)
    out = []
    camera = a['lights'] == 'camera'
    if camera and a['source'] == 'nuscenes':
        raise ValueError('The route of a recording has no map; see lights.launch.py for its lights')
    if camera:
        out.append(node('traffic_light_node', config, {'reliable': a['source'] == 'sim'},
                        remap=[('image', 'camera/image'), ('camera_info', 'camera/camera_info')]))
    if a['source'] == 'sim':
        out.append(node('sim_node', config, {'scenario': a['scenario'], 'seed': int(a['seed']), 'camera': camera,
                                             'loop': loop}, on_exit=Shutdown()))
    if a['source'] == 'nuscenes':
        out.append(node('nuscenes_player', {'scene': a['scene'], 'route': True, 'loop': loop},
                        on_exit=Shutdown()))
    else:
        out.append(node('localization_node', config))
    # Tracking happens in tracking_node, so the perception nodes only detect.
    detect, cloud = {'tracker': False, 'reliable': a['source'] != 'none'}, [('points', a['points'])]
    if a['perception'] == 'lidar':
        out.append(node('lidar_node', config, detect, remap=cloud))
    elif a['perception'] == 'detection':
        out.append(node('detection_node', {'config': a['detection_config'], 'yaw': float(a['yaw']),
                                           'sensor_height': float(a['sensor_height'])}, detect,
                        remap=cloud))
    else:
        out.append(node('surround_node', {'model': a['model']}, detect,
                        remap=cloud + [('plan', 'model_plan')]))
    out += [node(f'{n}_node', config) for n in ('tracking', 'routing', 'planning', 'control')]
    frame = a['frame'] or ('odom' if a['source'] == 'nuscenes' else 'map')
    return out + [e for e in rviz('stack', frame, ['points']) if isinstance(e, Node)]


def generate_launch_description():
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGUMENTS.items()),
        *(e for e in rviz('stack') if isinstance(e, DeclareLaunchArgument)),
        OpaqueFunction(function=nodes)])
