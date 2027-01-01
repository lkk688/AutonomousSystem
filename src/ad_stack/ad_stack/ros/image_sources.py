"""Ways to get camera images into the live node; choose one with the parameter `image_backend`.

image_source: start(node, cameras, options, on_info, on_image)
  on_info(camera, CameraInfo) and on_image(camera, time in seconds, image) are called for every
  message; image is JPEG bytes, an RGB array [H, W, 3], or an RGB tensor [3, H, W] on the GPU.

ros     Standard messages in main memory. Works everywhere. JPEG images stay compressed, so that
        the GPU can decode them; raw images are copied several times by the CPU.
isaac   NVIDIA Isaac ROS. Nodes in C++ scale the raw images on the GPU, and this process only
        receives a handle to the GPU memory. launch/surround.launch.py starts these nodes.
"""
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from ..registry import build, register
from .convert import stamp_seconds
from .detection_node import image_array


@register('image_source', 'ros')
class RosImages:

    def start(self, node, cameras, options, on_info, on_image):
        kind, name = (CompressedImage, 'compressed') if options['compressed'] else (Image, 'image')
        self.infos = {}

        def receive(camera, msg):
            image = bytes(msg.data) if options['compressed'] else image_array(msg)
            on_image(camera, stamp_seconds(msg.header.stamp), image)
        for c in cameras:
            self.infos[c] = node.create_subscription(
                CameraInfo, f'{c.lower()}/camera_info', lambda m, c=c: on_info(c, m), 2)
            node.create_subscription(kind, f'{c.lower()}/{name}', lambda m, c=c: receive(c, m),
                                     options['qos'])


@register('image_source', 'isaac')
class IsaacImages:
    """Reads the images that the Isaac nodes put on <camera>/gpu/image."""

    def start(self, node, cameras, options, on_info, on_image):
        try:
            import torch
            from isaac_ros_nitros_bridge_interfaces.msg import NitrosBridgeImage
            from isaac_ros_pynitros.isaac_ros_pynitros_subscriber import PyNitrosSubscriber
        except ImportError as e:
            raise RuntimeError(f'image_backend "isaac" needs Isaac ROS with PyNITROS and PyTorch in '
                               f'the Python that runs ROS ({e}); see docker/Dockerfile.thor') from e
        self.infos, self.subscribers = {}, []

        def receive(camera, view):
            if view.get_encoding() != 'rgb8':
                raise RuntimeError(f'{camera}: the Isaac nodes sent {view.get_encoding()}, not rgb8')
            h, w = view.get_height(), view.get_width()
            x = torch.as_tensor(view, device='cuda').view(h, view.get_stride())[:, :3 * w]
            # The sender reuses its buffer, so keep a copy. It stays on the GPU.
            image = x.reshape(h, w, 3).permute(2, 0, 1).clone()
            torch.cuda.current_stream().synchronize()
            time = view.get_timestamp_seconds() + view.get_timestamp_nanoseconds() * 1e-9
            on_image(camera, time, image)
        for c in cameras:
            # The size changed, and with it the calibration, which the Isaac nodes send as well.
            self.infos[c] = node.create_subscription(
                CameraInfo, f'{c.lower()}/gpu/camera_info', lambda m, c=c: on_info(c, m), 2)
            s = PyNitrosSubscriber(node, NitrosBridgeImage, f'{c.lower()}/gpu/image',
                                   enable_ros_subscribe=False, qos_profile=options['qos'])
            s.create_subscription(lambda view, c=c: receive(c, view))
            self.subscribers.append(s)


def image_source(name):
    return build('image_source', name)


def isaac_nodes(cameras, width=704, height=396):
    """Composable nodes: raw image -> scaled on the GPU -> handle for PyNITROS."""
    from launch_ros.descriptions import ComposableNode
    nodes = []
    for c in (c.lower() for c in cameras):
        nodes.append(ComposableNode(
            name=f'resize_{c}', package='isaac_ros_image_proc',
            plugin='nvidia::isaac_ros::image_proc::ResizeNode',
            parameters=[{'output_width': width, 'output_height': height,
                         'encoding_desired': 'rgb8', 'keep_aspect_ratio': False}],
            remappings=[('image', f'{c}/image'), ('camera_info', f'{c}/camera_info'),
                        ('resize/image', f'{c}/scaled/image'),
                        ('resize/camera_info', f'{c}/gpu/camera_info')]))
        nodes.append(ComposableNode(
            name=f'bridge_{c}', package='isaac_ros_nitros_bridge_ros2',
            plugin='nvidia::isaac_ros::nitros_bridge::ImageConverterNode',
            remappings=[('ros2_input_image', f'{c}/scaled/image'),
                        ('ros2_output_bridge_image', f'{c}/gpu/image'),
                        ('ros2_input_bridge_image', f'{c}/unused_bridge_input'),
                        ('ros2_output_image', f'{c}/unused_output')]))
    return nodes
