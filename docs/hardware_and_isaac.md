# Basler cameras, Velodyne and the older Isaac ROS packages

These notes were written for ROS 2 Humble on Ubuntu 22.04 and have not been tested with Jazzy. The packages are git
submodules, which a normal clone leaves out:

```bash
git submodule update --init src/velodyne src/pylon_ros2_camera      # or any other path in .gitmodules
```

For the cameras and LiDARs as input of the driving stack, see
[ad_stack](../src/ad_stack/README.md#using-your-own-lidar). For Isaac ROS with current versions, see
"Image backends" there.

## Add Pylon GigE Camera
Based on GigE camera device: [Basler Pylon GigE camera](https://www.baslerweb.com/en/products/cameras/area-scan-cameras/ace/aca1600-20gc/), follow the [document](https://www.baslerweb.com/en/downloads/document-downloads/interfacing-basler-cameras-with-ros-2/) to install ROS2 driver. 

Download the [Basler pylon Camera Software Suite](https://docs.baslerweb.com/pylon-camera-software-suite), and install the driver (if using docker, install it in the container):
```bash
tar -zxvf pylon_7.2.0.25592_x86_64_debs.tar.gz
sudo dpkg -i pylon_7.2.0.25592-deb0_amd64.deb
export PYLON_ROOT=/opt/pylon
echo "export PYLON_ROOT=/opt/pylon" >> ~/.bashrc
```
The Pylon viewer and other tools are available under "/opt/pylon/bin/".

Add the [Pylon ROS2 package](https://github.com/basler/pylon-ros-camera/tree/humble) and the subpackage "image_common"
```bash
/myROS2$ git submodule add https://github.com/basler/pylon-ros-camera pylon_ros2_camera src/pylon_ros2_camera
/myROS2/src/pylon_ros2_camera$ git submodule add -b galactic -f https://github.com/ros-perception/image_common.git
```
Build the ROS2 package, and run the ROS2 pylon node
```bash
/myROS2$ sudo rosdep install --from- paths src --ignore-src –r -y
/myROS2$ colcon build --symlink-install
/myROS2$ . install/local_setup.bash
/myROS2$ ros2 launch pylon_ros2_camera_wrapper pylon_ros2_camera.launch.py
```
This automatically uses the first camera model that is found by underlaying pylon API. Several parameters can be set through the launch file and the user parameter file loaded through it (the pylon_ros2_camera_wrapper/config/default.yaml user parameter file is loaded by default). Acquisition from a specific camera is possible by setting the device_user_id parameter. Acquisition images are published through the [Camera name]/[Node name]/[image_raw] topic, only if a subscriber to this topic has been registered.

To merely view the images you can use the ROS 2 compatible version of the image_view node of the image_pipeline node stack. This node subscribes to the provided raw image topics. If more extended functionalities of image display and manipulation is needed, we can start with the GUI -based rqt framework (type "rqt" in commandline), open the Plugins -> Visualization menu and select Image View, apply "/my_camera/pylon_ros2_camera_node/image_raw" as the topic.

To control the camera, we can see the list of parameter settings. The execution is realized by "ros2 service call <service> <interface> <arguments>"
```bash
ros2 service list
ros2 service type /my_camera/pylon_ros2_camera_node/set_exposure
ros2 interface show pylon_ros2_camera_interfaces/srv/SetExposure

ros2 service list -t | grep exposure
ros2 service call /my_camera/pylon_ros2_camera_node/set_exposure pylon_ros2_camera_interfaces/srv/SetExposure "target_exposure: 6666"
  
ros2 service list -t | grep roi
ros2 interface show pylon_ros2_camera_interfaces/srv/SetROI
ros2 service call /my_camera/pylon_ros2_camera_node/set_roi pylon_ros2_camera_interfaces/srv/SetROI "target_roi: {x_offset: 0,y_offset: 0,height: 480,width: 640,do_rectify: false}"
  
ros2 service list -t | grep encoding
ros2 service call /my_camera/pylon_ros2_camera_node/set_image_encoding pylon_ros2_camera_interfaces/srv/SetStringValue "value: mono8"
```

## Add NVIDIA ISAAC ROS
Add the following NVIDIA ISAAC ROS packages into the src folder
```bash
git submodule add -b main https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_common src/isaac_ros_common
git submodule add -b main https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros src/isaac_ros_nitros
git submodule add -b main https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_object_detection src/isaac_ros_object_detection
git submodule add -b main https://github.com/lkk688/isaac_ros_dnn_inference.git src/isaac_ros_dnn_inference

colcon build --symlink-install
. install/local_setup.bash
ros2 launch isaac_ros_triton isaac_ros_triton.launch.py model_name:=peoplesemsegnet_shuffleseg model_repository_paths:=['/tmp/models'] input_binding_names:=['input_2:0'] output_binding_names:=['argmax_1']
```

### Build errors

When you do the colcon build, if you see the following error
```bash
--- stderr: isaac_ros_nitros
/usr/bin/ld:/myROS2/src/isaac_ros_nitros/isaac_ros_nitros/gxf/lib/gxf_x86_64_cuda_11_7/core/libgxf_core.so: file format not recognized; treating as linker script
``` 
The solution is
```bash
/myROS2/src/isaac_ros_nitros$ git lfs pull
```

If you see the error of "fatal error: pylon/PylonIncludes.h: No such file or directory", that means the pylon camera driver is not installed. Install the driver via
```bash
/myROS2/tmp$ tar -xvf pylon_7.2.1.25747_x86_64_debs.tar
/myROS2/tmp$ sudo dpkg -i pylon_7.2.1.25747-deb0_amd64.deb 
export PYLON_ROOT=/opt/pylon
echo "export PYLON_ROOT=/opt/pylon" >> ~/.bashrc
```

## The older containers
Install [Docker](https://docs.docker.com/engine/install/ubuntu/) and follow [Post-installation steps for Linux](https://docs.docker.com/engine/install/linux-postinstall/)

Setup Docker and nvidia container runtime via [nvidiacontainer1](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) [nvidiacontainer2](https://docs.nvidia.com/dgx/nvidia-container-runtime-upgrade/index.html
)

Check the [Docker readme](../docker/dockerreadme.md) for container setup.
