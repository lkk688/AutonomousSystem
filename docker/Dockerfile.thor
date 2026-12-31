# ROS 2 Jazzy + Isaac ROS 4.5 + PyTorch + TensorRT for Jetson Thor with JetPack 7.1 (L4T R38.4).
# Isaac ROS 4.5 is the last release for JetPack 7.1; use release-4.6 or newer after an upgrade to 7.2.
#   docker build -t myros2:thor -f docker/Dockerfile.thor docker
#   docker run --rm -it --network host --ipc host -v $PWD:/ws myros2:thor
FROM nvcr.io/nvidia/pytorch:26.05-py3

RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg equivs libprotobuf-dev protobuf-compiler \
 && k=/usr/share/keyrings \
 && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | gpg --dearmor -o $k/ros.gpg \
 && curl -fsSL https://isaac.download.nvidia.com/isaac-ros/repos.key | gpg --dearmor -o $k/isaac.gpg \
 && curl -fsSL https://repo.download.nvidia.com/jetson/jetson-ota-public.asc | gpg --dearmor -o $k/jetson.gpg \
 && echo "deb [signed-by=$k/ros.gpg] http://packages.ros.org/ros2/ubuntu noble main" > /etc/apt/sources.list.d/ros2.list \
 && echo "deb [signed-by=$k/isaac.gpg] https://isaac.download.nvidia.com/isaac-ros/release-4.5 noble-jetpack main" > /etc/apt/sources.list.d/isaac.list \
 && echo "deb [signed-by=$k/jetson.gpg] https://repo.download.nvidia.com/jetson/common r38.4 main" > /etc/apt/sources.list.d/jetson.list

# This image already has PyTorch, CUDA and TensorRT. The *-pip-shim packages of Isaac ROS would
# install them again with pip, so empty packages with the same names take their place.
RUN apt-get update && mkdir /tmp/shim && cd /tmp/shim \
 && for p in $(apt-cache pkgnames python3- | grep -- '-pip-shim$'); do \
      printf 'Package: %s\nVersion: 99\nDescription: provided by the base image\n' $p > c \
      && equivs-build c > /dev/null || exit 1; \
    done && dpkg -i *.deb && rm -rf /tmp/shim

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros-base ros-jazzy-vision-msgs ros-jazzy-tf2-ros-py ros-jazzy-tf2-msgs ros-jazzy-sensor-msgs-py \
      ros-jazzy-cv-bridge python3-colcon-common-extensions \
      ros-jazzy-isaac-ros-image-proc ros-jazzy-isaac-ros-pynitros ros-jazzy-isaac-ros-nitros-bridge-ros2 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --no-deps "cuda-python>=13,<14" opencv-python-headless nuscenes-devkit "diffusers==0.31.0" \
 && pip install --no-cache-dir pytest pyquaternion lark pyyaml scikit-learn shapely cachetools fire tqdm
SHELL ["/bin/bash", "-c"]
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /etc/bash.bashrc
# ROS brings an older UCX that PyTorch must not pick up.
ENV LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:$LD_LIBRARY_PATH
