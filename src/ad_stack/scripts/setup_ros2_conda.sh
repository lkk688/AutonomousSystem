#!/bin/bash
# ROS 2 Jazzy without root or Docker, also on Ubuntu 22.04, from the RoboStack conda packages.
#   bash scripts/setup_ros2_conda.sh ~/ros2_jazzy        # about 2.5 GB; add rviz as 2nd argument
#   source ~/ros2_jazzy/activate.sh                      # in every terminal
# Copying the folder to another machine does not work; run the script there instead.
set -euo pipefail
DIR=$(realpath -m "${1:?give the folder to create}")
CONDA=${CONDA_EXE:-$(command -v conda || echo ~/miniconda3/bin/conda)}
[ ! -e "$DIR" ] || { echo "$DIR already exists"; exit 1; }
extra=(); [ "${2:-}" != rviz ] || extra=(ros-jazzy-rviz2)
"$CONDA" create -y -q -p "$DIR" --override-channels -c robostack-jazzy -c conda-forge python=3.12 \
    ros-jazzy-ros-base ros-jazzy-vision-msgs ros-jazzy-sensor-msgs-py ros-jazzy-tf2-ros \
    ros-jazzy-visualization-msgs ros-jazzy-message-filters ros-jazzy-cv-bridge \
    colcon-common-extensions scipy pyyaml pillow pytest "${extra[@]}"
cat > "$DIR/activate.sh" <<EOF
eval "\$("$CONDA" shell.bash activate "$DIR")"
EOF
echo "Done. Now run: source $DIR/activate.sh"
