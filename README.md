# Autonomous Systems with ROS 2

[![CI](https://github.com/lkk688/AutonomousSystem/actions/workflows/ci.yaml/badge.svg)](https://github.com/lkk688/AutonomousSystem/actions/workflows/ci.yaml)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy%20%7C%20Lyrical-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Teaching code for robotics and autonomous driving. Its main part is **[ad_stack](src/ad_stack/README.md)**, a complete
driving stack in which every algorithm can be exchanged in a YAML file and compared with the others, from classic
clustering and PID to recent neural networks.

![A left turn across oncoming traffic, in RViz](docs/images/left_turn.png)

*The car waits at a green light to turn left. Blue-green: its path. Yellow: where the oncoming cars are expected. Lower
left: distance over time; the red areas are occupied, so the plan (blue line) stays below them.*

> The software drives a simulated car. It never sends commands to a real vehicle.

**Contents:** [What is in it](#what-is-in-it) · [Installation](#installation) · [First steps](#first-steps) ·
[Choose algorithms](#choose-and-compare-algorithms) · [Networks](#neural-networks) ·
[Your own sensors](#your-own-sensors) · [Troubleshooting](#troubleshooting) ·
[For developers](#tests-and-contributing)

## What is in it

```mermaid
flowchart LR
  S[Simulator, recording<br>or sensors] --> L[Localization]
  S --> P[Perception]
  S --> T[Traffic lights]
  L --> K[Tracking]
  P --> K --> R[Prediction] --> D[Traffic rules] --> G[Path and speed<br>planning] --> C[Control]
  M[Map and routing] --> D
  T --> D
  C -. simulated car .-> S
```

| Task | You can choose from |
|---|---|
| Localization | dead reckoning, EKF, EKF with gyro offset |
| LiDAR SLAM | ICP (point, plane), NDT; loop closure; pose graph |
| LiDAR perception | RANSAC and clustering, PointPillars, CenterPoint |
| Cameras and LiDAR around the car | BEVFusion, FSHNet, StreamPETR, PETR, Sparse4Dv3, occupancy, MapTRv2 |
| Front camera | RF-DETR, lane lines (Hough, UFLDv2, CLRNet, CLRerNet, YOLOPv2), traffic lights |
| Prediction and rules | constant velocity, lanes, networks; lights, stop signs, right of way, crosswalks, lane changes |
| Planning | lattice, IDM, dynamic programming on the ST graph |
| Control | PID, pure pursuit, Stanley, LQR, MPC |
| End to end | SparseDrive, DiffusionDrive, Alpamayo |

| Package in `src/` | |
|---|---|
| [`ad_stack`](src/ad_stack/README.md), `ad_msgs` | the driving stack and its messages |
| `mycpackage`, `mypypackage`, `my_interfaces`, `cpp_parameters` | small examples for a first ROS 2 lesson, explained in [ROS 2 basics](docs/ros2_basics.md) |
| `velodyne`, `pylon_ros2_camera`, `isaac_ros_*`, `examples`, `ros_tutorials` | submodules of others, only needed for [that hardware](docs/hardware_and_isaac.md) |
| `yolopyinference` | older YOLO example for Isaac ROS on Humble, not maintained |

## Installation

```bash
git clone https://github.com/lkk688/AutonomousSystem.git
cd AutonomousSystem
```

The submodules are not needed for anything on this page. Then take **one** of these ways. Simulation, planning and
control need no GPU.

### A. Ubuntu 24.04 with ROS 2 Jazzy

Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) and the development tools
(`ros-dev-tools`), then:

```bash
source /opt/ros/jazzy/setup.bash
sudo rosdep init                     # only once per computer
rosdep update
rosdep install --from-paths src/ad_msgs src/ad_stack --ignore-src -y
colcon build --symlink-install --packages-up-to ad_stack
source install/setup.bash            # in every new terminal
```

Ubuntu 26.04 with ROS 2 Lyrical works the same way.

### B. Docker

```bash
# --build-arg TORCH_INDEX=cpu without an NVIDIA GPU; other cards: see the top of the Dockerfile
docker build -t myros2:jazzy -f docker/Dockerfile.jazzy docker

xhost +local:                        # lets the container open windows
docker run -it --rm --net=host --gpus all -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v $PWD:/ws myros2:jazzy
# inside, in /ws:
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to ad_stack && source install/setup.bash
```

Leave out `--gpus all` without an NVIDIA GPU.

### C. Ubuntu 22.04 or no administrator rights

[RoboStack](https://robostack.github.io/) brings ROS 2 Jazzy as conda packages (about 3 GB, needs conda):

```bash
bash src/ad_stack/scripts/setup_ros2_conda.sh ~/ros2_jazzy rviz
source ~/ros2_jazzy/activate.sh      # in every new terminal
colcon build --packages-up-to ad_stack && source install/setup.bash
```

Jetson Orin Nano and Thor: see [Jetson Orin Nano](src/ad_stack/README.md#jetson-orin-nano) and
[Jetson Thor](src/ad_stack/README.md#nvidia-cuda-bevfusion-on-a-jetson-thor).

## First steps

**1. Watch the car avoid a parked car.**

```bash
ros2 launch ad_stack closed_loop.launch.py scenario:=parked_car rviz:=true
```

![Candidate paths around a parked car](docs/images/parked_car.png)

*The planner tries several paths: red ones would hit the parked car, green ones are free, blue-green is the chosen
one.* Other scenarios: `pedestrian`, `lead_brakes`, `curvy_road`.

**2. Drive through a small town with traffic rules.** Every task is now a ROS 2 node of its own.

```bash
ros2 launch ad_stack stack.launch.py config:=town.yaml scenario:=left_turn rviz:=true
```

While it drives, choose **2D Goal Pose** in RViz and click on a lane: the car finds its way there. Other scenarios:
`red_light`, `yellow_light`, `blocked_exit`, `all_way_stop`, `side_road`, `crosswalk`, `lane_change`, `broken_down`,
`across_town`.

**3. Let it read the traffic lights with a camera.**

```bash
ros2 launch ad_stack stack.launch.py config:=town.yaml scenario:=red_light lights:=camera rviz:=true
```

![The car stops at a red light that it saw with its camera](docs/images/red_light_camera.png)

*Lower left: the simulated camera; switch on "Lights in the camera" in the list to see it. The red block is where the
car has to stop, the text above the car says why.*

**4. Look inside.**

```bash
ros2 node list
ros2 topic hz /plan                  # how often is a plan made?
ros2 topic echo /plan --field reason # why does it stop?
```

What the colours mean, and how to plot speed and errors: [Seeing what happens](src/ad_stack/README.md#seeing-what-happens).

## Choose and compare algorithms

`evaluate` drives every combination in a configuration and prints a table. It does not need RViz or a running ROS
system.

```bash
ros2 run ad_stack evaluate --list                    # all algorithms
ros2 run ad_stack evaluate compare_planning.yaml     # 2 path planners x 3 speed planners x 3 scenarios
```

A part of the result:

```
| scenario   | path_planner | speed_planner | result    | progress_% | time_s | min_gap_m |
|------------|--------------|---------------|-----------|------------|--------|-----------|
| pedestrian | lane_follow  | cruise        | COLLISION | 37.78      | 5.10   | 0.00      |
| pedestrian | lane_follow  | idm           | COLLISION | 37.74      | 5.10   | 0.00      |
| pedestrian | lane_follow  | st_dp         | goal      | 100.00     | 17.10  | 1.68      |
| pedestrian | lattice      | st_dp         | goal      | 100.00     | 13.60  | 1.38      |
```

Make your own experiment: copy this to `my_test.yaml` and run `ros2 run ad_stack evaluate my_test.yaml`.

```yaml
stack:                               # what is not listed uses the default
  localization: ekf
  path_planner: lattice
sweep:                               # every combination of these lists
  speed_planner: [idm, st_dp]
  lateral: [stanley, lqr, mpc]
scenarios:
  my_road:
    road: [[40, 0.0], [50, 0.03]]    # length in m, curvature in 1/m
    target_speed: 10.0
    agents: [{s: 60, d: 0.0, speed: 5.0}]     # a slow car ahead
```

Your own algorithm is a Python class with a name for the YAML file:
[Adding your own algorithm](src/ad_stack/README.md#adding-your-own-algorithm).

| Ready-made comparison | Question |
|---|---|
| `compare_planning.yaml` | Who stops for the pedestrian? |
| `compare_lateral.yaml` | Which controller follows a curvy road best? |
| `compare_perception.yaml` | What does a slope do to the ground removal? |
| `compare_prediction.yaml` | Why brake for a car that stays in its lane? |
| `compare_rules.yaml` | What goes wrong without traffic rules? |
| `compare_lights.yaml` | Is the map enough to find a traffic light? |

`ros2 run ad_stack evaluate_slam slam_sim.yaml --jobs 3` compares LiDAR SLAM methods.

## Neural networks

These need PyTorch (included in the Docker image), a GPU, and datasets and weights that you download under their own
licenses. Each section gives the commands, sources and measured results:

| | Data | Start with |
|---|---|---|
| [3D detection with LiDAR](src/ad_stack/README.md#ai-perception) | KITTI | `ros2 launch ad_stack detection.launch.py kitti:=2011_09_26_drive_0009 reliable:=true rviz:=true` |
| [LiDAR and six cameras](src/ad_stack/README.md#high-accuracy-surround-models) | nuScenes | `ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=bevfusion_fusion rviz:=true` |
| [Lane lines and road maps](src/ad_stack/README.md#lane-lines-and-road-maps) | CULane, nuScenes | `ros2 launch ad_stack lanes.launch.py nuscenes:=0 detector:=clrernet rviz:=true` |
| [Traffic lights](src/ad_stack/README.md#traffic-lights-from-a-camera) | BDD100K, nuScenes | `ros2 launch ad_stack lights.launch.py nuscenes:=0 rviz:=true` |

Without weights, `detector:=classical` finds lane lines with classic image processing.

What runs live, measured on recordings:

| Computer | Model | Output |
|---|---|---|
| RTX 5080 | BEVFusion, LiDAR and six cameras | 13 to 15 Hz |
| RTX 5080 | MapTRv2, road map from six cameras | 20 Hz |
| Jetson Thor | BEVFusion with NVIDIA's CUDA kernels (INT8) | 12 Hz |
| Jetson Orin Nano 8 GB | CenterPoint with TensorRT | 9.6 Hz |

## Your own sensors

```bash
ros2 launch ad_stack lidar.launch.py points:=/velodyne_points rviz:=true      # objects in a cloud, without a network
ros2 launch ad_stack slam.launch.py  points:=/velodyne_points rviz:=true      # map while driving
ros2 launch ad_stack lanes.launch.py image:=/camera/image camera_info:=/camera/camera_info detector:=classical
```

The same commands work with a rosbag that plays. Several LiDARs are merged as described in
[`rigs.yaml`](src/ad_stack/config/rigs.yaml).

## Troubleshooting

| Problem | Try |
|---|---|
| `package 'ad_stack' not found` | `source install/setup.bash` in this terminal |
| `No module named 'ad_msgs'` | build with `--packages-up-to ad_stack`, not `--packages-select` |
| `/objects` is much slower than the LiDAR | clouds are lost: add `reliable:=true` |
| RViz stays empty | wait some seconds for the simulator; check `ros2 topic list` in a second terminal |
| Nodes of other people appear | use your own number: `export ROS_DOMAIN_ID=42` |
| A model is missing its weights | the name of the variable is in the message; the section of the model says where to download |

## Tests and contributing

Every push is tested on Jazzy and Lyrical. Run the same before you open a pull request:

```bash
docker run --rm -v $PWD:/repo:ro ros:jazzy bash /repo/scripts/ci.sh lint
docker run --rm -v $PWD:/repo:ro ros:jazzy bash /repo/scripts/ci.sh ros        # about six minutes
```

More: [Tests and continuous integration](src/ad_stack/README.md#tests-and-continuous-integration). Exercises for a
course are at the end of most sections of the [ad_stack documentation](src/ad_stack/README.md).

## More documentation

- [ad_stack](src/ad_stack/README.md): all algorithms, models, results and exercises
- [ROS 2 basics](docs/ros2_basics.md): packages, messages and parameters, step by step
- [Basler, Velodyne and Isaac ROS](docs/hardware_and_isaac.md)
- [VS Code for ROS 2](docs/vscode.md)

## License

The code is under the [MIT License](LICENSE). Models, weights and datasets keep the licenses of their authors; several,
such as KITTI and nuScenes, do not allow commercial use.
