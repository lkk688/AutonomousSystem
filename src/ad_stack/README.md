# ad_stack: a modular autonomous-driving teaching stack

Every stage of the stack is a small, replaceable Python class. A YAML file picks one algorithm
per stage, and `evaluate` runs any combination in closed loop and prints a table of metrics.

```
simulated or real sensors -> localization -> ground removal -> clustering -> tracking
                          -> path planning -> speed planning -> lateral + longitudinal control
```

> `ad_stack` drives only its built-in simulator. It publishes no commands to a real vehicle.

## Quick start (ROS 2 Jazzy)

```bash
rosdep install -i --from-path src/ad_stack -y
colcon build --symlink-install --packages-select ad_stack && . install/setup.bash

ros2 run ad_stack evaluate --list                      # available algorithms
ros2 run ad_stack evaluate compare_lateral.yaml        # compare steering controllers
ros2 run ad_stack evaluate full_stack.yaml --seeds 5 --csv results.csv

ros2 launch ad_stack closed_loop.launch.py scenario:=pedestrian
rviz2                                                  # fixed frame: map

# Run only the LiDAR perception on a Velodyne or a rosbag
ros2 launch ad_stack lidar.launch.py points:=/velodyne_points
```

If `ros2 topic hz /objects` is far below the sensor rate, clouds are being dropped: add
`reliable:=true` (the publisher must be reliable; check with `ros2 topic info -v`) or raise
`net.core.rmem_max`.

The core needs only NumPy, SciPy and PyYAML, so `python3 -m ad_stack.evaluate config/full_stack.yaml`
also works without ROS from this directory.

## Algorithms

| Stage | Options |
|---|---|
| `localization` | `ground_truth`, `dead_reckoning`, `ekf` |
| `perception` | `lidar`, `oracle` (ground-truth objects) |
| `ground_removal` | `height_threshold`, `ransac` |
| `clustering` | `euclidean`, `grid` |
| `tracker` | `none`, `kalman` with `association: nearest` or `hungarian` |
| `path_planner` | `lane_follow`, `lattice` |
| `speed_planner` | `cruise`, `idm`, `st_dp` |
| `lateral` | `pid`, `pure_pursuit`, `stanley`, `lqr`, `mpc` |
| `longitudinal` | `feedforward`, `pid` |

## Configuration

```yaml
stack:                         # anything left out uses the default
  localization: ekf
  lateral: {name: lqr, params: {r: 8.0}}
sweep:                         # optional: runs every combination of these lists
  speed_planner: [idm, st_dp]
  lateral: [stanley, mpc]
scenarios:
  my_road:
    road: [[40, 0.0], [50, 0.03]]        # [length m, curvature 1/m]
    target_speed: 10.0
    agents: [{s: 60, d: 0.0, speed: 5.0}]  # s along the road, d to the left
```

## Reading the results

| Column | Meaning |
|---|---|
| `result` | `goal`, `timeout` (still safe, e.g. waiting behind a stopped car) or `COLLISION` |
| `min_gap_m` | smallest distance to any object |
| `track_rms_m` | distance to the *planned path*; includes localization error |
| `loc_rms_m` | localization error |
| `recall_%`, `vel_rms` | objects found within 35 m, and their velocity error in m/s |
| `min_acc`, `max_lat_acc` | hardest braking and cornering in m/s² (comfort) |
| `*_ms` | mean compute time per 100 ms cycle on the machine running the test |

With `--seeds N`, numbers are averages and `result` is the worst case.

## Suggested exercises

1. `compare_planning.yaml`: why does `idm` hit the pedestrian although it brakes hard, while
   `st_dp` slows down early?
2. `compare_perception.yaml`: why does `height_threshold` crash on the slope?
3. Set `localization: dead_reckoning` in `full_stack.yaml`. Which metric fails first?
4. Run `parked_car` with `--seeds 20`. In some runs the car stops behind the obstacle and
   cannot get out. Find out why and improve `lattice`.

## LiDAR odometry, SLAM and map localization

`evaluate_slam` compares LiDAR localization methods the same way, on simulated or real data.

```bash
ros2 run ad_stack evaluate_slam slam_sim.yaml --jobs 3            # no download needed
ros2 run ad_stack evaluate_slam localization_sim.yaml --jobs 3    # localize in a prior map

ros2 run ad_stack fetch_kitti 2011_09_30_drive_0027 --out ~/kitti # 1.3 GB, LiDAR and GPS only
KITTI_ROOT=~/kitti ros2 run ad_stack evaluate_slam slam_kitti.yaml --jobs 3

ros2 launch ad_stack slam.launch.py points:=/velodyne_points      # live, one LiDAR
ros2 launch ad_stack slam.launch.py rig:=mkz_venus                # live, all LiDARs of the MKZ
```

| Option | Choices |
|---|---|
| `registration` | `icp_point`, `icp_plane`, `ndt` |
| `loop_closure` | `none`, `distance`, `scan_context` |
| `deskew` | `true`, `false` |
| `dataset` | `sim_city`, `kitti_raw` |

`ate_*` is the position error after aligning both trajectories, `drift_%` and `rot_deg/100m` are
the KITTI odometry metrics, and `loops` counts accepted loop closures. `--jobs` makes `ms_*` look
worse; use `--jobs 1` to compare speed.

Results on KITTI `2011_09_30_drive_0027` (about 700 m of city streets, 1106 sweeps):

| registration | loop_closure | ATE rms (m) | drift (%) | rotation (deg/100 m) |
|---|---|---|---|---|
| icp_point | none / scan_context | 0.34 / 0.35 | 0.57 / 0.58 | 0.47 / 0.44 |
| icp_plane | none / scan_context | 0.51 / 0.38 | 0.64 / 0.61 | 0.45 / 0.44 |
| ndt | none / scan_context | 0.66 / 0.41 | 0.69 / 0.61 | 0.46 / 0.44 |

The ground truth is GPS/IMU, which has errors of its own, so differences of a few centimetres
mean little.

Exercises:

1. `icp_point` is fine on KITTI but reports that the car hardly moves in `slam_sim.yaml`. Look at
   the rings a LiDAR draws on flat ground: what do they do when the car drives?
2. Replace `se3.normalize` with the identity. Why does odometry explode after about 40 sweeps on
   any dataset?
3. Set `max_drift: 10` in `slam`, which disables the consistency check for loops. Can you find a
   dataset where a wrong loop ruins the map?

### The MKZ sensor rig

[config/rigs.yaml](config/rigs.yaml) holds the calibrated poses and UDP ports of two vehicles. They
look the same from outside; `mkz_venus` has four VLP-16, and `mkz_mercury_1` has a VLP-32 in place
of one upright VLP-16. `rig_node` transforms all clouds into `base_link`, removes returns from the
vehicle body and merges them. The drivers must publish `/<name>/points`, for example
`/vlp16_202/points`, with synchronised clocks and per-point times. The calibration dates from the
vehicle's original use, so check it before relying on it.

## Adding your own algorithm

```python
# my_algorithms.py, anywhere on PYTHONPATH
from ad_stack.registry import register

@register('lateral', 'my_controller')
class MyController:
    def __init__(self, gain=1.0):
        self.gain = gain

    def steer(self, ego, path, dt):
        s, error = path.project(ego.x, ego.y)
        return -self.gain * error
```

Add `plugins: [my_algorithms]` to the YAML and use `lateral: my_controller`. The interface of
each stage is described at the top of its file in `ad_stack/modules/`.

## Limits of the simulator

Kinematic vehicle, box-shaped objects, scripted agents that do not react, and no occlusion-aware
planning. Good results here do not show that a combination is safe on a real car.
