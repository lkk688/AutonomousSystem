# ad_stack: a modular autonomous-driving teaching stack

Every stage of the stack is a small, replaceable Python class. A YAML file picks one algorithm
per stage, and `evaluate` runs any combination in closed loop and prints a table of metrics.

```
simulated or real sensors -> localization -> ground removal -> clustering -> tracking
                          -> prediction -> traffic rules -> path planning -> speed planning
                          -> lateral + longitudinal control
```

> `ad_stack` drives only its built-in simulator. It publishes no commands to a real vehicle.

## Quick start (ROS 2 Jazzy)

```bash
rosdep install -i --from-path src/ad_msgs src/ad_stack -y
colcon build --symlink-install --packages-up-to ad_stack && . install/setup.bash

ros2 run ad_stack evaluate --list                      # available algorithms
ros2 run ad_stack evaluate compare_lateral.yaml        # compare steering controllers
ros2 run ad_stack evaluate full_stack.yaml --seeds 5 --csv results.csv

ros2 launch ad_stack closed_loop.launch.py scenario:=pedestrian rviz:=true

# Run only the LiDAR perception on a Velodyne or a rosbag
ros2 launch ad_stack lidar.launch.py points:=/velodyne_points rviz:=true
```

If `ros2 topic hz /objects` is far below the sensor rate, clouds are being dropped: add
`reliable:=true` (the publisher must be reliable; check with `ros2 topic info -v`) or raise
`net.core.rmem_max`.

The core needs only NumPy, SciPy and PyYAML, so `python3 -m ad_stack.evaluate config/full_stack.yaml`
also works without ROS from this directory.

## Algorithms

`ros2 run ad_stack evaluate --list` prints all names.

| Stage | Options |
|---|---|
| `localization` | `ground_truth`, `dead_reckoning`, `ekf`, `ekf_bias` |
| `perception` | `lidar`, `oracle` (ground-truth objects) |
| `ground_removal` | `height_threshold`, `ransac` |
| `clustering` | `euclidean`, `grid` |
| `tracker` | `none`, `kalman` with `association: nearest` or `hungarian` |
| `prediction` | `constant_velocity`, `lane_follow`, `lane_map` (needs a map), `network` (keeps what a network predicted) |
| `decision` | `none`, `rules` (needs a map) |
| `lights` | `simulator`, `camera` |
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

## Seeing what happens

Add `rviz:=true` to any launch file. It opens RViz with a layout from `rviz/`:

| Launch file | Shows | Try it without a sensor |
|---|---|---|
| `closed_loop` | road, true and tracked objects, all candidate paths with their cost, predictions, ST graph | `scenario:=pedestrian` |
| `lidar` | cloud and clustered objects | `kitti:=2011_09_26_drive_0009 points:=/points` |
| `detection` | cloud, 3D boxes, the same boxes in the camera image | `kitti:=2011_09_26_drive_0009 reliable:=true` |
| `stack` | the same as `closed_loop`, from separate nodes | `scenario:=pedestrian` |
| `surround` | cloud, 3D boxes, road lines, predicted motion, plan, boxes in six images | `nuscenes:=0` |
| `lanes` | lane lines and the middle of the lane, in 3D and in the image | `nuscenes:=0` |
| `lights` | cloud, traffic lights in the camera image | `nuscenes:=scene-0095` |
| `slam` | map, current scan, driven path | `kitti:=2011_09_30_drive_0027 points:=/points reliable:=true` |

- **Candidate paths** (`lattice`): blue-green is the chosen one, green is free, red hits something. The
  number is the cost.
- **ST graph** (`st_dp`): time to the right, distance along the path upwards. Red is occupied by an object,
  orange is too close, the blue line is the plan. Passing below a red block means yielding,
  above it means going first.
- **Objects**: white text with class, id and speed; the arrow is the way travelled in one second. With
  `lidar` and `detection` speeds are relative to the car, so parked cars seem to move. Hide text or
  arrows under Displays > Objects > Namespaces.
- **Boxes in the image** do not fit? Then the calibration or the time stamps are wrong. `overlay_node` also runs
  alone, with any node that publishes `objects`.

Every node reports its output rate and delay on `/diagnostics`; `closed_loop` also publishes `debug/speed`,
`debug/lateral_error`, `debug/localization_error`, `debug/gap`, `debug/ms/...` and more as plain
numbers. Plot them with PlotJuggler:

```bash
sudo apt install ros-jazzy-plotjuggler-ros && ros2 run plotjuggler plotjuggler
```

For a Jetson without a screen, run RViz on another computer in the same network with the same `ROS_DOMAIN_ID`.

## Suggested exercises

1. `compare_planning.yaml`: why does `idm` hit the pedestrian although it brakes hard, while
   `st_dp` slows down early?
2. `compare_perception.yaml`: why does `height_threshold` crash on the slope?
3. Set `localization: dead_reckoning` in `full_stack.yaml`. Which metric fails first?
4. Run `parked_car` with `--seeds 20` and smaller values of `margin` and `comfort` in `lattice`. When does the
   car touch the obstacle, and when does it stop behind it?

## The stack as separate nodes

`closed_loop` computes everything in one process, step by step. On a car each task is a node of its own, with
real delays, and any of them can fail:

```bash
ros2 launch ad_stack stack.launch.py scenario:=pedestrian rviz:=true
```

```
sim_node --ego_sensors--> localization_node --odom---------------+------------------+
         --points-------> lidar_node --objects--> tracking_node --tracks--> planning_node --plan--> control_node
         --route, traffic_lights---------------------------------^
         <--control_command-------------------------------------------------------------------------+
```

- All nodes read the same YAML file as `evaluate`, so an algorithm is chosen in one place.
- `tracking_node` takes `objects` from any perception node and the motion of the car, and tracks in a fixed
  frame: parked cars stand still. Its messages are in the package `ad_msgs`.
- Each stage watches the one before it: without tracks for 0.5 s the plan is to stop, without a plan
  `control_node` brakes, and without commands the simulated car brakes by itself. Try it: stop a node
  while it runs, for example `pkill -f lidar_node`.
- At the end of a run the simulator prints `RESULT`, to compare with `evaluate`.

| `full_stack.yaml` | One process: time, smallest gap | Separate nodes |
|---|---|---|
| `curvy_road` | 16.6 s, - | 16.6 s, - |
| `parked_car` | 18.8 s, 1.02 m | 18.6 s, 0.94 m |
| `pedestrian` | 13.6 s, 1.16 m | 13.6 s, 1.43 m |
| `lead_brakes` | 20 s, 1.71 m | 20 s, 1.51 m |

**On recordings (shadow mode).** The recorded car does not obey; the stack shows what it would do. The route
is the way that the car really took.

```bash
ros2 launch ad_stack stack.launch.py source:=nuscenes scene:=0 perception:=surround model:=sparsedrive rviz:=true
```

One nuScenes scene, medians over 10 s:

| Perception | Objects | Steering against the human driver | Acceleration | Cloud to plan |
|---|---|---|---|---|
| `surround`, `sparsedrive`, RTX 5080 | 12 | 0.8 degrees apart | 1.0 m/s² | 133 ms |
| `lidar` (clustering), CPU | 98 | 5.9 degrees apart | -7.1 m/s²: brakes all the time | 184 ms |

Clustering takes every bush for an object, which does not matter in the simulator.

With `source:=none` the nodes wait for real sensors: `ego_sensors`, `initialpose`, `route` and a cloud. No node
here passes `control_command` to a vehicle.

**Prediction.** `evaluate compare_prediction.yaml`: in a curve, constant velocity predicts that oncoming cars
leave their lane and hit ours, so the car brakes with 7 m/s² for nothing. `lane_follow` lets them
follow the road, and the car does not brake at all.

Exercises:

1. Plot `debug/lateral_error` while you add `time.sleep(0.2)` to `on_tracks` in `planning_node`. From which delay
   on does the car swing?
2. `control_node` uses the newest position but an older plan. Predict the position by the delay of the
   actuators before steering. Does `track_rms_m` improve?
3. `lane_follow` still treats a pedestrian on the kerb as standing. Write a prediction that assumes the
   worst, and measure how much slower the car gets.

## Map, routing and traffic rules

`town.yaml` is a small town with traffic lights, an all-way stop, a side road, a crosswalk and other drivers.

```bash
ros2 run ad_stack evaluate town.yaml                     # all scenarios, one table
ros2 launch ad_stack stack.launch.py config:=town.yaml scenario:=left_turn rviz:=true
```

Choose a goal with **2D Goal Pose** in RViz while the car drives: `routing_node` finds the way and the car goes
there. The arrow sets the direction, and so the side of the road.

- **Map** (`town_map.yaml`, `road_map.py`): a lane is one line, `[x, y, heading]` of its start and its end.
  Which lanes connect, lie side by side or cross, and who gives way, is worked out from that.
- **Routing**: the cheapest way over the lanes (Dijkstra); a lane change costs as much as 30 m.
- **Decision** (`modules/decision.py`): a rule does not brake, it puts a wall across the road, and the speed
  planner stops there. So each rule works with each speed planner. RViz shows the walls in red and, above the
  car, what it reacts to.
- **Lights** come from the simulator (`traffic_lights`) or from a camera, see
  [Traffic lights from a camera](#traffic-lights-from-a-camera). A light that nobody reports counts as red.

| Rule | What it does | Without it |
|---|---|---|
| `traffic_light` | stops at red, and at yellow if that is possible without braking hard | `red_light`: runs the light |
| `stop_sign` | stops, waits 2 s, lets those go who came first | `all_way_stop`: runs the sign |
| `give_way` | left turns and side roads wait for a gap | `side_road`: brakes with 7 m/s² in the junction |
| `crosswalk` | waits for people on the crosswalk or about to enter it | `crosswalk`: passes 1.6 m in front of them |
| `keep_clear` | does not enter a junction without room behind it | `blocked_exit`: drives in and waits there |
| `lane_change` | changes lanes for the route and to pass a standing car | `broken_down`: waits forever |
| `destination` | stops at the goal | |

`violations` in the table comes from a referee in the simulator that knows nothing about the decision module:
`red light`, `stop sign`, `crosswalk`, `wrong lane`, `speeding`, `blocks junction`, and `cut in` when another
driver has to brake hard. Switch rules off or add your own (`@register('rule', ...)`) in the YAML file:

```yaml
decision: {name: rules, params: {rules: [traffic_light, stop_sign, my_rule]}}
```

Ten scenarios with five noise seeds each, without a collision:

| | Reached the goal | Runs with a violation | Hardest braking, mean (worst) |
|---|---|---|---|
| `town.yaml`: true objects, `st_dp` | 50 of 50 | 0 | 2.7 (4.9) m/s² |
| `speed_planner: idm` | 50 of 50 | 0 | 2.5 (5.6) m/s² |
| `perception: lidar` | 50 of 50 | 1 | 3.6 (7.0) m/s² |

Clustering sees cars only from about 40 m on and sometimes loses them for a moment, so the car brakes later and
harder. In `blocked_exit` it may miss the car that blocks the exit: in 2 of 32 runs ours enters the junction
and waits there.

Speed planners look only a few seconds ahead, so the decision module lowers the speed early, far before a red light
(`stop_decel`, `slow_speed`). Nobody brakes for a car that is still behind and drives the same way: that driver
has to keep the distance.

- `prediction: lane_map` expects others to follow their lane and to stop at a red light or a stop sign.
  In these scenarios the results are the same as with `constant_velocity`.
- `localization: ekf_bias` estimates the offset of the gyro. With `ekf` the heading drifts at a long red light,
  because GNSS tells nothing about the heading of a car that stands; one run ended in the wrong lane.
- `compare_rules.yaml` runs every scenario with and without rules.

Limits: lanes only, no areas such as parking lots; no turning on red; a lane change that has begun is not
cancelled; a yellow light 23 m ahead at 10 m/s makes `st_dp` brake with 5 m/s² where 2.2 would do, because it
plans only 5 s ahead.

Exercises:

1. Remove one rule at a time in `town.yaml`. Which scenarios change, and which violations appear?
2. `give_way` waits at the stop line. Drivers usually roll into the junction and wait there for a gap in the
   oncoming traffic. Add that, and measure the time in `left_turn`.
3. Cancel a lane change when a fast car appears from behind.
4. Draw a roundabout in a map of your own. Which rules still work?

### Traffic lights from a camera

```bash
ros2 launch ad_stack stack.launch.py config:=town.yaml scenario:=red_light lights:=camera rviz:=true   # simulated camera
ros2 launch ad_stack lights.launch.py nuscenes:=scene-0095 rviz:=true                                   # real images
ros2 run ad_stack evaluate compare_lights.yaml                                                          # without ROS
```

In RViz, switch on "Lights in the camera" for the first one. A light is read in four steps (`modules/traffic_lights.py`):

1. **Where?** The map says where the lights hang, and the position of the car where that is in the image.
2. **Detect** lights around there and **match** them with the map. An error of the pose moves all lights alike, so
   the common offset is found first.
3. **Classify** each one: red, yellow, green or unknown.
4. **Remember**: the readings of the last 0.5 s vote, so one wrong reading changes nothing. After 1 s without a
   reading the light is unknown, and the car stops.

Without a map (`lights_from:=none`) all lights are found and drawn, but nobody knows which one is ours.

Why not skip the detector and trust the map? While the car waits, its heading drifts by a few degrees, which is
more than the distance between two lights. In `compare_lights.yaml` (six of the scenarios, two seeds), `detector:
map` loses the lights and runs out of time in `yellow_light` and `blocked_exit`. With a detector, everything is as
with the lights from the simulator.

**Classifiers**, on 8690 labelled lights of BDD100K at least 10 pixels high:

| `classifier` | Red found | Green found | Yellow found | Red taken for green | At night |
|---|---|---|---|---|---|
| `colour`: thresholds, no training | 77 % | 73 % | 63 % | 6.4 % | 84 % |
| `autoware`: MobileNetV2, trained in Japan | 85 % | 87 % | 54 % | 2.0 % | 91 % |
| `cnn`: small network, trained here | **92 %** | **97 %** | 51 % | **0.6 %** | **97 %** |

Lights in Japan lie on their side. Shown upright ones from the USA, `autoware` takes every fourth green light for
red, so they are turned first. Yellow is rare (219 of 11,800 lights for training), and more than half of what `cnn`
calls yellow is not.

**Detectors** in the whole image, without a map, on all 4946 test images (RTX 5080):

| `detector` | Lights found | Time |
|---|---|---|
| `autoware_lights`: YOLOX-s, made for parts of an image | 22 % | 25 ms |
| `rfdetr`, small / large | 58 / 66 % | 21 / 25 ms |
| `rfdetr`, small, `tile: 480` | 79 % | 43 ms |

**With a map**, `rfdetr` small gets only the part of the image that matters and finds 88 % of the 400 lights that
the nuScenes map expects in ten scenes; `autoware_lights` finds 29 % and `lamps` (glowing spots, no network) 19 %.
nuScenes has no labels for the colours. As a small check: of the five times that the car drove over a stop line, the
light was read as green four times (once with a red arrow for the left lane); the fifth was a right turn at red, and
the image shows that it was red.

Train `cnn` yourself in a few minutes, also with your own images:

```bash
# samples.json and data/ of https://huggingface.co/datasets/dgural/bdd100k (for teaching and research)
python3 -m ad_stack.nn.train_light_classifier ~/bdd100k_val $LIGHT_MODELS/light_classifier_bdd.onnx
BDD_ROOT=~/bdd100k_val ros2 run ad_stack evaluate_lights lights_bdd.yaml --frames 500
```

`LIGHT_MODELS` is the folder with the weights. Those of Autoware (Apache 2.0) are
`traffic_light_classifier_mobilenetv2_batch_1.onnx` from
[traffic_light_classifier](https://huggingface.co/AutowareFoundation/traffic_light_classifier) and
`tlr_car_ped_yolox_s_batch_1.onnx` from
[traffic_light_fine_detector](https://huggingface.co/AutowareFoundation/traffic_light_fine_detector).

Limits: arrows are read by their colour only, and only separate arrow lights get a name of their own; flashing lights
and lights that are switched off are not handled; the simulated camera draws simple shapes, which networks were
not trained for, so use `lamps` there.

Exercises:

1. `cnn` is weak at yellow. Give it more: weight the classes, or copy yellow lights with more jitter.
2. A light that was green cannot turn red without yellow. Put that into `Memory`. Does it help, and what happens
   if yellow was missed?
3. Measure how far away a light is when it is first read correctly. At 15 m/s, is that enough to stop?

## Closed loop with camera images

The simulators above have no camera images, so networks cannot drive in them. `sim_driver.py` makes our models and our
planner a driver for simulators that show realistic images and ask for a plan (`act(observation) -> plan`). It was
written for closedloop-drive, a platform of our lab that runs reconstructed real scenes (NVIDIA NuRec) in AlpaSim
and CARLA 1.0. The platform is not public yet; the scenes have a license of their own.

| `variant` in `config/sim_driver.yaml` | Detection | Plan |
|---|---|---|
| `stack_sparse4d` | Sparse4Dv3 | our tracking, prediction and planning |
| `stack_sparsedrive` | SparseDrive | our tracking, prediction and planning |
| `stack_sparsedrive_motion` | SparseDrive | our tracking and planning, its prediction of the other cars |
| `sparsedrive`, `diffusiondrive` | (end to end) | by the network itself |

```bash
export AD_REPOS=... AD_WEIGHTS=... AD_SCENES='/path/to/scenes/*/*.usdz'
python -m cldrive.drivers.server ad_stack.sim_driver:Driver --port 6800 \
    --kwargs '{"config": "config/sim_driver.yaml", "variant": "stack_sparse4d"}'
python3 -m ad_stack.draw_sim <run>/ad_stack/<scene> drive.mp4      # six cameras, boxes, plan, bird's-eye view
```

- **Cameras** (`fisheye.py`): the cars in these scenes have five wide-angle cameras, the networks were trained with
  six pinhole cameras of nuScenes. The images are converted with the calibration of each scene. The same way
  works for other wide-angle cameras.
- **Route:** the simulator shows the next 80 m again and again. `RouteMemory` joins the pieces, because the planners
  need a path whose beginning stays the same.
- There is no map and there are no traffic lights in what the driver sees, so the traffic rules are off. It drives on
  at the speed of the start, between 8 and 15 m/s.

## Our sensors in CARLA

CARLA 1.0 renders images and LiDAR, so the networks can work there, and the rig can be the one on the lab's MKZ: five
LiDARs, six cameras, radar, IMU and GNSS (`config/carla_rigs.yaml`). A second rig copies the car of nuScenes, which
recorded the training data of most surround models. Both can hang on the same car in the same drive, so a difference
between them comes from the sensors and not from the traffic.

```bash
bash scripts/setup_carla.sh ~/carla --maps             # no root; Ubuntu 22.04 or 24.04; 20 GB to download
source ~/carla/activate.sh && carla_server &           # low quality: 7 GB of GPU memory with one rig

# record drives with both rigs, then compare 18 combinations of sensors and models on them
python3 -m ad_stack.carla_record ~/data/carla/a --rig mkz+nuscenes --town Town10HD_Opt --weather ClearNoon --frames 200
AD_CARLA_DATA=~/data/carla python3 -m ad_stack.evaluate_carla config/carla_detection.yaml --only cluster pointpillars

# let the stack drive, with the true objects or with a network as its eyes
python3 -m ad_stack.carla_drive config/carla_drive.yaml --only oracle pointpillars --routes 3
```

What makes the recordings closer to a real car:

- **LiDAR:** the world moves in small steps while a LiDAR turns, so points of a moving car are distorted as on the real
  sensor. The beams have the angles of the real models.
- **Reflectivity** (`reflectivity.py`): CARLA gives no usable intensity, and a network that gets a constant misses most
  cars. We draw it from what nuScenes and KITTI measured on cars, people and roads. This raised the share of cars that
  the KITTI networks find from 30 % to 78 %.
- **Roads** (`carla_map.py`): the OpenDRIVE map becomes a `RoadMap`, so routing and traffic rules work unchanged.

**3D detection**, 24 drives in 6 towns and 4 kinds of weather. None of the networks saw CARLA in training. Average
precision in %, as in nuScenes:

| Model (trained on) | Sensors | Vehicle | Pedestrian | Cyclist | Mean |
|---|---|---|---|---|---|
| BEVFusion, LiDAR and cameras (nuScenes) | MKZ: Pandar40, 6 cameras | 62 | 91 | 73 | **75** |
| | nuScenes rig | 61 | 86 | 63 | 70 |
| BEVFusion, LiDAR only (nuScenes) | MKZ: Pandar40 | 53 | 90 | 66 | 69 |
| | MKZ: all five LiDARs | 56 | 90 | 60 | 69 |
| | nuScenes rig | 54 | 85 | 51 | 63 |
| FSHNet (nuScenes) | MKZ: Pandar40 | 47 | 91 | 57 | 65 |
| | MKZ: all five LiDARs | 31 | 92 | 30 | 51 |
| | nuScenes rig | 52 | 85 | 51 | 63 |
| PointPillars (KITTI) | MKZ: Pandar40 | 32 | 57 | 26 | 38 |
| CenterPoint, dropped beams (KITTI) | MKZ: Pandar40 | 25 | 49 | 5 | 27 |
| | MKZ: one VLP-16 | 24 | 26 | 2 | 18 |
| Sparse4D (nuScenes) | MKZ: 6 cameras | 30 | 30 | 21 | 27 |
| | nuScenes rig | 30 | 29 | 18 | 26 |
| SparseDrive (nuScenes) | MKZ: 6 cameras | 28 | 23 | 18 | 23 |
| | nuScenes rig | 27 | 24 | 18 | 23 |
| StreamPETR (nuScenes) | MKZ: 6 cameras | 27 | 33 | 24 | 28 |
| | nuScenes rig | 12 | 20 | 13 | 15 |
| Clustering | MKZ: Pandar40 | 4 | 21 | 0 | 8 |

- Networks trained on nuScenes lose nothing with our sensors. Five LiDARs are not better than the one on top for them:
  they never saw such dense clouds.
- Rain costs most: BEVFusion falls from 83 % at noon to 63 %.
- Networks with cameras only are far below their results on nuScenes. We have not checked how much of this is due to
  rendered images.

**Driving.** The same planner and controller with different eyes, 12 routes in Town10HD with other traffic and people, each
driven once. The *guard* (`guard` in `config/carla_drive.yaml`) is a safety net without learning: it stops for LiDAR
points that stand in the planned path, also when the network reports nothing there.

| Perception | Goal reached | Hit something ahead | Contact at the side | Hit from behind | Out of time |
|---|---|---|---|---|---|
| True objects, `st_dp` planner | 12 | 0 | 0 | 0 | 0 |
| True objects, `idm` planner | 12 | 0 | 0 | 0 | 0 |
| BEVFusion, LiDAR and cameras | 8 | 3 | 1 | 0 | 0 |
| **with guard** | **12** | 0 | 0 | 0 | 0 |
| BEVFusion, LiDAR only | 6 | 4 | 2 | 0 | 0 |
| Sparse4D, cameras only | 10 | 1 | 1 | 0 | 0 |
| with guard | 11 | 0 | 0 | 1 | 0 |
| PointPillars | 7 | 4 | 1 | 0 | 0 |
| **with guard** | **12** | 0 | 0 | 0 | 0 |
| CenterPoint, dropped beams | 5 | 4 | 2 | 1 | 0 |
| with guard | 9 | 0 | 0 | 1 | 2 |
| Clustering | 8 | 1 | 0 | 0 | 3 |

- Most collisions are with large trucks that stand or crawl ahead and that the network does not see. The guard prevents
  all of them here.
- A better detector is not always a better driver: Sparse4D has 27 % in the table above and BEVFusion with LiDAR 69 %, but
  Sparse4D arrives more often. One missed truck ends a drive, however good the average is.
- False boxes cost time: CenterPoint keeps seeing a car beside ours and waits forever, and clustering brakes so often
  that it is still on its way after 180 s.
- No red light was run, but the state of the lights comes from the simulator. With 12 drives, a difference of one or two
  means nothing.

**Limits:** vehicles have coarse hulls for the LiDAR, reflectivity is drawn and not simulated, and the images look paler
than real ones. Use the numbers to compare models with each other, not to predict results on the road.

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

### Localization with IMU, wheels, GNSS and LiDAR

SLAM alone is not enough to drive: it is 10 Hz and late, and it does not know where it is on Earth. `fusion.py` is an
error-state Kalman filter. The IMU carries the pose on 100 times per second; wheels, GNSS and LiDAR correct it. A LiDAR
pose is about 0.1 s old when it is ready, so the filter goes back to that time and computes the rest again.

```bash
ros2 run ad_stack evaluate_fusion fusion_sim.yaml --jobs 4                 # the table below, no download
ros2 launch ad_stack fusion.launch.py simulate:=true rviz:=true            # the same drive, live
ros2 launch ad_stack fusion.launch.py simulate:=true case:="LiDAR, GNSS jumps 5 m" rviz:=true
# your sensors
ros2 launch ad_stack fusion.launch.py imu:=/imu/data gnss:=/fix wheel_speed:=/wheel_speed points:=/velodyne_points
```

| Sensors besides IMU and wheels | RMS error | Largest error |
|---|---|---|
| none | 2.22 m | 3.57 m |
| GNSS, 0.05 m | 0.02 m | 0.06 m |
| GNSS, 1 m | 1.08 m | 1.74 m |
| GNSS, 0.05 m, nothing for 60 % of the drive | 0.11 m | 0.21 m |
| GNSS, 0.05 m, wrong by 5 m for 20 % of the drive | **1.80 m** | 5.31 m |
| LiDAR | 1.57 m | 2.38 m |
| LiDAR and GNSS, 0.05 m | 0.05 m | 0.13 m |
| LiDAR and GNSS, 1 m | 0.78 m | 1.11 m |
| LiDAR and GNSS with the gap | 0.06 m | 0.10 m |
| LiDAR and GNSS that is wrong by 5 m | **0.06 m** | 0.14 m |
| LiDAR and a prior map, no GNSS | 0.01 m | 0.01 m |

One simulated drive of 40 s with a VLP-16, started 0.6 m and 2° off. Without GNSS or a map nothing can correct that
start, which is most of the 1.57 m. The simulated world is flat, does not change and matches its map exactly: expect
several centimetres on a road.

How it works:

- **With a prior map** (`map:=map.npy`, from `evaluate_slam --save-map`), LiDAR, GNSS and wheels all correct one filter.
  Give the first pose with *2D Pose Estimate* in RViz, or drive 3 m with GNSS. GNSS is only used if `origin` in the
  config says where the map lies.
- **Without one**, LiDAR builds its own map in the frame `odom`, which is smooth and drifts slowly. GNSS only decides how
  `odom` lies in `map`. If GNSS and a map under construction corrected the same filter, the heading error of the start
  would be built into the map and never leave it.

| Topic | Type | |
|---|---|---|
| `imu` | `sensor_msgs/Imu` | needed; 100 Hz or more |
| `wheel_speed` | `geometry_msgs/TwistWithCovarianceStamped` | `linear.x`, m/s |
| `gnss` | `sensor_msgs/NavSatFix` | its covariance is used |
| `points` | `sensor_msgs/PointCloud2` | with a time per point; `rig:=` merges several LiDARs |
| `odom` | `nav_msgs/Odometry` | result, in the frame `map`, 50 Hz; also as transforms `map` → `odom` → `base_link` |

Put the positions of IMU and antenna on **your** car into [fusion_live.yaml](config/fusion_live.yaml). All clocks must
agree: at 15 m/s, 10 ms are 15 cm. `/diagnostics` reports the gyro offset, rejected measurements and how well LiDAR fits.

Exercises:

1. Set `imu_position` to zero in the `fusion` part only (`fusion: {imu: {position: [0, 0, 0]}}`). Where on the road does the
   error grow, and why?
2. GNSS alone believes a jump after 2 seconds (`patience`). Make it larger. What breaks in exchange?
3. Compare `registration: icp_point`, `icp_plane` and `ndt` in the case `LiDAR, no GNSS`.

### The MKZ sensor rig

[config/rigs.yaml](config/rigs.yaml) holds the calibrated poses and UDP ports of two vehicles. They
look the same from outside; `mkz_venus` has four VLP-16, and `mkz_mercury_1` has a VLP-32 in place
of one upright VLP-16. `rig_node` transforms all clouds into `base_link`, removes returns from the
vehicle body and merges them. The drivers must publish `/<name>/points`, for example
`/vlp16_202/points`, with synchronised clocks and per-point times. The calibration dates from the
vehicle's original use, so check it before relying on it.

## AI perception

`evaluate_detection` compares 3D object detectors on the KITTI validation set with the official
KITTI metric. Classical clustering, learned networks and camera fusion appear in one table.

### Setup

The AI modules need PyTorch. [docker/Dockerfile.jazzy](../../docker/Dockerfile.jazzy) contains
everything for x86_64; its header explains which PyTorch build fits which GPU.

| What | Where |
|---|---|
| KITTI object data (`training/velodyne`, `image_2`, `calib`, `label_2`) | [KITTI website](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d), point `KITTI_ROOT` to it |
| `pointpillar_7728.pth` | the PointPillar model of the [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) model zoo, point `MODEL_ROOT` to its folder |
| `centerpoint_kitti.pth` | train it yourself, see below |
| RF-DETR | downloaded on first use |

### Commands

```bash
export KITTI_ROOT=~/kitti MODEL_ROOT=~/models
ros2 run ad_stack evaluate_detection detection_kitti.yaml --frames 500 --jobs 2

# Live: play a KITTI drive with LiDAR and camera, detect, fuse and track
ros2 launch ad_stack detection.launch.py config:=detection_fusion_live.yaml \
    kitti:=2011_09_26_drive_0009 reliable:=true

# Train CenterPoint, on this machine or as a Slurm job
python3 -m ad_stack.nn.train_centerpoint --out runs/centerpoint
sbatch scripts/train_centerpoint.sbatch

# Export to ONNX, to run without PyTorch; nn/trt.py turns that into a TensorRT engine
python3 -m ad_stack.nn.pointpillars pointpillar_7728.pth pointpillars.onnx
```

| Option | Choices |
|---|---|
| `detector3d` | `cluster`, `pointpillars`, `centerpoint` |
| `camera_detector` | `none`, `rfdetr` (`size: nano`, `small`, `medium` or `large`) |
| `fusion` | `none`, `camera_label` (the camera names LiDAR clusters), `score` (both vote) |

### Results

3D AP40 at moderate difficulty on all 3769 validation frames (required overlap: car 0.7, others 0.5):

| Detector | Car | Pedestrian | Cyclist |
|---|---|---|---|
| `cluster` | 0.5 | 0.1 | 0.0 |
| `cluster` + camera (`camera_label`) | 1.0 | 0.1 | 0.0 |
| `pointpillars` | 78.5 | 51.5 | 63.5 |
| `pointpillars` + camera (`score`) | 78.6 | 53.7 | 61.7 |
| `centerpoint`, trained here | 72.5 | 40.3 | 56.6 |

As a check of the metric, the PointPillars checkpoint scores 77.34 (AP11, car) here; OpenPCDet
publishes 77.28.

**Sparser LiDARs.** Keeping only some of the 64 lasers imitates a cheaper sensor
(car / pedestrian / cyclist):

| Beams | `pointpillars` | `centerpoint` | `centerpoint`, trained with `--beams 64 32 16` |
|---|---|---|---|
| 64 | 78.5 / 51.5 / 63.5 | 72.5 / 40.3 / 56.6 | 70.6 / 42.4 / 50.9 |
| 32 | 70.7 / 41.7 / 48.5 | 64.4 / 27.8 / 38.6 | 66.0 / 43.3 / 48.1 |
| 16 | 56.1 / 18.7 / 21.0 | 47.5 / 12.0 / 8.0 | **57.9 / 39.6 / 36.3** |

Each model was trained once, so differences of a point or two may be chance.

**Speed**, median per frame in one process:

| | RTX 5080 | TITAN V |
|---|---|---|
| `pointpillars` | 12 ms | 26 ms |
| RF-DETR small / large | 7 / 10 ms | 16 / 24 ms |

### Using your own LiDAR

The networks were trained on a 64-beam Velodyne 1.73 m above the ground, looking forward.
Set `sensor_height` and `intensity_scale` (0.0039 for intensities 0..255) in
`detection.launch.py`. With 16 or 32 beams, use a CenterPoint trained with `--beams 64 32 16` (or
`BEAMS="64 32 16"` for the Slurm script). Thinned KITTI scans are only an imitation: a VLP-16 also
has a different vertical field of view, so measure on your own data before trusting it.

### Exercises

1. `cluster` finds many objects, so why is its AP near zero? Compare BEV and 3D AP, then lower the
   required overlap in `kitti_eval.py`.
2. `score` fusion helps pedestrians but hurts cyclists. COCO has no cyclist class; look at
   `merge_riders` in `modules/camera.py` and at the images where it fails.
3. Keep only every fourth LiDAR ring to imitate a 16-beam sensor. How much AP is left?

## High-accuracy surround models

These large pre-trained models use all six cameras, the LiDAR or both. They need a strong GPU and
libraries that conflict with each other, so each one can run **in its own Python environment**: a
`python` entry in the YAML starts it as a child process. The rest of the stack does not need to
know.

| Model in the config | Input | Output |
|---|---|---|
| `bevfusion_lidar` | LiDAR | 3D boxes with velocity |
| `bevfusion_fusion` | LiDAR + 6 cameras | 3D boxes with velocity |
| `bevfusion_crossattn` | LiDAR + 6 cameras, joined by cross-attention | 3D boxes with velocity |
| `petr` | 6 cameras | 3D boxes with velocity |
| `streampetr` | 6 cameras over time | 3D boxes with velocity |
| `occupancy_camera` | 6 cameras | semantic occupancy grid |
| `occupancy_fusion` | LiDAR + 6 cameras | semantic occupancy grid |
| `alpamayo` | 4 cameras + ego motion | trajectory and an explanation in words |

```bash
export NUSCENES_ROOT=/path/to/nuscenes            # samples/, sweeps/, v1.0-trainval/, gts/
export AD_MMDET3D_PYTHON=/path/to/env/bin/python  # mmdet3d 1.4, nuscenes-devkit; see below
export AD_MMDET3D_ROOT=/path/to/mmdetection3d     # with the BEVFusion and StreamPETR projects
export AD_DDM_ROOT=/path/to/DeepDataMiningLearning

$AD_MMDET3D_PYTHON -m ad_stack.evaluate_surround config/surround_nuscenes.yaml --scenes 10
$AD_MMDET3D_PYTHON -m ad_stack.evaluate_surround config/surround_nuscenes.yaml \
    --scenes 0 --jobs 4 --only bevfusion_fusion streampetr           # full validation split
sbatch scripts/evaluate_surround.sbatch config/surround_nuscenes.yaml --scenes 0 --jobs 4

# End to end: AD_ALPAMAYO_ROOT and AD_ALPAMAYO_PYTHON as described in config/end_to_end.yaml
$AD_MMDET3D_PYTHON -m ad_stack.evaluate_surround config/end_to_end.yaml --clips 40
```

Results on the full nuScenes validation split (6019 frames), with the official metric:

| Model | NDS | mAP | Car AP | Pedestrian AP | Bicycle AP | Published NDS / mAP |
|---|---|---|---|---|---|---|
| `bevfusion_lidar` | 0.696 | 0.649 | 0.872 | 0.869 | 0.553 | 0.696 / 0.649 |
| `bevfusion_fusion` | **0.714** | **0.687** | 0.894 | 0.881 | 0.629 | 0.714 / 0.686 |
| `bevfusion_crossattn` | 0.690 | 0.643 | 0.873 | 0.859 | 0.532 | - |
| `streampetr` | 0.571 | 0.482 | 0.664 | 0.544 | 0.485 | 0.571 / 0.482 |
| `petr` | 0.391 | 0.383 | 0.574 | 0.452 | 0.347 | 0.426 / 0.378 |

| Model | mIoU | Geometric IoU | Car | Pedestrian | Road |
|---|---|---|---|---|---|
| `occupancy_camera` | 0.261 | 0.616 | 0.375 | 0.118 | 0.741 |

| Model | Clips | Mean error | Median | 10th to 90th percentile | After 1 s | After 3 s |
|---|---|---|---|---|---|---|
| `alpamayo` | 40 | 2.52 m | 1.54 m | 0.47 to 6.36 m | 0.15 m | 1.89 m |

Things to know:

- **PETR** finds objects as well as published (mAP), but its NDS is lower, also in MMDetection3D's own
  evaluation of the same weights. The difference is in the size and attribute errors of the score,
  most likely in the attributes (moving or parked), which are derived from the velocity. A single
  image says little about velocity.
- **Subsets.** NDS on a few scenes can differ from the full split by several points. Compare models
  on the same scenes, and quote only full-split numbers.
- **LiDAR history in MMDetection3D 1.4.** Its `LoadPointsFromMultiSweeps` applies the translation
  between sweeps in the wrong frame when it reads version 2 info files. The shift is centimetres
  and grows as the vehicle turns. This package computes the alignment itself. Putting the error
  back on purpose lowers `bevfusion_lidar` from 0.696 / 0.649 to 0.692 / 0.644 (NDS / mAP).
- **Data leakage.** `occupancy_fusion` was trained on validation scenes as well, so its score is
  too high. It is off by default. `occupancy_camera` was trained on training scenes only.
- **End-to-end errors** are open loop: the model never has to live with its own mistakes. Errors
  vary a lot between clips, so look at the distribution, not at single clips.
- **Licences.** The Alpamayo weights and nuScenes are for non-commercial use.

### Newer models

| Model | Config | Input | Output | Needs |
|---|---|---|---|---|
| `fshnet` (2025) | `surround_nuscenes.yaml` | LiDAR | 3D boxes | PyTorch, spconv |
| `sparse4dv3` (2023) | `surround_sparse.yaml` | 6 cameras over time | 3D boxes with track ids | PyTorch |
| `sparsedrive` (2024) | `surround_sparse.yaml` | 6 cameras over time | boxes, road lines, predicted motion, planned path | PyTorch |
| `diffusiondrive` (2025) | `surround_sparse.yaml` | 6 cameras over time | the same, planned by a diffusion model | PyTorch, diffusers |
| `flashocc` (2023) | `surround_nuscenes.yaml` | 6 cameras over time | semantic occupancy grid | DeepDataMiningLearning |
| `swint`, `resnet50`, `resnet50int8` | `surround_cuda.yaml` | LiDAR + 6 cameras | 3D boxes | NVIDIA's CUDA-BEVFusion, TensorRT |

The original code of the first four needs MMCV 1.x or compiled extensions that do not build for
current GPUs. `ad_stack/nn/mmcv1.py` and `sparse_ops.py` replace those parts by plain PyTorch, so the
unchanged repositories also run on an RTX 50 or a Jetson.

Full nuScenes validation split (6019 frames):

| Model | NDS | mAP | Published NDS / mAP |
|---|---|---|---|
| `fshnet` | **0.718** | 0.686 | 0.718 / 0.686 |
| `sparse4dv3` | 0.559 | 0.459 | 0.564 / 0.465 |
| `sparsedrive` | 0.518 | 0.409 | 0.526 / 0.415 |
| `diffusiondrive` | 0.518 | 0.405 | - |

| Model | Planning error, mean of 1, 2, 3 s | Collisions | Published |
|---|---|---|---|
| `sparsedrive` | 0.617 m | 0.107 % | 0.61 m, 0.097 % |
| `diffusiondrive` | 0.577 m | 0.124 % | 0.57 m, 0.08 % |

| Model | mIoU | Geometric IoU | Car | Pedestrian | Road | Published mIoU |
|---|---|---|---|---|---|---|
| `flashocc` | 0.381 | 0.706 | 0.510 | 0.236 | 0.813 | 0.378 |

`fshnet` with the LiDAR alone matches BEVFusion with LiDAR and cameras. The three sparse camera models
score 0.005 to 0.008 NDS below their authors' numbers. Half precision and the image scaling were
ruled out as the cause; it is still unknown.

On ten scenes (399 frames), to compare speed. These scores are not comparable with the full split:

| Model | NDS | mAP | RTX 5080 | Jetson Thor |
|---|---|---|---|---|
| `bevfusion_lidar` | 0.613 | 0.488 | 22 ms | 121 ms |
| `bevfusion_fusion` | 0.623 | 0.517 | 55 to 83 ms | 408 ms |
| CUDA `resnet50int8` | 0.629 | 0.523 | - | **35 ms** |
| CUDA `resnet50` | 0.631 | 0.524 | - | 42 ms |
| CUDA `swint` | 0.632 | 0.528 | - | 48 ms |
| `fshnet` | **0.640** | **0.548** | 87 ms | 388 ms |
| `sparse4dv3` | 0.502 | 0.355 | 26 ms | 101 ms |
| `sparsedrive` | 0.474 | 0.316 | 64 ms | 295 ms |
| `diffusiondrive` | 0.474 | 0.312 | 70 ms | 347 ms |
| `streampetr` | 0.521 | 0.345 | 50 ms | 160 ms |
| `petr` | 0.368 | 0.294 | 50 ms | 204 ms |

Times of the sparse models are without decoding JPEG files. The Thor ran in its 120 W mode without
`jetson_clocks`. BEVFusion, `fshnet`, `diffusiondrive`, `streampetr` and `petr` were scored on both machines
and agree within 0.002. On the Thor, NVIDIA's `swint` version of BEVFusion is six to eight times as fast
as the PyTorch one.

**Mind the frame rate of models with memory.** Sparse4D and its relatives were trained on frames
0.5 s apart. Feeding every frame of a 10 Hz sensor into the memory ruins them. With
`memory_interval: 0.5` (the default), each frame continues from the memory of half a second
earlier, and the scores return. Two scenes, 78 key frames:

| `sparsedrive` | mAP | Velocity error | Planning error (mean of 1, 2, 3 s) |
|---|---|---|---|
| 2 Hz, as trained | 0.345 | 0.36 m/s | 0.54 m |
| 10 Hz, `memory_interval: 0` | 0.135 | 4.92 m/s | 5.44 m |
| 10 Hz, `memory_interval: 0.5` | 0.342 | 0.36 m/s | 0.54 m |

The planning metric follows SparseDrive. It is *open loop*: the recorded drive goes on whatever the
model plans, and the command (left, right, straight) is read from the real path. A low error does
not show that a model can drive.

`streampetr` has the same weakness: on the same scenes its NDS is 0.456 at 2 Hz, 0.257 when every frame
of a 10 Hz stream enters the memory, and 0.457 with `memory_interval: 0.5`.

### Lane lines and road maps

Two ways to find the lines on the road:

- `lane_detector`: lines in the image of **one forward camera**. Small and fast.
- `maptrv2`, a `surround_model`: dividers, crossings and road edges **around the car**, from six
  cameras, directly in metres. SparseDrive and DiffusionDrive draw such maps too.

| `lane_detector` | Method |
|---|---|
| `classical` | bright stripes, Hough transform, curve fit; no training |
| `yolopv2` | one network marks lane pixels, drivable area and vehicles; pixels are joined to lines |
| `ultrafast` | UFLDv2: picks the position of each lane in a few image rows and columns |
| `clrnet` | CLRNet and CLRerNet: corrects 192 candidate lines three times |

The networks are written in plain PyTorch in `nn/lane_nets.py` and `nn/maptr.py` and load the authors'
checkpoints; no MMCV and no compiled operators. Download the weights into one folder:

| File | From |
|---|---|
| `yolopv2.pt` | [CAIC-AD/YOLOPv2](https://github.com/CAIC-AD/YOLOPv2), releases |
| `clrnet_culane_r18.pth`, `clrnet_culane_dla34.pth` | [Turoad/CLRNet](https://github.com/Turoad/CLRNet), releases; unzip and rename |
| `clrernet_culane_dla34_ema.pth` | [hirotomusiker/CLRerNet](https://github.com/hirotomusiker/CLRerNet), release v0.1.0 |
| `ufld2_culane_r18.pth`, `ufld2_culane_r34.pth` | [cfzd/Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2), README; rename |
| `maptrv2_nusc_r50_24ep.pth` | [hustvl/MapTR](https://github.com/hustvl/MapTR), README |

```bash
export MODEL_ROOT=~/lane_weights AD_LANE_WEIGHTS=~/lane_weights AD_TORCH_PYTHON=/python/with/torch
ros2 launch ad_stack lanes.launch.py nuscenes:=0 detector:=clrernet             # replay
ros2 launch ad_stack lanes.launch.py image:=/camera/image camera_info:=/camera/camera_info
ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=maptrv2              # /scene_markers

CULANE_ROOT=~/CULane $AD_TORCH_PYTHON -m ad_stack.evaluate_lanes config/lanes_culane.yaml --frames 2000
$AD_TORCH_PYTHON -m ad_stack.evaluate_surround config/surround_roads.yaml --scenes 10
```

`lane_node` publishes `/lanes_markers` (lines on the road), `/lanes_image`, and `/lane_path`, the middle of
the lane for a path-following controller. It needs the transform from the camera to `base_link`
and takes the road to be flat. Set `horizon` in `config/lanes_live.yaml` for your camera.

CULane test set, all 34 680 images, official F1 score:

| Detector | F1 | Published | Normal | Crowded | Night | No line | Curve | False lines at crossroads |
|---|---|---|---|---|---|---|---|---|
| `clrernet_dla34` | **81.1** | 81.6 | 94.1 | 80.1 | 76.3 | 56.5 | 79.0 | 1334 |
| `clrnet_dla34` | 80.1 | 80.5 | 93.5 | 79.2 | 74.8 | 54.2 | 73.7 | 1124 |
| `clrnet_r18` | 79.4 | 79.6 | 93.1 | 78.3 | 74.6 | 51.9 | 69.9 | 1106 |
| `ultrafast_r34_average` | 76.1 | 76.0 | 92.6 | 74.9 | 71.0 | 49.1 | 70.5 | 1845 |
| `ultrafast_r18_average` | 75.0 | 75.0 | 91.9 | 74.1 | 69.8 | 48.2 | 68.4 | 1960 |
| `ultrafast_r18` | 74.9 | - | 92.0 | 73.8 | 69.6 | 47.9 | 68.5 | 1975 |
| `classical` | 24.5 | - | 39.2 | 21.7 | 18.1 | 11.7 | 25.7 | 5322 |
| `yolopv2` | 22 | - | 33 | 12 | 21 | 15 | 30 | 7700 |

`yolopv2` marks only paint it can see, and all of it, while CULane wants up to four lines, also where
cars hide them. So this score says little about it; it does better on nuScenes below.

nuScenes validation, all 6019 frames, average precision of the road lines (mean line distance below 0.5, 1.0
and 1.5 m):

| Model | mAP | Crossing | Divider | Boundary | Published mAP |
|---|---|---|---|---|---|
| `maptrv2` | 0.614 | 0.602 | 0.613 | 0.626 | 0.614 |

The same frames, only the road 6 to 30 m ahead: which share of the points on the lines is within 0.5 m of a
line in the map, and the other way round? This compares both kinds of models:

| Model | F1 | Precision | Recall | RTX 5080 | Jetson Thor |
|---|---|---|---|---|---|
| `maptrv2` | **0.756** | 0.796 | 0.721 | 25 ms | 83 ms |
| `yolopv2` | 0.495 | 0.524 | 0.469 | 8 ms | 26 ms |
| `clrernet_dla34` | 0.466 | 0.608 | 0.378 | 6 ms | 18 ms |
| `ultrafast_r34` | 0.428 | 0.549 | 0.351 | 12 ms | 30 ms |
| `classical` | 0.356 | 0.464 | 0.288 | 4 ms (CPU) | 14 ms (CPU) |

The front-camera detectors were trained on Chinese roads (CULane) or American ones (`yolopv2`, BDD100K), and
the flat-road assumption costs precision, so they are at a disadvantage here. Their recall is also
limited by design: `ultrafast` and `clrnet` report at most four lines, and the map also contains
lines without paint. MapTRv2 was trained on nuScenes.

The times above are from runs that alternate between all five models. Alone, on a Jetson Thor: `clrnet_r18` 8 ms,
`clrnet_dla34` 10 ms, `clrernet_dla34` 11 ms, `classical` 11 ms, `yolopv2` 21 ms, `ultrafast_r18`
33 ms and `ultrafast_r34` 34 ms.

| Live, one or six cameras at 12 Hz | Output rate | Delay |
|---|---|---|
| RTX 5080, `lane_node`, any detector | 12 Hz | 35 to 45 ms |
| Jetson Thor, `lane_node`, any detector | 12 Hz | 23 to 50 ms |
| RTX 5080, `maptrv2` | 20 Hz | 38 ms |
| Jetson Thor, `maptrv2` | 10 Hz | 141 ms |

Exercises:

1. Drive with `/lane_path`: connect it to a lateral controller. On ten nuScenes scenes the path exists in only
   half of the images (`clrernet`). What should the car do in the other half?
2. Change `horizon` by 0.05. How does the F1 of `ultrafast` on nuScenes react? Why does `yolopv2`
   not need this setting?
3. A hill breaks the flat-road assumption. Compare the lines of `lane_node` and `maptrv2` there.

### NVIDIA CUDA-BEVFusion on a Jetson Thor

[Lidar_AI_Solution](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution) replaces PyTorch by CUDA
kernels and TensorRT. Inside the container of `docker/Dockerfile.thor`:

```bash
bash scripts/setup_cuda_bevfusion.sh ~/lidar_ai resnet50int8       # about 10 minutes
export AD_CUDA_BEVFUSION=~/lidar_ai/CUDA-BEVFusion
python3 -m ad_stack.evaluate_surround config/surround_cuda.yaml --only resnet50int8
ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=cuda_bevfusion compressed:=false
```

### StreamPETR and CLRerNet with TensorRT

`streampetr_engine` and a `clrnet` detector with an `.engine` file run without PyTorch and MMDetection3D. Export
once on a computer with the original environment, then build the engines on the machine that will use them:

```bash
# export (pip install onnx)
python3 -m ad_stack.nn.export clrnet clrernet_culane_dla34_ema.pth clrernet.onnx
$AD_MMDET3D_PYTHON -m ad_stack.nn.export streampetr stream_petr_vov_flash_800_bs2_seq_24e.pth streampetr
# build, about 10 minutes on a Thor
python3 -m ad_stack.nn.trt clrernet.onnx $MODEL_ROOT/clrernet.engine
python3 -m ad_stack.nn.trt streampetr/images.onnx streampetr/images.engine
python3 -m ad_stack.nn.trt streampetr/head.onnx streampetr/head.engine --typed
# run
export AD_STREAMPETR_ENGINE=$PWD/streampetr
ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=streampetr_engine
ros2 launch ad_stack lanes.launch.py nuscenes:=0 detector:=clrernet_engine
```

| Jetson Thor | PyTorch | TensorRT |
|---|---|---|
| StreamPETR, NDS / mAP on ten scenes | 0.521 / 0.345 | 0.520 / 0.344 |
| StreamPETR, time per frame (network for the images / head) | 125 ms (53 / 49) | **27 ms** (17 / 5) |
| StreamPETR, live with a 20 Hz LiDAR | 7 Hz, 163 ms delay | **16 Hz, 97 ms** |
| CLRerNet, F1 on 2000 CULane images | 0.818 | 0.816 |
| CLRerNet, time per image | 10 ms | **5 ms** |

`--typed` matters: letting TensorRT use 16 bit everywhere makes the head of StreamPETR return NaN, because the
3D positions overflow. The export keeps them in 32 bit and uses 16 bit only inside the
transformer. All in 32 bit is also correct, but the head then takes 31 ms instead of 5.

### Jetson Orin Nano

Tested on the 8 GB developer kit (Super mode, JetPack 6.2.1), without Docker or root. ROS 2 comes from
conda and the networks run in the Python of JetPack, in a child process:

```bash
bash scripts/setup_ros2_conda.sh ~/ros2_jazzy          # needs conda, for example Miniforge
bash scripts/setup_orin.sh ~/ad_env
source ~/ros2_jazzy/activate.sh && source ~/ad_env/activate.sh      # in every terminal

# TensorRT engines: export on any computer with PyTorch and onnx, build on the Orin (3 minutes each)
python3 -m ad_stack.nn.pointpillars centerpoint_kitti_beams.pth centerpoint_beams.onnx
$AD_TORCH_PYTHON -m ad_stack.nn.trt centerpoint_beams.onnx $MODEL_ROOT/centerpoint_beams.engine --dynamic 100 8000 20000
ros2 launch ad_stack detection.launch.py config:=detection_orin.yaml kitti:=2011_09_26_drive_0009 reliable:=true

# BEVFusion with LiDAR and six cameras (see the header of the script for protobuf without root)
PYTHON=$AD_TORCH_PYTHON bash scripts/setup_cuda_bevfusion.sh ~/lidar_ai resnet50int8
```

500 KITTI frames, 3D AP (car / pedestrian / cyclist). Network time is the median for points inside the image:

| Detector | PyTorch | TensorRT, 16 bit |
|---|---|---|
| `pointpillars` | 76.3 / 46.6 / 55.5, 60 ms | 76.2 / 46.6 / 55.4, **14 ms** |
| `centerpoint` trained with `--beams` | 70.2 / 35.3 / 35.3, 66 ms | 70.2 / 34.9 / 35.4, **16 ms** |
| the same + camera (`rfdetr` nano, `score`) | - | 70.4 / 39.7 / 45.7 |

| Live on the Orin Nano | Output rate | Delay, median / 95 % |
|---|---|---|
| `centerpoint`, full scans at 10 Hz | 9.6 Hz | 141 / 193 ms |
| the same + camera (`rfdetr` nano in PyTorch) | 5 Hz | 236 / 307 ms |
| `cuda_bevfusion`, `resnet50int8` | 4 Hz | 309 / 335 ms |

`resnet50int8` reaches 0.630 NDS and 0.525 mAP on the ten scenes above, the same as on the Thor, in
134 ms per frame. At least 3 GB of the 8 GB stayed free.

Worth knowing:

- Once the network takes 16 ms, the CPU is the bottleneck. Comparing boxes in small groups
  (`rotated.nms`) and sorting the points once instead of twice took these steps from 85 to 9 ms
  (400 crowded boxes) and from 33 to 20 ms (full scan), with the same boxes.
- The GPU saves power: it ran at only 400 to 500 of its 1020 MHz while `centerpoint` was the only
  load, and one frame took 50 ms, or 63 ms at a steady 10 Hz. With a second program keeping the clock
  at 918 MHz it took 34 ms. `sudo jetson_clocks` should fix the clock at its maximum; not tested.
- `NvMapMemAllocInternalTagged ... error 12` while loading a model or building an engine: the GPU got no
  memory because the file cache fills it, for example after copying a dataset. Free the cache with
  `sudo sysctl vm.drop_caches=3` and try again. Build engines again too: TensorRT skips faster
  variants that it has no memory for.
- Isaac ROS was not tried here. Its releases for JetPack 6 use ROS 2 Humble.

### BEVFusion on an RTX 5080 or a Jetson Thor

```bash
bash scripts/setup_mmdet3d.sh ~/bevfusion     # no root needed; compiles for the GPU of this machine
```

The script needs a CUDA toolkit with the same version as PyTorch (13.0 by default) and prints the
two variables to set. It covers the BEVFusion models that are published with MMDetection3D.

On a Jetson Thor with JetPack 7.1 it runs unchanged on the host and takes 13 minutes. To use it from the
`myros2:thor` container, mount the folder at the same path: `-v ~/bevfusion:$HOME/bevfusion`. The
torchvision package for ARM has no GPU decoder for JPEG, so the images are decoded on the CPU there.

Time per frame on an RTX 5080, from raw images and points to boxes (median of 40 frames):

| Model | Original steps | `fast: true` (default) | `fast` and `half: true` | The same in a child process |
|---|---|---|---|---|
| `bevfusion_lidar` | 86 ms | 22 ms | - | 36 ms |
| `bevfusion_fusion` | 182 ms | 83 ms | 74 ms | 84 ms |

`fast` replaces three steps that were slower than the networks, without changing the result:
voxelization (64 to 0.6 ms), image scaling (52 to 24 ms) and the pooling of image features into the
bird's-eye view (part of the view transform, 20 to 15 ms). `half` runs the image backbone in
16-bit floating point. On ten scenes (399 frames), all variants and the H100 agree to three
decimals: 0.623 / 0.517 (NDS / mAP) for `bevfusion_fusion`, 0.613 / 0.488 for `bevfusion_lidar`.
Peak GPU memory is about 2 GB. These times leave out reading files, decoding JPEG images and
collecting the ten earlier sweeps; the live node below includes the last two.

### Live node

`surround_node` runs these detectors on live LiDAR, six cameras and odometry:

```bash
# ROS 2 without root or Docker, also on Ubuntu 22.04 (skip this if ROS 2 is installed)
bash scripts/setup_ros2_conda.sh ~/ros2_jazzy && source ~/ros2_jazzy/activate.sh

export NUSCENES_ROOT=... AD_MMDET3D_PYTHON=... AD_MMDET3D_ROOT=...
ros2 launch ad_stack surround.launch.py nuscenes:=0                          # replay scene 0
ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=bevfusion_lidar
ros2 launch ad_stack surround.launch.py points:=/lidar_points compressed:=false   # own sensors
```

| Topic | Type |
|---|---|
| `/points` | PointCloud2 with x, y, z and intensity 0..255 (else set `intensity_scale`) |
| `/odom` | Odometry of `base_link`, at 20 Hz or more |
| `/cam_front/compressed`, `/cam_front/camera_info`, and five more | JPEG CompressedImage, CameraInfo |
| `/tf_static` | mounting poses of the LiDAR and cameras on `base_link` |

Replay of a nuScenes scene with a 20 Hz LiDAR:

| GPU | Model | Output rate | Delay after the cloud, median / 95 % |
|---|---|---|---|
| RTX 5080 | `bevfusion_fusion` | 13 to 15 Hz | 105 / 131 ms |
| TITAN V | `bevfusion_fusion` | 7 Hz | 183 / 202 ms |
| TITAN V | `bevfusion_lidar` | 14 to 15 Hz | 99 / 120 ms |
| RTX 5080 | `sparse4dv3` | 20 Hz | 43 / 45 ms |
| RTX 5080 | `sparsedrive` | 13 Hz | 114 / 136 ms |
| RTX 5080 | `fshnet` | 8 Hz | 170 / 192 ms |
| RTX 5080 | `petr` | 14 Hz | 105 / 129 ms |
| RTX 5080 | `streampetr` | 14 Hz | 97 / 127 ms |
| RTX 5080 | `maptrv2` | 20 Hz | 38 / 39 ms |
| Jetson Thor | `maptrv2` | 10 Hz | 141 / 158 ms |
| Jetson Thor | `cuda_bevfusion` | 12 Hz | 146 / 175 ms |
| Jetson Thor | `streampetr_engine` (TensorRT) | 16 Hz | 97 / 119 ms |
| Jetson Thor | `streampetr` | 7 Hz | 163 / 193 ms |
| Jetson Thor | `bevfusion_lidar` | 7 Hz | 160 / 185 ms |
| Jetson Thor | `petr` | 6 Hz | 213 / 245 ms |
| Jetson Thor | `bevfusion_fusion` | 3 Hz | 382 / 424 ms |
| Jetson Thor | `diffusiondrive` | 3 Hz | 423 / 483 ms |
| Jetson Thor | `fshnet` | 3 Hz | 461 / 490 ms |
| Jetson Thor | `sparse4dv3`, `image_backend:=isaac` | 7 Hz | 184 / 206 ms |
| Jetson Thor | `sparsedrive`, `image_backend:=isaac` | 3 Hz | 411 / 465 ms |
| Jetson Orin Nano | `cuda_bevfusion` | 4 Hz | 309 / 335 ms |

The end-to-end models also publish `/plan` (nav_msgs/Path in `base_link`) and `/scene_markers` (road
lines and predicted motion). Choose the command with `command:=left`, `right` or `straight`. The
plan is only published; nothing here controls a vehicle.

The boxes that `bevfusion_fusion` publishes score the same as the offline evaluation: mAP 0.644 for both, on 35 key frames.

#### Image backends: standard ROS 2 or Isaac ROS

`image_backend:=ros` (default) uses ordinary messages. `image_backend:=isaac` scales raw images on
the GPU with NVIDIA Isaac ROS and hands them to the model without a copy through main memory. The
model must run inside the node for that, so its config must not have a `python` entry.

```bash
docker build -t myros2:thor -f docker/Dockerfile.thor docker       # Jetson Thor, JetPack 7.1
docker run --rm -it --network host --ipc host --cap-add SYS_PTRACE -v $PWD:/ws myros2:thor
# in the container: colcon build and source install/setup.bash as above, then
ros2 launch ad_stack surround.launch.py nuscenes:=0 model:=sparse4dv3 compressed:=false image_backend:=isaac
```

Only the image path, without a network: six cameras with 1600 x 900 pixels at 12 Hz on a Thor.

| Images | CPU of the node and the Isaac nodes | Until the images are ready, after the cloud |
|---|---|---|
| JPEG, `ros` | **38 %** of a core | 31 ms |
| raw, `ros` | 58 % | 31 ms |
| raw, `isaac` | 69 % | **19 ms** |

Isaac ROS saves about 12 ms per frame here, but no CPU time. It has no JPEG decoder, so it needs raw
images. Use it for low delay with cameras that deliver raw images, and JPEG to save bandwidth.

What made it fast and steady, worth discussing in class:

- **Leave images compressed until they reach the GPU.** With `gpu_images: true` the model process
  decodes and scales the JPEG files on the GPU. Per frame, CPU time fell from 368 ms (original
  steps) to about 145 ms, without a change in NDS on ten scenes (0.623).
- **Skip, do not queue.** The node always takes the newest cloud that has its pose and images. A slow
  model lowers the rate, but the delay stays bounded.
- **Poses are best effort, clouds are reliable.** With reliable poses, one lost message held back all
  later ones for up to 1.1 s. With best-effort clouds, only 1 to 3 of 20 clouds per second arrived.
- **Separate the Python environments.** ROS puts its libraries on `PYTHONPATH`; the model process
  must not see them (`external.py`).

To add a model, register a class with `run(frame) -> dict` under `surround_model`; the fields are
described in `ad_stack/modules/surround.py`. Any other MMDetection3D 1.x LiDAR or LiDAR-camera
detector trained on nuScenes only needs a new entry with `name: mmdet3d`.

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

## Tests and continuous integration

After `colcon build` and `source install/setup.bash`, in `src/ad_stack`:

```bash
python3 -m pytest test                           # everything; what needs PyTorch is skipped without it
python3 -m pytest test/test_town.py              # one topic
python3 -m pytest test/test_launch.py            # the launch files, with a real process per node
```

`test_launch.py` drives three scenarios to the goal without a broken rule, kills the perception during a drive to see
that the car stops, and starts every launch file without input to see that all its nodes report. A new launch file needs an entry there.

GitHub runs [ci.yaml](../../.github/workflows/ci.yaml) for pull requests and for pushes to `main` and
`jazzy-upgrade`. The work is done by [ci.sh](../../scripts/ci.sh), so you can run the same before you push, from the
root of the repository:

```bash
docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh lint
docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh ros
docker run --rm -v $PWD:/repo:ro ros:lyrical bash /repo/scripts/ci.sh ros
docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh networks
```

| Task | What it checks |
|---|---|
| `lint` | style of `ad_stack`; that the older Python packages can run at all |
| `ros` | builds the packages without special hardware, runs the examples, all tests and the launch files |
| `networks` | the tests that need PyTorch, on the CPU |

Not covered: real sensors, GPUs, TensorRT, the accuracy of the networks (weights and datasets are too large or may not
be passed on), RViz, and the packages for Basler cameras, Velodyne and Isaac ROS.

Exercise: break something on purpose, such as the sign of the steering in a controller, and see which tests notice. Then find a
mistake that none of them notices, and write the test.

## Limits of the simulator

Kinematic vehicle, box-shaped objects, scripted agents that do not react, and no occlusion-aware
planning. Good results here do not show that a combination is safe on a real car.
