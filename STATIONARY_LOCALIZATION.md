# Stationary global localization + real-size hand-drawn maps

The robot finds where it is on the hand-drawn map **without moving and without a typed start pose**:
it stands still, looks around once (360° LiDAR, optional compass), matches that view against the whole
sketch, and only then may it plan and drive to a goal.

## 1. Give every sketch its real size

Map size used to come from the phone photo (every sketch became 15.36 × 20.48 m, whatever room it showed).
Now each sketch has a YAML file in `src/robo_project/config/sketches/` (start from `TEMPLATE.yaml`):

```yaml
image: my_room.jpg          # in src/resources/
room_width_m: 10.0          # inner width of the drawn room, measured with a tape (one measurement is enough)
paper_corners: auto         # removes the perspective if the photo was taken at an angle
threshold: auto
```

Check it before use (prints the size in metres, writes a picture with a 1 m / 10 m grid):

```bash
cd ~/robo_project_ws_merged/src
python3 -m robo_project.common.sketch_map robo_project/config/sketches/my_room.yaml --preview /tmp/my_room.png
```

Sketches for IMR lab 8:
| file | what |
|---|---|
| `imr_lab8.yaml` | the old map, pixel-identical (0.02 m per photo pixel) |
| `imr_lab8_calibrated.yaml` | **real size**, measured against the Habitat scene: the old map is 26.6 % too small in x and 18.2 % in y. Use this one. |

Drawing rules: closed outer walls, open doorways, draw walls / pillars / big cabinets (not chairs),
and draw something that breaks the symmetry (doors, pillars) — see section 4.

## 2. Simulation (separate terminals)

Each terminal first:
```bash
conda activate habitat
cd ~/robo_project_ws_merged && source /opt/ros/humble/setup.bash && source install/setup.bash
```

| # | command |
|---|---|
| 1 | `python -m robo_project.sim.habitat_bridge --ros-args -p show_window:=false` |
| 2 | `python src/robo_project/sim/tools/wheel_odom_sim.py` |
| 3 | `python src/robo_project/sim/tools/compass_sim.py` *(optional: BNO055-like compass, 20° bias)* |
| 4 | `ros2 run robo_project runner_node --ros-args -p sketch_map:=imr_lab8_calibrated -r /odom:=/localization/odom` |
| 5 | `ros2 run robo_project fusion_obstacle_node --ros-args -r /odom:=/localization/odom` |
| 6 | `ros2 run robo_project sketch_pf_node --ros-args -p odom_topic:=/wheel_odom -p global_init:=true` |
| 7 | `ros2 run robo_project stationary_localizer --ros-args -p odom_topic:=/wheel_odom -p compass_topic:=/compass` *(drop the compass parameter to test without)* |
| 8 | `python -m robo_project.planning.motion_planner --ros-args -r /odom:=/localization/odom` |
| 9 | `ros2 run vinebot_bringup motion_confirm --ros-args -p pose_topic:=/localization/odom` and run the bridge with `-r /cmd_vel:=/cmd_vel_confirmed` |
| 10 | `rviz2` — add Map `/map`, MarkerArray `/localization/global_candidates`, PoseArray `/localization/particles` |

Terminal 7 prints `LOCALIZED at (x, y, yaw)` after ~3 s. Until then **no pose is published**, so the
planner and path follower cannot move the robot.

## 3. Real robot

```bash
ros2 launch vinebot_bringup real_robot.launch.py odom_topic:=/wheel_odom      # motors, joystick (unchanged)
ros2 run vinebot_bringup motion_confirm
ros2 launch vinebot_bringup autonomy.launch.py sketch_map:=<name> \
    compass_topic:=/bno055/imu compass_offset_deg:=<value>
```
`compass_offset_deg`: unknown at first — run once without the compass where the result is LOCALIZED;
the localizer prints `compass calibration: compass_offset_deg := ...`. Motor speeds are not touched.

## 4. When the robot cannot decide (AMBIGUOUS)

A room that looks the same turned 180° cannot be told apart by shape alone from one spot. The localizer then
says `AMBIGUOUS`, shows numbered candidates in RViz, **publishes nothing and the robot stays still**. Fix it by:
- the compass (resolves the 180° twins automatically), or
- picking a candidate: `ros2 topic pub --once /localization/select_candidate std_msgs/msg/Int32 "{data: 1}"`, or
- adding asymmetric features to the sketch.

Re-run while standing still: `ros2 topic pub --once /localization/relocalize std_msgs/msg/Empty "{}"`

## 5. Test results (Habitat IMR lab 8, realistic Mid-360 model, `imr_lab8_calibrated`)

Re-run with `python -m robo_project.localization.tools.eval_global_localization --sketch imr_lab8_calibrated --n 60 --seed 33 [--compass_noise_deg 25]`.

Validation on 240 random poses **not used for tuning** (seeds 33 and 45):

| | localized correctly | waits (ambiguous) | localized WRONG |
|---|---|---|---|
| LiDAR + compass (25° noise) | 71 % (85 of 120) | 29 % | **0** |
| LiDAR only | 25 % (30 of 120) | 75 % | **0** |

Error when localized: ~0.25 m, ~1°. ~1–4 s per look. LiDAR only waits often because IMR lab 8 is nearly
point-symmetric (most rivals are the same view turned 180°).

Measure a sketch's size against a Habitat scene: `python -m robo_project.localization.tools.calibrate_sketch_to_sim --sketch <name>`.

## Not done yet
- The ML local grid (cameras) as an extra input is wired in (`-p use_ml_grid:=true`) but **not validated** — next step with the ML work.
- No real-robot test yet; a real-world sketch must be checked once with a tape measure.
- `cmn/` + `live_global_pose_node` + `localization_navigation_bridge` (old CMN pipeline) still assume the
  old 768 × 1024 map; `ros/runner_node1/2/3.py` and `planning/runner_node.py` (experiments) still assume 0.02 m.
