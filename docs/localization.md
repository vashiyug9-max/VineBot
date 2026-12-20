# Localization on the sketch

The robot starts without knowing its position. The stationary localizer finds it, and the particle filter then
follows the robot while it drives. No pose is published before the start position is clear, so the robot
cannot drive to a goal yet.

## Maps

Each sketch has a settings file in `src/robo_project/config/sketches/`.

| File | Use |
|---|---|
| `imr_lab8_paper_old.yaml` | **Simulation.** Size and position measured against the Habitat scene |
| `imr_lab8_calibrated.yaml` | **Real robot.** Newer drawing of the real room (8 December 2026) |
| `imr_lab8.yaml` | First version, 0.02 m per photo pixel. Too small by 27 % in x and 18 % in y |
| `TEMPLATE.yaml` | Start here for a new room |

Using the real-room map in the simulation puts the robot in the wrong place.

For a new room, copy the template, set the image and one measured length, then check the result:

```bash
cd ~/robo_project_ws_merged/src
python3 -m robo_project.common.sketch_map robo_project/config/sketches/my_room.yaml --preview /tmp/my_room.png
```

Draw closed outer walls, open doorways, walls, pillars and large cabinets. Something asymmetric helps a lot.

## Start position

1. Collect about 2 s of LiDAR scans while standing still.
2. Keep points between 1.2 and 2.4 m height: walls and tall cabinets, not desks and chairs.
3. Score every position and heading on the sketch, then refine the best ones.
4. Accept a place only if it fits well and clearly better than any other place.

If the result is unclear, the robot drives 0.15 m, turns 30° and looks again, up to three rounds. After that it turns
90° to see another side of the room. Places that still tie are compared using the desks in the sketch. Every move needs
a `y` in the `motion_confirm` terminal and is checked against the LiDAR.

| Message | Meaning |
|---|---|
| `LOCALIZED` | Position found, the particle filter starts |
| `AMBIGUOUS` | Two places fit equally well; numbered candidates appear in RViz |
| `NO_MATCH` | The view does not fit the sketch; check the map and its size |

Choose a candidate, or ask for a new look:

```bash
ros2 topic pub --once /localization/select_candidate std_msgs/msg/Int32 "{data: 1}"
ros2 topic pub --once /localization/relocalize std_msgs/msg/Empty "{}"
```

## Compass on the real robot

The lab looks almost the same when turned by 180°, so use the compass:

```bash
ros2 launch vinebot_bringup autonomy.launch.py sketch_map:=imr_lab8_calibrated \
    imu_topic:=/bno055/imu compass_topic:=/bno055/imu compass_offset_deg:=<offset> python:=$(which python3)
```

To measure the offset, run once without `compass_topic` and wait until the pose in RViz is right. Keep the robot still
and run:

```bash
python3 src/robo_project/localization/tools/compass_offset.py
```

## Tests

60 random poses in the simulated lab, one look per pose, simulated compass with 5° noise:

| Height used | Compass | Correct | Waits | Wrong |
|---|---|---|---|---|
| 0.3 to 2.0 m | yes | 70 % | 30 % | 0 |
| **1.2 to 2.4 m** | **yes** | **95 %** | 5 % | 0 |
| 0.3 to 2.0 m | no | 23 % | 77 % | 0 |
| 1.2 to 2.4 m | no | 2 % | 97 % | 1 pose |

These numbers are for single looks. The extra moves and the desk comparison are not included.

```bash
cd ~/robo_project_ws_merged/src
python3 -m robo_project.localization.tools.eval_global_localization \
    --sketch imr_lab8_paper_old --n 60 --compass_noise_deg 5
```
