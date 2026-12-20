# VineBot: navigation on a hand-drawn map

[Kurzfassung auf Deutsch](docs/README.de.md)

VineBot is a tracked robot that finds its way around a room using only a **photo of a hand-drawn floor sketch**.
No accurate map has to be recorded first.

**In short**

- **Goal:** put the robot anywhere in the room, choose a destination, and let it drive there safely.
- **Localization:** it compares what its LiDAR sees with the sketch to find out where it is.
- **Obstacles:** a neural network combines four cameras, LiDAR and depth to predict free and blocked space around it.
- **Driving:** it plans a path around obstacles and asks for confirmation before it moves.
- **Result:** 6 of 6 goals reached without a collision in simulation. It has also driven to goals on the real robot.

**Built with:** ROS 2 Humble, Python, PyTorch, OpenCV, Habitat simulator, Livox Mid-360 LiDAR, RealSense D455

[![Simulation run: the robot localizes itself on the sketch and drives to the goal](docs/images/demo.gif)](docs/images/demo.mp4)

*Simulation run at 5x speed ([full HD video](docs/images/demo.mp4)). Green is the true pose, red is where the robot
thinks it is. The robot is never given its start position. In this run the start was found with 0.20 m error. The camera
views were rendered again in higher resolution from the recorded positions.*

## The problem

A sketch is quick to make, but it is not a real map: walls are up to about 1 m off, the scale is unknown and loose
furniture is missing. So the robot uses the sketch only as a rough guide and trusts its own sensors for anything
close by.

![From the photo of the sketch to the driven path](docs/images/sketch_to_path.png)

## How it works

```mermaid
flowchart LR
    S[Sketch photo] --> M[Map in metres]
    L[LiDAR + compass] --> G[Stationary localizer<br/>where am I?]
    M --> G
    G -->|start pose| P[Particle filter<br/>tracks the pose]
    O[Wheel odometry] --> P
    C[4 cameras + LiDAR + depth] --> N[Occupancy network<br/>3 x 3 m around the robot]
    N --> P
    N --> A[A* planner]
    M --> A
    P --> A
    A --> R[Path follower]
    R --> K[Move confirmation] --> T[Motors]
```

| Part | What it does | Code |
|---|---|---|
| Sketch to map | Turns the photo into a metric map, using one measured length | [`common/sketch_map.py`](src/robo_project/common/sketch_map.py) |
| Stationary localizer | Compares a 360° LiDAR view with every place and heading on the sketch. If two places fit equally well it makes small moves to look again, and otherwise waits instead of guessing | [`localization/stationary_localizer_node.py`](src/robo_project/localization/stationary_localizer_node.py) |
| Particle filter | Tracks the pose while driving, from odometry and the predicted occupancy | [`localization/sketch_pf_node.py`](src/robo_project/localization/sketch_pf_node.py) |
| Occupancy network | U-Net that predicts free and occupied space around the robot | [`ml/fusion/`](src/robo_project/ml/fusion), [`runs/vinebot_v3/`](runs/vinebot_v3) |
| Planner and path follower | A* with clearance for the 1.15 x 0.60 m body; checks the swept area before turning on the spot | [`planning/motion_planner.py`](src/robo_project/planning/motion_planner.py), [`ros/runner_node.py`](src/robo_project/ros/runner_node.py) |
| Simulation | Habitat scene of the lab with the robot's cameras and a LiDAR model built from a real Mid-360 recording | [`sim/`](src/robo_project/sim) |
| Real robot | Motor control, joystick, odometry, and a confirmation before the robot moves | [`src/vinebot_bringup`](src/vinebot_bringup) |

## Operator control and safety

The robot drives by itself, but a person stays in control:

- **Approval:** by default, the robot waits at every waypoint until the operator confirms the move. One answer can
  also approve all remaining waypoints of a goal ([`motion_confirm.py`](src/vinebot_bringup/vinebot_bringup/motion_confirm.py)).
- **Manual override:** when the joystick is connected, its commands have priority over autonomous driving. It only
  drives while a button is held ([`joy_gate.py`](src/vinebot_bringup/vinebot_bringup/joy_gate.py)).
- **Stop:** a joystick button blocks all drive commands. The motor controller also stops if no new command arrives
  within 0.25 s. The separate emergency stop remote remains the real emergency stop.
- **Unsure means wait:** if the start position is not clear, the robot asks instead of guessing.

## Results

**Navigation in simulation.** Six goals in one run of about 63 m, checked against the simulator's true pose:

| Run | Goals reached | Collisions | Mean position error |
|---|---|---|---|
| True pose given (reference) | 6 / 6 | 0 | - |
| Own localization, earlier fusion model | 6 / 6 | 0 | 0.67 m |
| Own localization, current model (V3) | 6 / 6 | 0 | 0.65 m |

Much of the position error comes from the sketch itself. Reports and plots: [`results/navigation`](results/navigation).

**Obstacle prediction with the current model (V3)**

| Test | Model | LiDAR only |
|---|---|---|
| Real recordings, area not used in training (mIoU, 4 training seeds) | **76.7 ± 0.8 %** | 71.2 % |
| Simulation run above (IoU) | **79.9 %** | 69.5 % |
| Simulation run above, missed obstacle cells | **16.3 %** | 26.0 % |

**Finding the start position.** 60 random poses in simulation, one look each, robot standing still:

| | Correct | Waits (unsure) | Wrong |
|---|---|---|---|
| With compass | **95 %** | 5 % | 0 |
| Without compass | 2 % | 97 % | 1 pose |

The room looks almost the same when turned by 180°, so the compass is needed to tell the two directions apart.

**Real robot.** In December 2026 the robot localized itself and drove to goals in the lab in several recorded runs.
There was no reference measurement, so there is no accuracy figure for these runs yet.

## Problems we ran into

- **The robot could not localize next to desks.** The LiDAR looks under the table tops, while the sketch shows desks
  as solid blocks. Matching now uses only points between 1.2 and 2.4 m height. Lower points are used only to decide
  between places that fit equally well.
- **It got stuck when it started facing a wall.** Every look showed the same flat wall. The robot now turns 90° to
  see another side of the room, and backs away first if there is no space to turn.
- **The robot model in RViz was in the wrong place.** The map to odometry transform was missing, although the
  localization itself was right.
- **It was hard to tell which part had failed.** [`loc_check.py`](src/robo_project/sim/tools/loc_check.py) starts from
  a known position and tests each stage, from the sensors to the planner, with a pass or fail and the error in metres.

## Run the simulation

You need Ubuntu 22.04, ROS 2 Humble, and a conda environment called `habitat` (Python 3.10) with habitat-sim,
PyTorch, OpenCV and numba. The command files expect the workspace in `~/robo_project_ws_merged`.

```bash
git clone https://github.com/vashiyug9-max/VineBot.git ~/robo_project_ws_merged
cd ~/robo_project_ws_merged
source /opt/ros/humble/setup.bash
colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
./run_sim_all.sh pick      # choose start and goal in RViz, then everything starts
./run_sim_all.sh stop
```

The network weights (81 MB) are not in git, see
[`runs/vinebot_v3/DOWNLOAD_MODEL.txt`](runs/vinebot_v3/DOWNLOAD_MODEL.txt).

| Guide | |
|---|---|
| [Simulation, step by step](docs/simulation_step_by_step.txt) | One terminal per node, with what to expect from each |
| [All commands](docs/commands.txt) | Simulation, real robot, new maps, tests, training |
| [Localization](docs/localization.md) | Maps, compass, what to do when the robot is unsure |

There are two maps of the lab: `imr_lab8_paper_old` matches the simulated room, `imr_lab8_calibrated` is the newer
drawing for the real robot.

## Hardware

Tracked base with a Roboteq motor controller, Livox Mid-360 LiDAR, RealSense D455 in front, three USB cameras
(left, right, back) and a BNO055 IMU. Sensor positions: [`vinebot_rig.yaml`](src/robo_project/config/vinebot_rig.yaml).

## Limits and next steps

- The localization error is around 0.6 m while driving, mostly because the sketch is inaccurate.
- The robot needs a compass, or a person choosing between two candidates, in symmetric rooms.
- Next: measure accuracy on the real robot against a reference, and test in a second building.

## My contribution

I am Yug Vashi. This was a team project with five students, running since April 2026. I worked on simulation and path
planning from the start, and later also on localization, integration and testing. Work marked *(joint)* was done together with a teammate.

### What I built

**Simulation**
- Bridge between the Habitat simulator and ROS 2. It publishes live camera images and odometry, and moves the robot
  from ROS drive commands. The current version is [`habitat_bridge.py`](src/robo_project/sim/habitat_bridge.py).
- Extraction of top-down maps from 3D scenes, as a first source of maps for the planner.
- Script that generated 5,000 panoramic images with exact positions, used to train the team's early networks.
- The robot's measured sensor positions in the simulated lab, and a LiDAR model based on a real Mid-360 recording
  *(joint)*. The 3D model of the lab was made by a teammate.

**Path planning**
- First A* planner, tested on Gibson apartments, on curved maps and then on hand-drawn maps.
- Conversion of the planned path into drive commands, and goals set by clicking in RViz.
- Conversion of a photo of a sketch into a grid the planner can use.
- Faster A* with smoother paths, a safety distance to walls, and parking spots with room to turn *(joint)*.

**Localization**
- Start localization without a given position. In early December the robot found itself from 5 of 5 chosen start
  positions in simulation, with 0.09 to 0.28 m error.
- Tracking particle filter that uses odometry and the predicted obstacles *(joint)*.

**Integration and testing**
- First running version of the main ROS 2 node, `runner_node`. It connected the camera, LiDAR and odometry data to the
  CMN navigation code. Today [`runner_node.py`](src/robo_project/ros/runner_node.py) follows the planned path.
- One shared ROS 2 workspace for simulation, planning, localization and the network *(joint)*.
- [`loc_check.py`](src/robo_project/sim/tools/loc_check.py), which tests every stage from a known start position.
- Step-by-step guides for the simulation and the robot.

### What I debugged

| Problem | Cause and fix |
|---|---|
| Robot and map did not line up | Habitat and ROS use different axes. Aligned the map, odometry and robot frames *(joint)* |
| Robot could not move at all | It started inside a wall. Set a valid start, and moved blocked positions to the nearest free cell |
| RViz crashed on larger maps | The map size was fixed in the code. It is now read from the map |
| Robot froze near drawn walls | The sketch can be 1 m off. What the sensors see now overrides the drawing *(joint)* |
| Robot shown in the wrong place in RViz | The map to odometry transform was missing |
| Start position 10 m off in simulation | The sketch of the real room was used, which does not match the simulated room |

## Credits

My teammates developed the other parts, including the 3D lab model, the neural networks, earlier particle filter
versions, the robot hardware work and later improvements to the start localization. The approach is based on Coarse
Map Navigation (CMN).
`serial`, `ps4_ros2`, `roboteq_controller_ros2` and `vinebot_description` come from earlier VineBot work and other
authors; see each `package.xml`. The network was pre-trained on the M2DGR dataset (Yin et al., RA-L 2022).
