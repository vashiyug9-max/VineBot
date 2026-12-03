VineBot V3: local occupancy from 4 cameras + LiDAR + front depth (U-Net)
=======================================================================
Trained on the VineBot recordings lidar1 + lidar2 (2026-11-30), fine-tuned from a model trained on M2DGR
(Yin et al., RA-L 2022). This file is training seed 3, chosen by its validation score, not its test score.

SCORES (offline; labels were made automatically from LiDAR scans). Test area: the part of lidar.5 more than 5 m
from any place strongly matched to the training recordings. A new area, NOT a new building.
- 4 training seeds, 1,533 frames, 128 x 128 output: V3 76.7% +- 0.8 mIoU, V2 76.1% +- 0.8, LiDAR scan alone 71.2%.
- THIS FILE, 258 of those frames, the team's LiDAR processing and rig file, 64 x 64 output: 76.0% mIoU with the
  safety layer (91.0% of the labelled obstacle area found, 4.9% false alarms), 76.1% without it.
  LiDAR alone: 70.9%. Depth moved with the 0.551 s correction, using scan-matched motion, not real odometry.
- Depth shows NO clear gain: the same test with depth set to unknown gives 76.1% with the safety layer.
NOT tested in ROS or on the robot. The edited node's tick() was only run offline with ROS replaced by stubs.
Do not let the robot drive by it until all checks below are done.

FILES: vinebot_v3.pt (weights), vinebot_loader.py, unet_model.py, hidden_cells.npy, self_mask.npy
This loader also loads vinebot_v2.pt. Put ONLY vinebot_v3 on PYTHONPATH, not vinebot_v2 as well: both folders
contain a vinebot_loader.py, and the V2 one has no depth support.

INSTALL
1. unzip -o ~/vinebot_v3.zip -d ~/
2. In every terminal that starts the node, AFTER sourcing ROS and the workspace. If ~/.bashrc adds vinebot_v2
   to PYTHONPATH, remove that line and open a new terminal first:
       export PYTHONPATH=$HOME/vinebot_v3:$PYTHONPATH
3. Edits A and B are the same as for V2. If they are already there, do not add them again. If you used the
   older m2dgr_models.zip, remove its 3 lines from load_fusion_net first.

   A. robo_project/ml/fusion/fusion_model.py, inside load_fusion_net(path), right after the docstring:
    if torch.load(path, map_location="cpu", weights_only=False)["config"].get("data") == "vinebot":
        from vinebot_loader import load_vinebot_net
        return load_vinebot_net(path)

   B. robo_project/ml/fusion/fusion_obstacle_node.py, right after "pts = drop_self_hits(pts, self.rig)"
      (REQUIRED: without it the robot's own parts become phantom obstacles):
            from vinebot_loader import drop_robot_parts
            pts = drop_robot_parts(pts, self.rig)

4. Edit C is NEW for V3 (REQUIRED). In the same fusion_obstacle_node.py, REPLACE this one line:
            depth_grid = self.inputs.depth_grid(decode_depth(self.depth[1]))
   with these three, at the same indentation:
            from vinebot_loader import vinebot_depth_grid
            ref_ns = self.cloud[0] if lidar_grid is not None else ns
            depth_grid = vinebot_depth_grid(decode_depth(self.depth[1]), self.depth[0], ref_ns, self.poses, self.rig)
   V3 was not trained on the node's own depth grid (different calibration, no timing correction, and no rule
   for missing depth). With edit C in place, the node's depth no longer suits the team's older fusion models:
   undo edit C before going back to them.

5. Edit D, only for the full system: vinebot_bringup/launch/autonomy.launch.py, "fusion" node. Replace only
   parameters=[...], keep the remappings, and replace USERNAME (see whoami):
                  parameters=[{"sync_tolerance": ParameterValue(L("sync_tolerance"), value_type=float),
                               "forget_s": 20.0,
                               "model_path": "/home/USERNAME/vinebot_v3/vinebot_v3.pt",
                               "use_depth": True}],
6. From the workspace root: colcon build --packages-select robo_project vinebot_bringup
   Then: source install/setup.bash, and step 2 again.

DEPTH CAMERA
The calibration fits only D455 depth ALIGNED TO COLOUR at 1280 x 720. Other sizes are rejected with a message,
but unaligned depth at 1280 x 720 cannot be detected, so check the topic. Check the running camera:
    ros2 topic echo --once --field width  /camera/camera/aligned_depth_to_color/image_raw
    ros2 topic echo --once --field height /camera/camera/aligned_depth_to_color/image_raw
It must publish 1280 and 720. If it does not, set the camera driver's colour profile to 1280 x 720 and turn on
align_depth. The parameter names depend on the realsense2_camera version. Recheck if the camera or LiDAR moves.

DEPTH TIMING (read this)
In the recordings, depth images showed the scene 0.551 s BEFORE the LiDAR stamp. The export does not contain the
depth images' own stamps, so we do not know whether the live robot has the same delay.
- Default (VINEBOT_DEPTH_DT not set): depth is used only after the robot has stood still for 1 s. While it
  moves, the model gets depth = unknown and uses the cameras + LiDAR. A person or object that moves can still be
  in the wrong place in the depth grid.
- After measuring the delay on the robot:
      export VINEBOT_DEPTH_DT=<seconds>   in the terminal that starts the node
  true image time = depth stamp + this value (negative = the image is older than its stamp, range -1 to 1).
  Depth is then moved to the LiDAR time with odometry, also while driving. Do NOT just copy -0.551: if the live
  delay is different, depth is put in the wrong place.
- Depth needs continuous odometry (the node's /odom; autonomy.launch.py connects it to /localization/odom).
  With missing, old or jumping odometry, or gaps over 0.2 s, depth is unknown. The node keeps only the last 400
  odometry messages. If they cover less than about 1.2 s (more than about 330 Hz), depth stays off.
- The stillness check trusts the odometry. If the robot moves and odometry does not show it, depth can be wrong.
- The RGB cameras' timing has not been checked. VINEBOT_DEPTH_DT changes only depth. If the camera and LiDAR
  stamps differ by more than sync_tolerance (0.1 s), the node leaves the LiDAR out, and the safety layer then
  has nothing to protect. Do not raise sync_tolerance to hide this. Find the cause.

RUN ONE of these, never both (two ML nodes would publish to the same topics). Drivers must already be running.
Node alone (depth also needs /odom; add -r /odom:=/wheel_odom if that is your odometry topic):
  ros2 run robo_project fusion_obstacle_node --ros-args \
    -p model_path:=$HOME/vinebot_v3/vinebot_v3.pt -p use_depth:=true -p sync_tolerance:=0.1 \
    -r /camera/front/image_raw:=/camera/camera/color/image_raw \
    -r /camera/front/depth/image_raw:=/camera/camera/aligned_depth_to_color/image_raw
Full system: the team's usual startup, then
  ros2 launch vinebot_bringup autonomy.launch.py python:=$(which python3)

CHECK BEFORE DRIVING (motors off or wheels off the ground)
- Log: "VineBot V3 U-Net (cameras + LiDAR + depth) loaded, safety layer ON", then how depth will be used.
- Robot still for a few seconds, odometry running: "VineBot depth: IN USE for a frame". This and the other
  "VineBot depth" messages appear only once, so they do not show whether depth is on now. "NOT USED" = wrong
  image size. "skipped" = moving or no odometry (normal at startup).
- ros2 param get /fusion_obstacle_node use_depth   must be True. Only one ML node: ros2 node list | grep fusion
- The node's "predictions (N with a sensor missing)" log: N should stay low. Check that LiDAR, depth and all
  4 cameras arrive within sync_tolerance of the front image. A missing camera becomes a black image.
- The node warns that the checkpoint does not record its rig ("all sensors at 1.0 m"): ignore that for V3.
- LiDAR rotation must be applied exactly ONCE. Keep yaw_deg: 90 in vinebot_rig.yaml if the driver publishes
  unrotated points, use 0 if the driver already applies it. Do not feed in clouds already in base_link.
- Box in front, then on the left: /fusion/local_grid must show it in front, then on the left.
- With nothing near, there must be no block of obstacles behind the LiDAR (if there is, edit B is missing).
- Measure the LiDAR position: the rig file says x = 0.395 m, training used 0.425 m. The depth camera position
  is stored relative to the LiDAR, so it follows the LiDAR position in the rig file.

LIMITS
- Keep the safety layer ON (do not set VINEBOT_SAFETY=0). It protects only obstacles in the LiDAR grid, NOT
  ones seen only by depth. It also keeps the LiDAR's false alarms and everything BEHIND an obstacle occupied.
- Low objects (under about 0.2 m near the robot) and glass can be missed, also by the labels.
- Keep a separate emergency stop. This package is not a safety system.
