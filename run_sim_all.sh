#!/bin/bash
# Start the whole simulation pipeline (stationary global localization + navigation) in one terminal window,
# one tab per process, in the right order. Every tab also writes its output to logs/sim_run/<name>.log.
#
#   ./run_sim_all.sh                 # with the simulated compass
#   ./run_sim_all.sh nocompass       # LiDAR only (symmetric spots -> AMBIGUOUS, pick a candidate)
#   START="2.0 -3.5 1.57" ./run_sim_all.sh   # robot spawn x y yaw (only the SIMULATOR knows it, not the robot)
#   GOAL="3.0 1.0" ./run_sim_all.sh         # start-up goal x y (default 0 0); pick both on the map with
#                                    #   /usr/bin/python3 src/robo_project/sim/tools/loc_check.py pick --launch
#   ./run_sim_all.sh pick            # RViz + map FIRST: click the spawn (2D Pose Estimate) and the goal (2D Goal
#                                    #   Pose), or type them in the 0_pick tab; then the simulator, ML, localization
#                                    #   and planner start and loc_check.py compares the result with your spawn
#   MODEL=~/robo_project_ws_merged/runs/vinebot_v3/vinebot_v3.pt ./run_sim_all.sh   # another ML checkpoint
#                                    # (its folder is put on PYTHONPATH, e.g. for the VineBot V3 loader)
#
# Stop everything: close the window, or ./run_sim_all.sh stop
WS="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-$HOME/miniconda3/envs/habitat/bin/python}   # python of the conda env "habitat"
LOG="$WS/logs/sim_run"
# Map: the simulator needs imr_lab8_paper_old (lined up with the Habitat scene). imr_lab8_calibrated is the new drawing
# of the REAL room (2026-12-08): only for the robot. Another sketch: SKETCH=<name> ./run_sim_all.sh
# Comparison models: VINEBOT_COMPARE=1|2|4a|4b MODEL=<C1_cameras_only.pt or C2_cameras_depth.pt> ./run_sim_all.sh
SKETCH=${SKETCH:-imr_lab8_paper_old}
read -r SX SY SYAW <<< "${START:--4.1 4.9 0.0}"
read -r GX GY <<< "${GOAL:-0.0 0.0}"
for v in SX SY SYAW GX GY; do printf -v $v "%.3f" "${!v}"; done   # ROS wants 3.000, not 3

if [ "$1" == "stop" ]; then
  for p in $(ps aux | grep -E "[h]abitat_bridge|[w]heel_odom_sim|[c]ompass_sim|[r]unner_node|[f]usion_obstacle_node|[s]ketch_pf_node|[s]tationary_localizer|[m]otion_planner|[m]otion_confirm|[r]obot_state_publisher|[j]oint_state_publisher|[r]viz2" | awk '{print $2}'); do kill "$p"; done
  echo "stopped"; exit 0
fi

mkdir -p "$LOG"
SETUP="cd $WS && source /opt/ros/humble/setup.bash && source install/setup.bash && export PYTHONUNBUFFERED=1"
COMPASS="-p compass_topic:=/compass"
[ "$1" == "nocompass" ] && COMPASS=""

tab() {   # title, command: one gnome-terminal call per tab (the first opens the window); SKIP="names" skips tabs
  [[ " $SKIP " == *" $1 "* ]] && return
  local first="--tab"; [ -z "$OPENED" ] && first="--window --title=VineBot-sim${VINEBOT_COMPARE:+-model-$VINEBOT_COMPARE}" && OPENED=1
  gnome-terminal $first --title="$1" -- bash -c "$SETUP; echo '== $1'; $2 2>&1 | tee $LOG/$1.log; echo; echo '[$1 ended - Enter to close]'; read"
  sleep 0.5
}

# started from VS Code (snap): drop the snap's library paths, or gnome-terminal / RViz crash
unset GTK_PATH GTK_EXE_PREFIX GDK_PIXBUF_MODULE_FILE GDK_PIXBUF_MODULEDIR LOCPATH GIO_MODULE_DIR \
      GTK_IM_MODULE_FILE GSETTINGS_SCHEMA_DIR GIO_LAUNCHED_DESKTOP_FILE
[ -n "$XDG_DATA_DIRS_VSCODE_SNAP_ORIG" ] && export XDG_DATA_DIRS="$XDG_DATA_DIRS_VSCODE_SNAP_ORIG"
[ -n "$XDG_CONFIG_DIRS_VSCODE_SNAP_ORIG" ] && export XDG_CONFIG_DIRS="$XDG_CONFIG_DIRS_VSCODE_SNAP_ORIG"
if [ "$1" == "pick" ]; then   # stage 1: only the map and RViz; 0_pick starts the rest after your clicks
  tab 5_runner_map "$PY -m robo_project.ros.runner_node --ros-args -p sketch_map:=$SKETCH -r /odom:=/localization/odom"
  tab 11_rviz "sleep 2; rviz2 -d src/vinebot_description/config/display_localization.rviz"
  tab 0_pick "/usr/bin/python3 src/robo_project/sim/tools/loc_check.py rviz --sketch $SKETCH"
  echo "map + RViz started: choose the spawn and goal (RViz or the 0_pick tab)"; exit 0
fi
tab 1_habitat "$PY -m robo_project.sim.habitat_bridge --ros-args -p start_x:=$SX -p start_y:=$SY -p start_yaw:=$SYAW -r /cmd_vel:=/cmd_vel_confirmed"
tab 2_wheel_odom "sleep 8; $PY src/robo_project/sim/tools/wheel_odom_sim.py"
tab 3_compass "sleep 8; $PY src/robo_project/sim/tools/compass_sim.py"
tab 4_robot_model "sleep 8; ros2 launch vinebot_description robot_launch.py"
tab 5_runner_map "sleep 10; $PY -m robo_project.ros.runner_node --ros-args -p sketch_map:=$SKETCH -r /odom:=/localization/odom"
ML_ARGS=""; ML_ENV=""
if [ -n "$MODEL" ]; then
  ML_ARGS="-p model_path:=$MODEL"; ML_ENV="export PYTHONPATH=\$PYTHONPATH:$(dirname "$MODEL"); "
  [ -n "$VINEBOT_COMPARE" ] && ML_ENV="${ML_ENV}export VINEBOT_COMPARE=$VINEBOT_COMPARE; "
fi
# lidar_map:=false - raw LiDAR only for the start (tab 8); navigation uses only the ML predictions
tab 6_ml_fusion "sleep 10; $ML_ENV$PY -m robo_project.ml.fusion.fusion_obstacle_node --ros-args -r /odom:=/localization/odom -p lidar_map:=false $ML_ARGS"
tab 7_particle_filter "sleep 12; $PY -m robo_project.localization.sketch_pf_node --ros-args -p odom_topic:=/wheel_odom -p global_init:=true"
tab 8_global_localizer "sleep 12; $PY -m robo_project.localization.stationary_localizer_node --ros-args -p odom_topic:=/wheel_odom $COMPASS"
tab 9_planner "sleep 14; $PY -m robo_project.planning.motion_planner --ros-args -p goal_x:=$GX -p goal_y:=$GY -r /odom:=/localization/odom"
tab 10_motion_confirm "sleep 14; ros2 run vinebot_bringup motion_confirm"
tab 11_rviz "sleep 14; rviz2 -d src/vinebot_description/config/display_localization.rviz"
echo "started: logs in $LOG"
