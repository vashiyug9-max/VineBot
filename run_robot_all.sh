#!/bin/bash
# The 10 REAL-ROBOT terminals (terminal commands PART 3) in ONE window, one tab each, with the ports and
# devices checked on 2026-12-07. Every tab writes its output to logs/real_run/current/NN_name.log.
#   ./run_robot_all.sh          start (new log folder)
#   ./run_robot_all.sh stop     stop everything (or close the window)
# Robot terminal 8 (motion confirmation) is where you answer y / a / s.
WS="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-$HOME/miniconda3/envs/habitat/bin/python}
MOTOR_PORT=/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG03RPBR-if00-port0
IMU_PORT=/dev/serial/by-id/usb-Prolific_Technology_Inc._USB-Serial_Controller-if00-port0
# USB cameras by HUB PORT (the /dev/videoN numbers change after a restart / replugging; usb_cam cannot use the
# by-path links itself, so they are resolved here): hub port .3 = left, .2 = right, .1 = back (checked 2026-12-07)
# 2026-12-11: the hub's own number depends on the laptop's USB socket (1.x on one laptop, 2.x on another), so only
# the camera's port ON THE HUB (.1 / .2 / .3) is used, and only devices named "USB Camera" (not the RealSense or
# the laptop's own webcam).
cam() {
  local l
  for l in /dev/v4l/by-path/*-usb-0:*.$1:1.0-video-index0; do
    [ -e "$l" ] || continue
    [ "$(cat /sys/class/video4linux/$(basename "$(realpath "$l")")/name 2>/dev/null)" = "USB Camera: USB Camera" ] \
      && { realpath "$l"; return; }
  done
  echo MISSING
}
# hub socket of each camera; if a camera was moved: LEFT_PORT=4 ./run_robot_all.sh
CAM_LEFT=$(cam ${LEFT_PORT:-3}); CAM_RIGHT=$(cam ${RIGHT_PORT:-2}); CAM_BACK=$(cam ${BACK_PORT:-1})
if [ "$1" != "stop" ]; then
  echo "cameras: left $CAM_LEFT, right $CAM_RIGHT, back $CAM_BACK"
  miss=""; for d in "$MOTOR_PORT" "$IMU_PORT"; do [ -e "$d" ] || miss="$miss $d"; done
  for c in "$CAM_LEFT" "$CAM_RIGHT" "$CAM_BACK"; do [ "$c" = MISSING ] && miss="$miss camera"; done
  if [ -n "$miss" ]; then echo "NOT STARTED - not connected:$miss"; exit 1; fi
fi
SKETCH=${SKETCH:-imr_lab8_calibrated}

if [ "$1" == "stop" ]; then
  PAT='real_robot\.launch|ros2_control_node|lib/twist_mux|rviz_MID360|livox_ros_driver2_node|rs_launch|realsense2_camera_node|lib/bno055|bin/bno055|usb_cam_node_exe|motion_confirm|autonomy\.launch|wheel_imu_odom|sketch_pf|stationary_local|fusion_obstacle|runner_node|motion_planner|robot_state_publisher|joint_state_publisher|^rviz2'
  # terminal 4 runs the IMU driver in a retry loop: end the loop shells first, or they start a new driver
  # that then fights the next start's driver over the serial port ("multiple access on port")
  for p in $(ps -eo pid,args | grep -E "until ros2 run bno055" | grep -vE "grep|run_robot_all" | awk '{print $1}'); do kill -TERM "$p" 2>/dev/null; done
  for p in $(ps -eo pid,args | grep -E "$PAT" | grep -vE "grep|run_robot_all" | awk '{print $1}'); do kill -INT "$p" 2>/dev/null; done
  sleep 3; echo "stopped"; exit 0
fi

cd "$WS" || exit 1
R=$(date +%F_%H-%M-%S); mkdir -p logs/real_run/$R/ros_log && rm -f logs/real_run/current && ln -s $R logs/real_run/current
L=$WS/logs/real_run/current
# ROS_LOCALHOST_ONLY=1 (2026-12-11): all nodes run on this laptop. Without it, ROS discovery also uses Wi-Fi (a phone
# hotspot whose address changed during a run) and nodes stopped seeing each other: approved moves never reached the
# motors. The LiDAR driver talks to the LiDAR directly (not through ROS), so it is not affected.
# Every OTHER terminal that should talk to these nodes (joystick, checks) needs:  export ROS_LOCALHOST_ONLY=1
ROS="source /opt/ros/humble/setup.bash && source $WS/install/setup.bash && export PYTHONUNBUFFERED=1 ROS_LOCALHOST_ONLY=1"
tab() {   # name, command
  local first="--tab"; [ -z "$OPENED" ] && first="--window --title=VineBot-robot" && OPENED=1
  gnome-terminal $first --title="$1" -- bash -c "cd $WS; $ROS; export ROS_LOG_DIR=$L/ros_log/$1; echo '== $1'; $2 2>&1 | tee $L/$1.log; echo; echo '[$1 ended - Enter to close]'; read"
  sleep 0.5
}
# started from an app terminal / VS Code: drop snap library paths (gnome-terminal / RViz crash otherwise)
unset GTK_PATH GTK_EXE_PREFIX GDK_PIXBUF_MODULE_FILE GDK_PIXBUF_MODULEDIR LOCPATH GIO_MODULE_DIR GTK_IM_MODULE_FILE GSETTINGS_SCHEMA_DIR

tab 01_motors "ros2 launch vinebot_bringup real_robot.launch.py odom_topic:=/wheel_odom joystick:=false serial_port:=$MOTOR_PORT"
tab 02_lidar "source $HOME/livox_ws/install/setup.bash && ros2 launch livox_ros_driver2 rviz_MID360_launch.py"
tab 03_front_camera "ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true align_depth.enable:=true"
# the BNO055 often fails its first serial read after power-up / a hub reset: try again until it runs (Ctrl+C twice ends it)
tab 04_imu "until ros2 run bno055 bno055 --ros-args --params-file /opt/ros/humble/share/bno055/config/bno055_params.yaml -p uart_port:=$IMU_PORT -p uart_timeout:=0.5; do echo '== IMU driver stopped - trying again in 3 s'; sleep 3; done"
tab 05_left_camera "ros2 run usb_cam usb_cam_node_exe --ros-args -r __node:=cam_left -r image_raw:=/camera/left/image_raw -r camera_info:=/camera/left/camera_info -p video_device:=$CAM_LEFT -p pixel_format:=mjpeg2rgb -p image_width:=320 -p image_height:=240"
tab 06_right_camera "sleep 1; ros2 run usb_cam usb_cam_node_exe --ros-args -r __node:=cam_right -r image_raw:=/camera/right/image_raw -r camera_info:=/camera/right/camera_info -p video_device:=$CAM_RIGHT -p pixel_format:=mjpeg2rgb -p image_width:=320 -p image_height:=240"
tab 07_back_camera "sleep 2; ros2 run usb_cam usb_cam_node_exe --ros-args -r __node:=cam_back -r image_raw:=/camera/back/image_raw -r camera_info:=/camera/back/camera_info -p video_device:=$CAM_BACK -p pixel_format:=mjpeg2rgb -p image_width:=320 -p image_height:=240"
tab 08_motion_confirm "sleep 5; ros2 run vinebot_bringup motion_confirm"
# 2026-12-10: heading from the WHEELS (imu_topic:=/imu_disabled, nothing publishes it): the BNO055 gyro lost most
# of a slow turn. To use the gyro again: imu_topic:=/bno055/imu
# terminal 9 waits until the sensors are up; the robot must STAND STILL until it says LOCALIZED
tab 09_autonomy "sleep 15; ros2 launch vinebot_bringup autonomy.launch.py sketch_map:=$SKETCH imu_topic:=/imu_disabled gyro_frame:=world sync_tolerance:=1.0 python:=$PY"
tab 10_rviz "sleep 18; rviz2 -d src/vinebot_description/config/display_localization.rviz"
echo "started: one window 'VineBot-robot', logs in logs/real_run/$R"
