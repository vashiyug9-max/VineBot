#!/usr/bin/env python3
"""
Measure compass_offset_deg (map heading = compass heading + offset) for the stationary localizer.

Keep the robot still and make sure its pose in RViz is correct (LOCALIZED without the compass, or set with
"2D Pose Estimate"). Then run:
  python3 src/robo_project/localization/tools/compass_offset.py [--compass /bno055/imu] [--pose /localization/odom]
"""
import argparse
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compass", default="/bno055/imu")
    ap.add_argument("--pose", default="/localization/odom")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("compass_offset")
    pose, diffs = [], []

    def on_compass(msg):
        if pose:
            diffs.append(pose[-1] - yaw_of(msg.orientation))

    node.create_subscription(Odometry, args.pose, lambda m: pose.append(yaw_of(m.pose.pose.orientation)), 10)
    node.create_subscription(Imu, args.compass, on_compass, qos_profile_sensor_data)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    if not diffs:
        raise SystemExit(f"no data: {args.pose} {'ok' if pose else 'missing'}, {args.compass} missing or too late")
    s, c = sum(map(math.sin, diffs)), sum(map(math.cos, diffs))
    offset = math.degrees(math.atan2(s, c))
    spread = max(abs(math.degrees(math.remainder(d - math.radians(offset), 2 * math.pi))) for d in diffs)
    print(f"compass_offset_deg:={offset:.1f}   ({len(diffs)} readings, largest deviation {spread:.1f} deg)")


if __name__ == "__main__":
    main()
