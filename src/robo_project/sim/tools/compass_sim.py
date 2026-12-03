#!/usr/bin/env python3
"""
Simulated compass (BNO055 magnetometer heading) for testing the stationary global localization in Habitat:
absolute heading = TRUE heading (/odom of the bridge) + a constant bias (steel / electronics indoors) + noise.
Publishes sensor_msgs/Imu (orientation only) on /compass. In the simulation map frame = world frame, so the
localizer's compass_offset_deg is 0.

  python3 src/robo_project/sim/tools/compass_sim.py --ros-args -p bias_deg:=20.0 -p noise_deg:=5.0
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class CompassSim(Node):
    def __init__(self):
        super().__init__("compass_sim")
        self.bias = math.radians(float(self.declare_parameter("bias_deg", 20.0).value))
        self.noise = math.radians(float(self.declare_parameter("noise_deg", 5.0).value))
        self.rng = np.random.default_rng(int(self.declare_parameter("seed", 0).value))
        self.pub = self.create_publisher(Imu, "/compass", 20)
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.get_logger().info(f"compass = true heading {math.degrees(self.bias):+.0f} deg bias, "
                               f"{math.degrees(self.noise):.0f} deg noise -> /compass")

    def on_odom(self, msg):
        yaw = yaw_of(msg.pose.pose.orientation) + self.bias + self.rng.normal(0.0, self.noise)
        m = Imu()
        m.header.stamp = msg.header.stamp
        m.header.frame_id = "base_footprint"
        m.orientation.z, m.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(m)


def main():
    rclpy.init()
    node = CompassSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
