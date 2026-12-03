#!/usr/bin/env python3
"""
PS4 joystick for the VineBot: calibration, speed mapping, deadman button (L1) and emergency stop (O).
Replaces the separate ps4_ros2 package (same button mapping and speeds), so only joy_node is needed.

  in:  /joy (sensor_msgs/Joy, from joy_node)
  out: out_topic (default /cmd_vel_joy, to twist_mux) - only while L1 is held; one zero command on release
       emergency_topic (default /emergency, std_msgs/Bool, twist_mux lock) - true while O is pressed

Start: hold L2 and R2 fully until "Calibrated - ready to use" (the triggers read 0.0 until they were pressed
once; without the calibration the robot could drive at start), then release both.
Drive (hold L1): R2 / L2 = forward / back at 1/10 speed, with Square 1/5, with X full speed; left stick = turn.
"""
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool

CALIB_TICKS = 20       # x 0.1 s with L2 and R2 fully pressed (as ps4_ros2)


class JoyGate(Node):
    def __init__(self):
        super().__init__("joy_gate")
        self.button = int(self.declare_parameter("enable_button", 4).value)
        out_topic = str(self.declare_parameter("out_topic", "/cmd_vel_joy").value)
        emergency_topic = str(self.declare_parameter("emergency_topic", "/emergency").value)
        self.scale_linear = float(self.declare_parameter("scale_linear", 1.0).value)
        self.scale_angular = float(self.declare_parameter("scale_angular", 1.0).value)
        self.pub = self.create_publisher(Twist, out_topic, 10)
        self.em_pub = self.create_publisher(Bool, emergency_topic, 10)
        self.create_subscription(Joy, "/joy", self.on_joy, 10)
        self.joy = None            # last /joy message
        self.held = False          # L1 held
        self.state = "calibrate"   # calibrate -> release -> ready
        self.calib = 0
        self.ticks = 0
        self.create_timer(0.1, self.tick)   # 10 Hz, as ps4_ros2
        self.get_logger().info(f"PS4 joystick: drives only while button {self.button} (L1) is held -> {out_topic}; "
                               f"O = emergency stop ({emergency_topic}). Press L2 and R2 to calibrate.")

    def on_joy(self, msg: Joy):
        if len(msg.buttons) < 6 or len(msg.axes) < 6:
            self.get_logger().warn(f"/joy has {len(msg.buttons)} buttons / {len(msg.axes)} axes - not a PS4 "
                                   "layout, ignored", throttle_duration_sec=5.0)
            return
        self.joy = msg

    def twist(self, j: Joy) -> Twist:
        """ps4_ros2's mapping: axes[2] / axes[5] = triggers, axes[0] = left stick x; X full, Square 1/5, else 1/10."""
        s_l2 = self.scale_linear * (-0.5 * j.axes[2] + 0.5)     # 0 .. scale  (forward)
        s_r2 = self.scale_linear * (j.axes[5] - 1.0) * 0.5      # -scale .. 0 (backward)
        max_v, max_vr = self.scale_linear, -self.scale_linear
        button_x, button_sq = j.buttons[0] == 1, j.buttons[3] == 1
        fwd_ok = 0.01 <= s_l2 <= max_v
        back_ok = max_vr <= s_r2 <= 0.0
        t = Twist()
        if button_x and fwd_ok:
            t.linear.x = s_l2
        elif button_x and back_ok:
            t.linear.x = s_r2
        elif button_sq and fwd_ok:
            t.linear.x = s_l2 / 5
        elif button_sq and back_ok:
            t.linear.x = s_r2 / 5
        elif fwd_ok:
            t.linear.x = s_l2 / 10
        elif back_ok:
            t.linear.x = s_r2 / 10
        t.angular.z = self.scale_angular * j.axes[0] / 10
        return t

    def tick(self):
        self.ticks += 1
        j = self.joy
        if j is None:
            if self.ticks % 20 == 1:
                self.get_logger().warn("No /joy messages yet - is the PS4 controller connected?")
            return
        l2, r2 = j.axes[2], j.axes[5]
        if self.state == "calibrate":
            if l2 < -0.9 and r2 < -0.9:
                self.calib += 1
                if self.calib % 5 == 0:
                    self.get_logger().info(f"Calibrating: {min(100, 100 * self.calib // CALIB_TICKS)} %")
                if self.calib > CALIB_TICKS:
                    self.state = "release"
                    self.get_logger().info("Release L2 and R2")
            else:
                if self.calib > 0:
                    self.get_logger().info("Calibration interrupted - keep L2 and R2 fully pressed")
                self.calib = 0
                if self.ticks % 30 == 1:
                    self.get_logger().info(f"Press L2 and R2 fully and hold them (L2 {l2:.2f}, R2 {r2:.2f})")
            return
        if self.state == "release":
            if l2 > 0.9 and r2 > 0.9:
                self.state = "ready"
                self.get_logger().info("Calibrated - ready to use (hold L1 to drive, O = emergency stop)")
            return

        self.em_pub.publish(Bool(data=j.buttons[1] == 1))       # O button
        held = len(j.buttons) > self.button and j.buttons[self.button] == 1
        if self.held and not held:
            self.pub.publish(Twist())          # released: stop once, then autonomy takes over
            self.get_logger().info("Joystick released - autonomy may drive again")
        elif held and not self.held:
            self.get_logger().info("Joystick active (L1 held) - overrides autonomy")
        self.held = held
        if held:
            self.pub.publish(self.twist(j))


def main():
    rclpy.init()
    node = JoyGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

