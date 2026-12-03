"""
Motion feedback for runner_node: what the motors REALLY did, measured on the wheel encoders.

runner_node sends speeds on /cmd_vel and steers by the pose it reads on /odom (localization or odometry).
If that pose is wrong (localization / ML failed, IMU sign wrong, ...) the runner keeps sending its last
command - e.g. it keeps turning on the spot because the heading it reads never reaches the target.
This module compares the two, independent of localization and ML:

  /joint_states (left_joint, right_joint, written by the Roboteq driver) -> how far / how much the tracks moved
  pose on /odom                                                         -> how far / how much the pose moved

Plain Python (no ROS), so it can be tested on its own.
"""
import math


class WheelOdometry:
    """Distance driven and turn of the robot from the two wheel joint positions (rad)."""

    def __init__(self, radius, separation, left="left_joint", right="right_joint"):
        self.r, self.sep = float(radius), float(separation)
        self.left, self.right = left, right
        self.dist = 0.0          # m, signed, accumulated (forward +)
        self.turn = 0.0          # rad, accumulated (left +)
        self.v = 0.0             # m/s, latest
        self.w = 0.0             # rad/s, latest
        self.t = None            # time of the last valid message
        self.moved = False       # the motors have moved at least once
        self._prev = None

    def update(self, t, names, positions):
        """One /joint_states message. False if it does not contain both wheel joints (other publishers)."""
        names = list(names)
        if self.left not in names or self.right not in names:
            return False
        l, r = positions[names.index(self.left)], positions[names.index(self.right)]
        if not (math.isfinite(l) and math.isfinite(r)):
            return False
        if self._prev is not None:
            t0, l0, r0 = self._prev
            dl, dr = (l - l0) * self.r, (r - r0) * self.r
            dd, dth = (dl + dr) / 2.0, (dr - dl) / self.sep
            self.dist += dd
            self.turn += dth
            if t > t0:
                self.v, self.w = dd / (t - t0), dth / (t - t0)
            if abs(dd) > 1e-3 or abs(dth) > 1e-3:
                self.moved = True
        self._prev = (t, l, r)
        self.t = t
        return True


class MotionCheck:
    """Compares encoder motion with pose motion in windows of turn_window (rad) or dist_window (m) of
    encoder motion. Returns a problem text when the pose followed less than min_ratio of what the motors did
    (or went the other way)."""

    def __init__(self, turn_window=math.radians(20), dist_window=0.30, min_ratio=0.3):
        self.turn_window, self.dist_window, self.min_ratio = turn_window, dist_window, min_ratio
        self._w0 = None
        self._p0 = None

    def start(self, wheel, pose):
        """pose = (x, y, accumulated (unwrapped) yaw)"""
        self._w0 = (wheel.dist, wheel.turn)
        self._p0 = pose

    def step(self, wheel, pose):
        if self._w0 is None:
            self.start(wheel, pose)
            return None
        wd, wt = wheel.dist - self._w0[0], wheel.turn - self._w0[1]
        pd = math.hypot(pose[0] - self._p0[0], pose[1] - self._p0[1])
        pt = pose[2] - self._p0[2]
        turned, drove = abs(wt) >= self.turn_window, abs(wd) >= self.dist_window
        if not (turned or drove):
            return None
        problem = None
        if turned and pt * math.copysign(1.0, wt) < self.min_ratio * abs(wt):
            problem = (f"motors turned {math.degrees(wt):+.0f} deg, but the pose turned {math.degrees(pt):+.0f} deg")
        elif drove and pd < self.min_ratio * abs(wd):
            problem = f"motors drove {wd:+.2f} m, but the pose moved {pd:.2f} m"
        self.start(wheel, pose)
        return problem
