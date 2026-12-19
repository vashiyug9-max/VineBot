#!/usr/bin/env python3
"""
Stationary global localization: the robot finds WHERE it is on the hand-drawn map WITHOUT moving and without a
typed start pose. It stands still, looks around once (360 deg LiDAR, optionally the ML local grid of the 4
cameras and a compass), matches that view against the whole sketch (localization/global_localizer.py) and hands
the result to the particle filter (sketch_pf_node), which then tracks the robot while it drives.

  ros2 run robo_project stationary_localizer --ros-args -p odom_topic:=/wheel_odom [-p compass_topic:=/bno055/imu]

Active looks (active_looks, default on): look -> drive look_move_m (0.15 m) -> look -> turn look_turn_deg (30 deg,
left or right, look_turn_min_deg 5 if that does not fit) -> look; while the result is unclear, up to look_rounds (3)
such drive + turn rounds. Every look is matched on its own; then each candidate is moved to the robot's final position with the
odometry between the looks and scored against ALL looks together - the best total is the pose (still only if it
is clearly better than a different place). The moves go out on /cmd_vel and need a "y" in motion_confirm (robot
terminal 8): this node publishes the request on /localization/move_request. Forward only if the LiDAR shows
look_clear_m free in front of the bumper, else backward if free there, else the move is skipped; the turn only if
nothing is in the body's turning circle. A move that does not happen within look_move_timeout_s (refused, not
answered) is skipped - the looks so far are used. It does NOT separate a room's 180-deg twins (both twins see the
same after the same move): that still needs the compass or picking a candidate.
Big turns (2026-12-14, big_turns 3, 0 = off): still unclear after the last round (e.g. facing a wall: no room to
drive, only 5 deg turns -> all looks the same) -> turn big_turn_deg (90; 60 / 45 if 90 does not fit) on the spot,
same safety as the other moves ('y' in motion_confirm, body sweep checked in the LiDAR, guarded while turning,
time limit 1.5 x), then a fresh sequence of 1 + 2 x big_turn_look_rounds (3) looks. Up to 3 big turns = every side
of the room; then AMBIGUOUS / NO_MATCH as before.
active_looks:=false = the old behaviour below (one look, never moves).

Safety (active_looks:=false): this node never moves the robot. It only publishes a pose when the match is clearly unique
(LOCALIZED). If two places fit about equally (a symmetric room: the same view turned 180 deg) it reports
AMBIGUOUS with the candidates and keeps waiting - nothing is published, so the planner and path follower
(which need /localization/odom) stay idle. Then:
  - a compass hint (BNO055 magnetometer) separates the twins: compass_topic + compass_offset_deg, or
  - the operator picks a candidate shown in RViz (numbered arrows on /localization/global_candidates):
      ros2 topic pub --once /localization/select_candidate std_msgs/msg/Int32 "{data: 1}"
  - or "2D Pose Estimate" in RViz as before.
  Re-run at any time (robot standing still): ros2 topic pub --once /localization/relocalize std_msgs/msg/Empty "{}"

Inputs
  /map                     the sketch (runner_node; any size / resolution, see config/sketches/)
  lidar_topic              /livox/lidar PointCloud2 (base_footprint in the simulation; the real Livox frame is
                           moved to base_footprint with the rig mounting, as in fusion_obstacle_node)
  /fusion/local_grid       ML local grid of the cameras (use_ml_grid, off by default: not validated yet)
  odom_topic               only to check that the robot really stands still while looking
  compass_topic            optional sensor_msgs/Imu with an ABSOLUTE heading (BNO055 NDOF mode);
                           map yaw = compass yaw + compass_offset_deg. Unknown offset: run once without it in an
                           unambiguous spot - the node logs the offset to use.
Outputs
  /localization/global_pose        PoseWithCovarianceStamped (map), latched - the PF starts from it
  /localization/global_status      std_msgs/String: COLLECTING / LOCALIZED / AMBIGUOUS / NO_MATCH / ...
  /localization/global_candidates  MarkerArray: numbered candidate arrows (green = accepted)
  cmd_topic (/cmd_vel)             the small localization moves (active_looks; through motion_confirm)
  /localization/move_request       std_msgs/String, latched: the move motion_confirm asks about ("" = done)
"""
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import Empty, Int32, String
from visualization_msgs.msg import Marker, MarkerArray

from robo_project.common.rig import drop_self_hits, lidar_to_base, load_rig
from robo_project.localization.global_localizer import (GlobalLocalizer, Hypothesis, Result, grid_observation,
                                                         lidar_observation)


GUARD_DRIVE_M = 0.30    # a localization drive stops if something is this close to the bumper it moves towards


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap1(a):
    return math.atan2(math.sin(a), math.cos(a))


def compose(a, b):
    """2D pose a (x, y, yaw), then b given in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap1(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class StationaryLocalizer(Node):
    def __init__(self):
        super().__init__("stationary_localizer")
        p = self.declare_parameter
        self.lidar_topic = str(p("lidar_topic", "/livox/lidar").value)
        self.use_lidar = bool(p("use_lidar", True).value)
        self.use_ml = bool(p("use_ml_grid", False).value)
        self.odom_topic = str(p("odom_topic", "/wheel_odom").value)
        self.compass_topic = str(p("compass_topic", "").value)
        self.compass_offset = math.radians(float(p("compass_offset_deg", 0.0).value))
        self.compass_tol = float(p("compass_tolerance_deg", 60.0).value)
        self.collect_s = float(p("collect_s", 2.0).value)          # look this long before matching
        self.retry_s = float(p("retry_s", 10.0).value)             # look again after an unclear result
        self.require_odom = bool(p("require_odom", True).value)
        # m: heights counted as walls for the MATCHING (not for the move safety checks: those use 0.05-1.5 m).
        # 2026-12-13: was [0.3, 2.0]. The LiDAR (0.45 m) sees under the desks (top ~0.75 m): only a few leg /
        # underside points, which do not fit the solid desk blocks of the sketch. Above the desks and chairs, below
        # the ceiling, only walls / cupboards / pillars remain (as pointcloud_to_laserscan's min_height). Offline,
        # 300 Habitat poses: next to a desk 47 % -> 84 % localized, open space 86 % -> 95 %, wrong poses 1 -> 0.
        self.band = tuple(p("wall_band", [1.2, 2.4]).value)
        self.max_range = float(p("max_range", 15.0).value)
        # 2026-12-13: furniture tie-break. The 1.2-2.4 m band sees only walls; between desks / chairs that can be a
        # single straight wall, which fits several places along it (AMBIGUOUS). The sketch also draws the desk
        # blocks, and the LOW LiDAR band (desk edges, cupboards) sees them: when places tie on the walls, the one
        # where the low points fall on drawn obstacles wins - only if it wins by furniture_margin (chairs and people
        # are not drawn; they lower every place about equally). Offline, 300 Habitat poses: 18 of 20 AMBIGUOUS
        # settled correctly, 0 wrong, 2 still ambiguous.
        self.furn_on = bool(p("furniture_tiebreak", True).value)
        self.furn_band = tuple(p("furniture_band", [0.3, 1.0]).value)
        self.furn_margin = float(p("furniture_margin", 0.08).value)
        self.furn_sigma = float(p("furniture_sigma", 0.25).value)
        self.furn_field, self.low_now = None, np.zeros((0, 2))
        self.loc_kw = dict(
            sigma_occ=float(p("sigma_occ", 0.35).value),               # m: how far the drawing may be off
            min_score=float(p("min_score", 0.65).value),
            min_margin=float(p("min_margin", 0.06).value),
            scales=tuple(p("scales", [0.96, 1.0, 1.04]).value),
            yaw_step_deg=float(p("yaw_step_deg", 2.0).value))
        self.rig = load_rig(str(p("rig", "").value))
        lid = self.rig["lidar"]
        self.lidar_xy = (float(lid.get("x", 0.0)), float(lid.get("y", 0.0)))
        # active looks: look -> move -> look -> turn -> look, combined (see the module docstring)
        self.active = bool(p("active_looks", True).value)
        self.move_m = float(p("look_move_m", 0.15).value)
        # 2026-12-08: turn 30 deg (5 deg changed almost nothing in the view), left or right, 5 deg if 30 does not fit;
        # an unclear result is followed by more drive + turn rounds instead of asking the operator to pick a place
        self.turn_rad = math.radians(float(p("look_turn_deg", 30.0).value))
        self.turn_min = math.radians(float(p("look_turn_min_deg", 5.0).value))
        self.rounds = max(1, int(p("look_rounds", 3).value))
        self.max_looks = 1 + 2 * self.rounds
        self.lin_speed = float(p("look_speed", 0.10).value)          # m/s
        self.ang_speed = float(p("look_turn_speed", 0.15).value)     # rad/s
        self.clear_m = float(p("look_clear_m", 0.50).value)          # free space needed beyond the move
        self.move_timeout = float(p("look_move_timeout_s", 60.0).value)
        # safety: a move is stopped after look_move_time_factor x its expected time + 2 s of REAL driving, whatever
        # the odometry says (a sideways-mounted IMU once let a "5 deg" turn run 24 s = ~90 deg). Driving = the
        # motors get our command (confirmed_topic, motion_confirm's output) or the odometry shows motion.
        self.time_factor = float(p("look_move_time_factor", 3.0).value)
        self.last_confirmed = 0.0               # wall time of the last non-zero command that reached the motors
        self.create_subscription(Twist, str(p("confirmed_topic", "/cmd_vel_confirmed").value), self.on_confirmed, 10)
        rob = self.rig.get("robot", {"length": 1.15, "width": 0.60})
        self.half_l, self.half_w = float(rob["length"]) / 2, float(rob["width"]) / 2
        # LiDAR points inside the robot's footprint + this margin are the robot itself, at ANY height (0 = off)
        self.body_filter = float(p("body_filter_m", 0.10).value)
        # 2026-12-14: big turns. Real robot facing a wall (14 Dec runs 13:16 / 13:18): no room to drive, only a 5 deg
        # turn -> 7 nearly identical looks of one flat wall -> AMBIGUOUS / NO_MATCH. Now, when the normal looks end
        # unclear, the robot turns big_turn_deg (90) on the spot - checked against its 1.15 x 0.60 m body (rig) and
        # the LiDAR like every look move, guarded while turning, and only after 'y' in motion_confirm - and starts
        # a fresh look sequence (big_turn_look_rounds drive + turn rounds) facing a new side of the room. Up to
        # big_turns (3) times: 90, 180, 270 deg -> every side seen once. The looks before a big turn are NOT
        # combined with those after it (the wheel heading drifts ~8 % over 90 deg on the real robot).
        # If 90 deg does not fit, big_turn_fallback_deg (60, 45) is tried; nothing fits -> stop as before.
        self.big_turn = math.radians(float(p("big_turn_deg", 90.0).value))
        self.big_turns = max(0, int(p("big_turns", 3).value))                 # 0 = off
        self.big_fallback = [math.radians(float(a)) for a in p("big_turn_fallback_deg", [60.0, 45.0]).value]
        self.big_margin = float(p("big_turn_margin_m", 0.15).value)          # free space around the swept body
        self.big_rounds = max(1, int(p("big_turn_look_rounds", 1).value))   # 1 -> 3 looks after each big turn
        # 90 deg at 0.15 rad/s = 10.5 s; stopped after 1.5 x that + 2 s = 17.7 s of real turning (<= ~150 deg)
        self.big_time_factor = float(p("big_turn_time_factor", 1.5).value)
        # too close to a wall for the spin (a 90 deg spin with 0.15 m margin needs ~0.85 m from the centre, ~0.28 m
        # in front of the bumper): first a straight drive of one of these lengths, the shortest that gives room
        self.big_backoff = sorted(float(v) for v in p("big_turn_backoff_m", [0.15, 0.30, 0.45]).value)
        self.big_pending = None                 # unclear Result waiting for the big turn after such a drive
        self.big_done, self.big_dir = 0, 1      # big turns made in this run, side of the last one (+1 = left)
        self.phase_max = self.max_looks         # looks of the current sequence (max_looks, or the shorter one
                                                # after a big turn)
        self.looks = []                         # active looks so far: dict(occ, free, odom, R, pts)
        self.move = None                        # running move: dict(kind, dir, start, t_progress, last, text)
        self.odom_now = None                    # latest odometry pose (x, y, yaw)

        self.loc = None
        self.map_key = None
        self.state = "WAIT_MAP"
        self.clouds, self.grids = [], []
        self.collect_start = None
        self.odom_ref = None
        self.last_odom_t = None
        self.moving = False
        self.compass = None                     # (time, yaw)
        self.result = None
        self.next_try = 0.0
        self.busy = False
        self.warned_frame = False

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, 10)
        if self.use_lidar:
            self.create_subscription(PointCloud2, self.lidar_topic, self.on_cloud, 5)
        if self.use_ml:
            self.create_subscription(OccupancyGrid, "/fusion/local_grid", self.on_grid, 5)
        self.create_subscription(Odometry, self.odom_topic, self.on_odom, 50)
        if self.compass_topic:
            self.create_subscription(Imu, self.compass_topic, self.on_compass, 20)
        self.create_subscription(Empty, "/localization/relocalize", self.on_relocalize, 2)
        self.create_subscription(Int32, "/localization/select_candidate", self.on_select, 2)
        # 2026-12-08: pose check while driving (runner_node asks at a new goal and at waypoints): match only NEAR the
        # particle filter's pose, and move the filter there if it is clearly off (see run_check)
        self.check_radius = float(p("check_radius_m", 2.5).value)
        self.check_yaw = math.radians(float(p("check_yaw_deg", 20.0).value))
        self.check_min_m = float(p("check_min_error_m", 0.4).value)      # correct only errors above this ...
        self.check_min_yaw = math.radians(float(p("check_min_error_deg", 10.0).value))   # ... or above this
        self.check_min_score = float(p("check_min_score", 0.60).value)   # the new place must fit this well ...
        self.check_gain = float(p("check_min_gain", 0.10).value)         # ... this much better than the old one ...
        self.check_margin = float(p("check_min_margin", 0.03).value)     # ... and than any other place nearby
        self.check = None                       # running check: dict(t0, clouds, start)
        self.pf_pose = None                     # latest particle filter pose (x, y, yaw)
        self.create_subscription(Odometry, "/localization/odom", self.on_pf_pose, 10)
        self.create_subscription(Empty, "/localization/check_request", self.on_check_request, 2)
        self.check_pub = self.create_publisher(String, "/localization/check_result", 2)
        self.corrected_pub = self.create_publisher(Empty, "/localization/pose_corrected", 2)
        self.create_timer(0.2, self.check_tick)
        # "2D Pose Estimate" in RViz: the operator sets the pose -> this node stops its run at once (no more move
        # questions / drive commands that would mix with the path follower's, see on_initialpose)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initialpose, 5)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/localization/global_pose", latched)
        self.status_pub = self.create_publisher(String, "/localization/global_status", latched)
        self.cand_pub = self.create_publisher(MarkerArray, "/localization/global_candidates", latched)
        self.cmd_pub = self.create_publisher(Twist, str(p("cmd_topic", "/cmd_vel").value), 10)
        self.req_pub = self.create_publisher(String, "/localization/move_request", latched)
        self.req_pub.publish(String(data=""))                         # no old request left over
        self.create_timer(0.2, self.tick)
        self.create_timer(0.1, self.motion_tick)
        moves = (f"active looks: look, {self.move_m:.2f} m drive, look, {math.degrees(self.turn_rad):.0f} deg turn, "
                 f"look - each move only after 'y' in motion_confirm" if self.active else "This node never moves the robot")
        self.say(f"waiting for /map ... (LiDAR {self.lidar_topic if self.use_lidar else 'off'}, ML grid "
                 f"{'on' if self.use_ml else 'off'}, compass {self.compass_topic or 'off'}). {moves}.")

    # ── helpers ─────────────────────────────────────────────────────────────
    def say(self, text, warn=False):
        # two call sites: rclpy does not allow one log statement to change its severity
        if warn:
            self.get_logger().warn(text)
        else:
            self.get_logger().info(text)
        self.status_pub.publish(String(data=f"{self.state}: {text}"))

    def phase_tag(self):
        return f" after big turn {self.big_done}/{self.big_turns}" if self.big_done else ""

    def reset_looks(self):
        """A new localization run: no looks, no big turns made yet."""
        self.looks = []
        self.big_done, self.big_dir, self.phase_max, self.big_pending = 0, 1, self.max_looks, None

    def restart(self, why=""):
        self.state = "COLLECTING"
        self.clouds, self.grids = [], []
        self.collect_start = None
        self.odom_ref = None
        if why:
            self.say(why)

    # ── inputs ──────────────────────────────────────────────────────────────
    def on_map(self, msg: OccupancyGrid):
        key = (msg.info.width, msg.info.height, round(msg.info.resolution, 6),
               round(msg.info.origin.position.x, 4), round(msg.info.origin.position.y, 4))
        if key == self.map_key:
            return
        occ = np.asarray(msg.data, np.int16).reshape(msg.info.height, msg.info.width) != 0
        self.loc = GlobalLocalizer(occ, (msg.info.origin.position.x, msg.info.origin.position.y),
                                   msg.info.resolution, **self.loc_kw)
        self.map_key = key
        self.get_logger().info(f"map {msg.info.width} x {msg.info.height} @ {msg.info.resolution} m "
                               f"({msg.info.width * msg.info.resolution:.1f} x {msg.info.height * msg.info.resolution:.1f} m); "
                               f"search grid {self.loc.sres} m")
        if self.state in ("WAIT_MAP", "COLLECTING"):
            self.restart("map received - keep the robot still, looking around ...")

    def on_cloud(self, msg: PointCloud2):
        guarding = self.move is not None            # a localization move is open: watch for obstacles
        checking = self.check is not None and not self.moving
        if not guarding and not checking and (self.state != "COLLECTING" or self.moving):
            return
        # read_points (not read_points_numpy): the real Livox cloud mixes field types (x/y/z/intensity float32,
        # tag/line uint8, timestamp float64), which read_points_numpy refuses
        s = read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        pts = np.column_stack([s["x"], s["y"], s["z"]]).astype(np.float64)
        if msg.header.frame_id not in ("", "base_footprint"):
            pts = lidar_to_base(pts, self.rig)
            if not self.warned_frame:
                self.get_logger().info(f"{self.lidar_topic} in frame '{msg.header.frame_id}': moved to base_footprint "
                                       f"with the rig LiDAR mounting")
                self.warned_frame = True
        pts = drop_self_hits(pts, self.rig)
        if self.body_filter > 0:
            # the real robot carries laptop, mast, e-stop box, hubs and cables ABOVE the LiDAR (0.45 m): drop_self_hits
            # keeps those (it only removes up to lidar height + 0.10 m), and the matching took them as walls next to
            # the robot. Here every point inside the footprint + body_filter_m is removed, at any height.
            body = ((np.abs(pts[:, 0]) <= self.half_l + self.body_filter)
                    & (np.abs(pts[:, 1]) <= self.half_w + self.body_filter))
            pts = pts[~body]
        if guarding:
            self.guard_move(pts)
            return
        if checking:
            c = self.check                          # run_check (other thread) may set self.check = None meanwhile
            if c is not None and not c["busy"]:
                c["clouds"].append(pts)
            return
        self.clouds.append(pts)

    # ── pose check while driving ────────────────────────────────────────────
    def on_pf_pose(self, msg: Odometry):
        q = msg.pose.pose
        self.pf_pose = (q.position.x, q.position.y, yaw_of(q.orientation))

    def on_check_request(self, _msg):
        if self.check is not None:
            return
        if self.loc is None or self.pf_pose is None or self.move is not None or self.state == "COLLECTING":
            self.check_pub.publish(String(data="skipped: no pose yet / initial localization running"))
            return
        self.check = dict(t0=time.monotonic(), clouds=[], busy=False)

    def check_tick(self):
        c = self.check
        if c is None or c["busy"]:
            return
        age = time.monotonic() - c["t0"]
        if len(c["clouds"]) >= 10:
            c["busy"] = True
            threading.Thread(target=self.run_check, args=(c,), daemon=True).start()
        elif age > 6.0:
            self.check = None
            self.check_pub.publish(String(data="skipped: no scans (robot still moving?)"))

    def run_check(self, c):
        try:
            text = self.match_nearby(np.concatenate(c["clouds"]))
        except Exception as e:                      # never block the path follower
            text = f"skipped: {type(e).__name__}: {e}"
        self.say(f"pose check: {text}", warn=text.startswith("CORRECTED"))
        self.check = None
        self.check_pub.publish(String(data=text))

    def match_nearby(self, pts):
        """Best pose within check_radius_m / check_yaw_deg of the particle filter's pose. Sends it to the filter
        only if it is clearly better than the current one and than every other place nearby."""
        px, py, pa = self.pf_pose
        o, f = lidar_observation(pts, self.lidar_xy, band=self.band, res=self.loc.sres, max_range=self.max_range)
        o, f = self.loc._thin(np.asarray(o).reshape(-1, 2)), self.loc._thin(np.asarray(f).reshape(-1, 2))
        score = lambda x, y, a: self.loc.score_pose(o, f, x, y, a, 1.0)[0]
        here = score(px, py, pa)
        found = []
        for da in np.linspace(-self.check_yaw, self.check_yaw, 11):
            for dx in np.arange(-self.check_radius, self.check_radius + 1e-6, 0.2):
                for dy in np.arange(-self.check_radius, self.check_radius + 1e-6, 0.2):
                    found.append((score(px + dx, py + dy, pa + da), px + dx, py + dy, pa + da))
        found.sort(reverse=True)
        best = found[0]
        step, astep = 0.1, math.radians(2.0)                       # refine
        for _ in range(3):
            improved = True
            while improved:
                improved = False
                _, x, y, a = best
                for dx, dy, da in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, astep),
                                   (0, 0, -astep)):
                    s_ = score(x + dx, y + dy, a + da)
                    if s_ > best[0] + 1e-6:
                        best, improved = (s_, x + dx, y + dy, a + da), True
            step, astep = step / 2, astep / 2
        s_best, x, y, a = best
        other = next((s_ for s_, ox, oy, _ in found if math.hypot(ox - x, oy - y) > 0.6), 0.0)
        err = math.hypot(x - px, y - py)
        yaw_err = abs(math.atan2(math.sin(a - pa), math.cos(a - pa)))
        info = (f"error {err:.2f} m / {math.degrees(yaw_err):.0f} deg, fit here {here:.2f}, best {s_best:.2f} at "
                f"({x:.2f}, {y:.2f}, {math.degrees(wrap1(a)):.0f} deg), next place {other:.2f}")
        if err < self.check_min_m and yaw_err < self.check_min_yaw:
            return f"ok: {info}"
        if s_best < self.check_min_score or s_best - here < self.check_gain or s_best - other < self.check_margin:
            return f"unsure, pose kept: {info}"
        self.publish_pose(Hypothesis(x, y, wrap1(a), s_best, 1.0))
        self.corrected_pub.publish(Empty())
        return f"CORRECTED: {info}"

    def guard_move(self, pts):
        """Checked with every new scan while a move is open (waiting for 'y' or driving): two blocked scans in a row
        stop / cancel the move. Drive: nothing within 0.30 m of the bumper it moves towards. Turn: nothing in the
        area the body still has to sweep (same margin as the check before the move)."""
        m = self.move
        self.last_scan_t = time.monotonic()
        if m["kind"] == "drive":
            x0, x1 = (self.half_l, self.half_l + GUARD_DRIVE_M)
            if m["dir"] < 0:
                x0, x1 = -x1, -x0
            clear = self._box_clear(pts, x0, x1)
        else:
            done = abs(compose(inverse(m["start"]), self.odom_now)[2]) if self.odom_now is not None else 0.0
            clear = self._turn_clear(pts, m["dir"] * max(0.0, m["goal"] - done), m["margin"])
        m["blocked"] = 0 if clear else m["blocked"] + 1
        if m["blocked"] >= 2:
            self.finish_move(f"{m['kind']} STOPPED: obstacle in the way (LiDAR) - next look from here", warn=True)

    def on_grid(self, msg: OccupancyGrid):
        if self.state != "COLLECTING" or self.moving:
            return
        g = np.asarray(msg.data, np.int16).reshape(msg.info.height, msg.info.width)
        self.grids.append((g, (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution))

    def on_odom(self, msg: Odometry):
        o = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        self.last_odom_t = time.monotonic()
        self.odom_now = o
        tw = msg.twist.twist
        moving = abs(tw.linear.x) > 0.02 or abs(tw.linear.y) > 0.02 or abs(tw.angular.z) > 0.02
        if self.odom_ref is not None:
            d = math.hypot(o[0] - self.odom_ref[0], o[1] - self.odom_ref[1])
            da = abs(math.atan2(math.sin(o[2] - self.odom_ref[2]), math.cos(o[2] - self.odom_ref[2])))
            moving = moving or d > 0.02 or da > math.radians(1.0)
        elif self.state == "COLLECTING":
            self.odom_ref = o
        if moving and self.state == "COLLECTING":
            if self.clouds or self.grids:
                self.restart("robot moved while looking - starting again (keep it still)")
            else:
                # still rolling before the first scan (it coasts a few cm after a move): the reference follows,
                # else a roll of > 2 cm left the robot "moving" for ever and the next look never started
                self.odom_ref = o
        self.moving = moving

    def on_confirmed(self, msg: Twist):
        if abs(msg.linear.x) > 1e-3 or abs(msg.angular.z) > 1e-3:
            self.last_confirmed = time.monotonic()

    def on_compass(self, msg: Imu):
        self.compass = (time.monotonic(), yaw_of(msg.orientation))

    def on_relocalize(self, _msg):
        self.result = None
        self.stop_move()
        self.reset_looks()
        self.restart("relocalize requested - keep the robot still, looking around ...")

    def on_initialpose(self, msg: PoseWithCovarianceStamped):
        """The operator set the pose in RViz (the particle filter starts there by itself): stop any running look /
        move sequence and wait. On the real robot a still-running sequence once took the operator's 'y' meant for
        the first waypoint, drove together with the path follower and caused a false 'Stalled' obstacle report."""
        was = self.state
        self.stop_move()
        self.reset_looks()
        self.clouds, self.grids, self.collect_start, self.odom_ref = [], [], None, None
        self.state = "WAIT_OPERATOR"
        q = msg.pose.pose
        self.say(f"pose set by the operator in RViz ({q.position.x:.2f}, {q.position.y:.2f}, "
                 f"{math.degrees(yaw_of(q.orientation)):.0f} deg) - localization run stopped (was {was}). Look again "
                 f"only on request: ros2 topic pub --once /localization/relocalize std_msgs/msg/Empty \"{{}}\"")

    def on_select(self, msg: Int32):
        """Operator choice among the candidates of an AMBIGUOUS result (1 = first)."""
        if self.result is None or not self.result.hypotheses:
            self.say("no candidates to choose from", warn=True)
            return
        i = int(msg.data) - 1
        if not 0 <= i < len(self.result.hypotheses):
            self.say(f"candidate {msg.data} does not exist (1 .. {len(self.result.hypotheses)})", warn=True)
            return
        h = self.result.hypotheses[i]
        self.state = "LOCALIZED"
        self.publish_pose(h, operator=True)
        self.say(f"operator chose candidate {i + 1}: ({h.x:.2f}, {h.y:.2f}, {math.degrees(h.yaw):.0f} deg) - pose sent "
                 f"to the particle filter")
        self.publish_candidates(self.result, chosen=i)

    # ── main loop ───────────────────────────────────────────────────────────
    def tick(self):
        if self.state != "COLLECTING" or self.loc is None or self.busy:
            return
        now = time.monotonic()
        if now < self.next_try:
            return
        if self.require_odom and (self.last_odom_t is None or now - self.last_odom_t > 1.0):
            self.say(f"no odometry on {self.odom_topic}: cannot check that the robot stands still - waiting", warn=True)
            self.next_try = now + 3.0
            return
        if self.moving:
            return
        have = len(self.clouds) if self.use_lidar else len(self.grids)
        if have == 0:
            return
        if self.collect_start is None:
            self.collect_start = now
            self.say(f"looking around for {self.collect_s:.0f} s ...")
            return
        if now - self.collect_start < self.collect_s:
            return
        self.busy = True
        threading.Thread(target=self.run_match, daemon=True).start()

    def run_match(self):
        try:
            self._run_match()
        except Exception as e:                    # never die silently: report and retry
            self.say(f"matching failed: {type(e).__name__}: {e}", warn=True)
            self.stop_move()
            self.reset_looks()
            self.next_try = time.monotonic() + self.retry_s
            self.restart()
        finally:
            self.busy = False

    def _run_match(self):
        occ, free = [], []
        if self.use_lidar and self.clouds:
            o, f = lidar_observation(np.concatenate(self.clouds), self.lidar_xy, band=self.band, res=self.loc.sres,
                                     max_range=self.max_range)
            occ.append(o), free.append(f)
            self.low_now = lidar_observation(np.concatenate(self.clouds), self.lidar_xy, band=self.furn_band,
                                             res=self.loc.sres, max_range=self.max_range)[0]
        if self.use_ml and self.grids:
            g0, org, cell = self.grids[-1]
            stack = np.stack([g for g, _, _ in self.grids if g.shape == g0.shape]).astype(np.float32)
            known = (stack >= 0).sum(0)
            mean = np.where(known > 0, np.where(stack >= 0, stack, 0).sum(0) / np.maximum(known, 1), -1)
            o, f = grid_observation(mean, org, cell, res=self.loc.sres)
            occ.append(o), free.append(f)
        occ = np.concatenate(occ) if occ else np.zeros((0, 2))
        free = np.concatenate(free) if free else np.zeros((0, 2))
        prior = None
        if self.compass_topic:
            if self.compass is None or time.monotonic() - self.compass[0] > 1.0:
                self.get_logger().warn(f"no recent compass on {self.compass_topic}: matching without heading hint")
            else:
                prior = self.compass[1] + self.compass_offset
        n_scans = len(self.clouds)
        self.prior_now = prior                    # stored with the look: combine() checks the compass again
        R = self.loc.localize(occ, free, yaw_prior=prior, yaw_tol_deg=self.compass_tol)
        if self.state == "WAIT_OPERATOR":         # the operator set the pose while this look was being matched
            return
        head = (f"{n_scans} scans, {len(occ)} wall / {len(free)} free points, {R.seconds:.1f} s"
                + (f", compass hint {math.degrees(prior):.0f} deg" if prior is not None else ""))
        if self.active:
            odom_look = self.odom_ref if self.odom_ref is not None else self.odom_now
            pts = np.concatenate(self.clouds) if self.clouds else np.zeros((0, 3))
            self.clouds, self.grids, self.collect_start = [], [], None
            R = self.active_step(R, occ, free, odom_look, pts, head)
            if R is None:
                return                              # a move and another look follow
            head = f"{len(self.looks)} looks combined{self.phase_tag()}, {R.seconds:.1f} s"
            self.reset_looks()
        elif R.status == "AMBIGUOUS":
            R = self.furniture_tiebreak(R, [dict(low=self.loc._thin(self.low_now))], [(0.0, 0.0, 0.0)])
        self.result = R
        self.publish_candidates(R)
        b = R.best
        if R.status == "LOCALIZED":
            self.state = "LOCALIZED"
            self.publish_pose(b)
            self.say(f"LOCALIZED at ({b.x:.2f}, {b.y:.2f}, {math.degrees(b.yaw):.0f} deg), score {b.score:.2f}, "
                     f"margin {R.margin:.2f} to the next place, scale {b.scale:.2f} ({head}) - pose sent to the "
                     f"particle filter" + (f". {R.reason}" if R.reason else ""))
            if self.compass is not None and prior is None:
                off = math.degrees(math.atan2(math.sin(b.yaw - self.compass[1]), math.cos(b.yaw - self.compass[1])))
                self.get_logger().info(f"compass calibration: compass_offset_deg := {off:.1f}")
            if abs(b.scale - 1.0) > 0.03:
                self.get_logger().warn(f"the view fits best with the sketch scaled by {b.scale:.2f}: the sketch size "
                                       f"in config/sketches/ may be off by {100 * (1 / b.scale - 1):+.0f} %")
            return
        lines = "; ".join(f"[{i + 1}] ({h.x:.1f}, {h.y:.1f}, {math.degrees(h.yaw):.0f} deg) {h.score:.2f}"
                          for i, h in enumerate((R.hypotheses or [])[:4]))
        # active looks: no automatic repeat (it would ask for the moves again) - wait for the operator
        self.state = "WAIT_OPERATOR" if self.active else "COLLECTING"
        retry = ("Look again (and move again) with: ros2 topic pub --once /localization/relocalize std_msgs/msg/Empty "
                 "\"{}\"" if self.active else f"Retrying in {self.retry_s:.0f} s.")
        self.say(f"{R.status}: {R.reason} ({head}). Candidates: {lines}. NOT moving. Options: compass hint, "
                 f"pick one (ros2 topic pub --once /localization/select_candidate std_msgs/msg/Int32 \"{{data: 1}}\"), "
                 f"2D Pose Estimate in RViz, or add asymmetric features to the sketch. {retry}",
                 warn=True)
        self.next_try = time.monotonic() + self.retry_s
        self.clouds, self.grids, self.collect_start, self.odom_ref = [], [], None, None

    # ── active looks: look -> drive -> look -> turn -> look -> combine ───────────
    def active_step(self, R, occ, free, odom_look, pts, head):
        """Store this look; start the next move, or return the combined Result: after looks 3, 5, 7 ... if one place
        clearly wins, or after the last round. Still unclear after the last round: a big turn (big_turn_deg) and a
        new, shorter look sequence facing another side of the room, up to big_turns times."""
        if odom_look is None:
            raise RuntimeError("no odometry pose for this look")
        if self.big_pending is not None:
            # the robot drove away from a wall to get room for a big turn: this view only checks that room again
            total, self.big_pending = self.big_pending, None
            if self.start_big_turn(total, pts, allow_backoff=False):
                return None
            return total
        self.looks.append(dict(occ=self.loc._thin(np.asarray(occ).reshape(-1, 2)),
                               free=self.loc._thin(np.asarray(free).reshape(-1, 2)), odom=odom_look, R=R,
                               prior=getattr(self, "prior_now", None),
                               low=self.loc._thin(np.asarray(self.low_now).reshape(-1, 2))))
        n, b = len(self.looks), R.best
        best = (f", best ({b.x:.2f}, {b.y:.2f}, {math.degrees(b.yaw):.0f} deg) score {b.score:.2f}, margin "
                f"{R.margin:.2f}" if b is not None else "")
        self.say(f"look {n}/{self.phase_max}{self.phase_tag()}: {R.status}{best} ({head})")
        self.publish_candidates(R)
        if n % 2 == 0:
            self.start_move("turn", pts)
            return None
        if n > 1:
            total = self.combine()
            if total.status == "LOCALIZED":
                return total
            if n >= self.phase_max:
                if self.big_done < self.big_turns and self.start_big_turn(total, pts):
                    return None                     # big turn, then a fresh look sequence
                return total
            self.say(f"{total.status} after {n} looks ({total.reason}) - another round: drive and turn")
            self.publish_candidates(total)
        self.start_move("drive", pts)
        return None

    def _box_clear(self, pts, x0, x1):
        """No wall-height LiDAR return in the strip x0..x1 (robot frame) as wide as the body + 0.10 m."""
        if len(pts) == 0:
            return False                        # saw nothing: cannot tell
        m = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (np.abs(pts[:, 1]) <= self.half_w + 0.10)
             & (pts[:, 2] > 0.05) & (pts[:, 2] < 1.5))
        return int(m.sum()) < 5

    def _turn_clear(self, pts, angle=None, margin=0.05):
        """No LiDAR return in the area the body REALLY sweeps when it turns on the spot by `angle` (rad, default
        look_turn_deg, + 2 deg extra): the body outline + margin, rotated in 1-deg steps. (A full-circle check
        refused even a 5 deg turn next to a table 0.3 m beside the robot.) Points within own_band (0.10 m) of the
        unturned body are the robot's own parts - they turn with it (on the real robot something mounted at the
        front-right corner sticks ~5 cm out of the 1.15 x 0.60 m outline) - and do not count."""
        if len(pts) == 0:
            return False
        angle = self.turn_rad if angle is None else angle              # + = left, - = right
        end = math.copysign(abs(angle) + math.radians(2.0), angle)
        m = (pts[:, 2] > 0.05) & (pts[:, 2] < 1.5)
        x, y = pts[m, 0], pts[m, 1]
        own_band = 0.10
        own = (np.abs(x) <= self.half_l + own_band) & (np.abs(y) <= self.half_w + own_band)
        x, y = x[~own], y[~own]
        hit = np.zeros(len(x), bool)
        for a in np.linspace(0.0, end, max(2, int(math.degrees(abs(end))) + 1)):
            c, s = math.cos(a), math.sin(a)                  # body turned by a: point in the body's frame
            bx, by = c * x + s * y, -s * x + c * y
            hit |= (np.abs(bx) <= self.half_l + margin) & (np.abs(by) <= self.half_w + margin)
        return int(hit.sum()) < 5

    def start_move(self, kind, pts):
        nxt = len(self.looks) + 1
        if self.odom_now is None:
            self.restart(f"no odometry pose - look {nxt}/{self.phase_max}{self.phase_tag()} from the same spot")
            return
        goal, margin = self.move_m, 0.0
        if kind == "drive":
            reach = self.move_m + self.clear_m
            if self._box_clear(pts, self.half_l, self.half_l + reach):
                d = 1
            elif self._box_clear(pts, -(self.half_l + reach), -self.half_l):
                d = -1
            else:
                self.restart(f"no {reach:.2f} m of room in front or behind - drive skipped, look {nxt}/{self.phase_max}{self.phase_tag()} "
                             f"from the same spot")
                return
            text = (f"drive {self.move_m:.2f} m {'forward' if d > 0 else 'BACKWARD'} at {self.lin_speed:.2f} m/s "
                    f"(localization: look {nxt} of {self.phase_max}{self.phase_tag()})")
        else:
            # the big turn keeps a wider margin (0.15 m): points within 10 cm of the body are filtered out, a wall
            # that close is then only seen where it continues past the robot's ends
            d = None
            for angle, margin in ((self.turn_rad, 0.15), (self.turn_min, 0.05)):   # margin is kept for guard_move
                d = next((side for side in (1, -1) if self._turn_clear(pts, side * angle, margin)), None)
                if d is not None:
                    goal = angle
                    break
            if d is None:
                self.restart(f"something is in the turning circle - turn skipped, look {nxt}/{self.phase_max}{self.phase_tag()} from the "
                             f"same spot")
                return
            text = (f"turn {math.degrees(goal):.0f} deg {'LEFT' if d > 0 else 'RIGHT'} on the spot "
                    f"(localization: look {nxt} of {self.phase_max}{self.phase_tag()})")
        self._begin_move(kind, d, goal, margin, text)

    def start_big_turn(self, total, pts, allow_backoff=True):
        """The look sequence ended unclear: turn big_turn_deg on the spot (a fallback angle if that does not fit),
        then start a fresh look sequence. Same safety as every look move: the swept area of the 1.15 x 0.60 m body
        (rig) + big_turn_margin_m must be free in the LiDAR (_turn_clear), guard_move checks every scan while
        turning, the time limit holds, and nothing moves before 'y' in motion_confirm. Returns False if no turn
        fits (the caller then reports the unclear result as before)."""
        k = self.big_done + 1
        if self.odom_now is None:
            self.say(f"{total.status} after {len(self.looks)} looks - big turn {k}/{self.big_turns} not possible: "
                     f"no odometry pose", warn=True)
            return False
        # same side as the last big turn first: 90 + 90 + 90 deg sees all four sides of the room
        sides = (self.big_dir, -self.big_dir)
        d = goal = None
        for angle in [self.big_turn] + [a for a in self.big_fallback if 0 < a < self.big_turn]:
            d = next((s for s in sides if self._turn_clear(pts, s * angle, self.big_margin)), None)
            if d is not None:
                goal = angle
                break
        if d is None and allow_backoff:
            # too close to a wall for the spin (14 Dec runs: even 30 deg did not fit): drive straight away from it
            # until the spin fits - the shortest such drive whose path is free too - then look again and turn
            for dist in self.big_backoff:
                for s in (-1, 1):                    # backward first: the robot faced the wall
                    x0, x1 = (self.half_l, self.half_l + dist + GUARD_DRIVE_M)
                    if s < 0:
                        x0, x1 = -x1, -x0
                    moved = pts - np.array([s * dist, 0.0, 0.0])          # the scan seen from the new spot
                    if self._box_clear(pts, x0, x1) and any(self._turn_clear(moved, side * self.big_turn, self.big_margin)
                                                            for side in sides):
                        self.big_pending = total
                        self.say(f"{total.status} after {len(self.looks)} looks{self.phase_tag()} - big turn {k}/"
                                 f"{self.big_turns}: no room to turn here, first {dist:.2f} m "
                                 f"{'BACKWARD' if s < 0 else 'forward'} (then the turn room is checked again)", warn=True)
                        text = (f"BIG TURN {k}/{self.big_turns} preparation: drive {dist:.2f} m "
                                f"{'BACKWARD' if s < 0 else 'forward'} at {self.lin_speed:.2f} m/s to get room for a "
                                f"{math.degrees(self.big_turn):.0f} deg turn")
                        self._begin_move("drive", s, dist, 0.0, text)
                        self.move["prep"] = True
                        return True
        if d is None:
            self.say(f"{total.status} after {len(self.looks)} looks{self.phase_tag()} - big turn {k}/{self.big_turns} "
                     f"skipped: something is in the turning circle of the {2 * self.half_l:.2f} x "
                     f"{2 * self.half_w:.2f} m body for every angle down to "
                     f"{math.degrees(min([self.big_turn] + self.big_fallback)):.0f} deg"
                     + (" and no free straight drive of up to "
                        f"{max(self.big_backoff, default=0):.2f} m gives room" if allow_backoff else ""), warn=True)
            return False
        self.say(f"{total.status} after {len(self.looks)} looks{self.phase_tag()} ({total.reason}) - big turn "
                 f"{k}/{self.big_turns}: {math.degrees(goal):.0f} deg {'LEFT' if d > 0 else 'RIGHT'} to see another "
                 f"side of the room, then {1 + 2 * self.big_rounds} new looks", warn=True)
        self.publish_candidates(total)
        # fresh sequence after the turn: the looks so far are not combined with the new ones
        self.looks = []
        self.big_done, self.big_dir, self.phase_max = k, d, 1 + 2 * self.big_rounds
        text = (f"BIG TURN {k}/{self.big_turns}: turn {math.degrees(goal):.0f} deg {'LEFT' if d > 0 else 'RIGHT'} on the "
                f"spot (localization still unclear; then look 1 of {self.phase_max}). Whole body sweeps a circle of "
                f"~{math.hypot(self.half_l, self.half_w) + self.big_margin:.2f} m radius - check around the robot")
        self._begin_move("big turn", d, goal, self.big_margin, text)
        return True

    def _begin_move(self, kind, d, goal, margin, text):
        self.state = "MOVING"
        expected = goal / (self.lin_speed if kind == "drive" else self.ang_speed)
        # a big turn gets a tighter time limit: 3 x 90 deg of expected time would let a wrong odometry turn ~270 deg
        factor = self.big_time_factor if kind == "big turn" else self.time_factor
        now = time.monotonic()
        self.last_scan_t = now
        self.move = dict(kind=kind, dir=d, goal=goal, margin=margin, blocked=0, start=self.odom_now, last=self.odom_now, t_progress=now, text=text,
                         t_tick=now, t_active=0.0, limit=factor * expected + 2.0)
        self.req_pub.publish(String(data=text))
        self.say(f"{text} - waiting for 'y' in motion_confirm (robot terminal 8). LiDAR checks only what it sees "
                 f"(low things close to the robot can be missed): look before answering.", warn=True)

    def motion_tick(self):
        m = self.move
        if m is None:
            return
        now = time.monotonic()
        if self.odom_now is None or self.last_odom_t is None or now - self.last_odom_t > 1.0:
            self.cmd_pub.publish(Twist())       # no fresh odometry: hold
            return
        if now - self.last_scan_t > 0.5:
            self.cmd_pub.publish(Twist())       # no fresh LiDAR scan: cannot see obstacles - hold
            m["t_tick"] = now
            return
        d = compose(inverse(m["start"]), self.odom_now)
        done, goal = abs(d[0] if m["kind"] == "drive" else d[2]), m["goal"]
        step = compose(inverse(m["last"]), self.odom_now)
        moved = math.hypot(step[0], step[1]) > 0.005 or abs(step[2]) > math.radians(0.3)
        if moved:
            m["t_progress"], m["last"] = now, self.odom_now
        driving = now - self.last_confirmed < 0.3 or now - m["t_progress"] < 0.3
        if driving:
            m["t_active"] += now - m["t_tick"]
        m["t_tick"] = now
        if m["t_active"] > m["limit"]:
            unit = f"{done:.3f} m" if m["kind"] == "drive" else f"{math.degrees(done):.1f} deg"
            self.finish_move(f"{m['kind']} STOPPED by the time limit after {m['t_active']:.1f} s of driving (expected "
                             f"{m['limit'] - 2.0:.1f} s incl. margin) - the odometry measured only {unit}: check the "
                             f"odometry / IMU (gyro_frame) before trusting this look", warn=True)
            return
        if done >= goal - (0.005 if m["kind"] == "drive" else math.radians(0.3)):
            unit = f"{done:.3f} m" if m["kind"] == "drive" else f"{math.degrees(done):.1f} deg"
            self.finish_move(f"{m['kind']} done ({unit} by odometry)")
            return
        if now - m["t_progress"] > self.move_timeout:
            self.finish_move(f"{m['kind']} not done within {self.move_timeout:.0f} s (not approved, refused or "
                             f"blocked) - next look from here", warn=True)
            return
        t = Twist()
        if m["kind"] == "drive":
            t.linear.x = m["dir"] * self.lin_speed
        else:
            t.angular.z = m["dir"] * self.ang_speed
        self.cmd_pub.publish(t)

    def stop_move(self):
        if self.move is None:
            return
        self.move = None
        for _ in range(3):
            self.cmd_pub.publish(Twist())
        self.req_pub.publish(String(data=""))

    def finish_move(self, text, warn=False):
        prep = self.move is not None and self.move.get("prep", False)
        self.stop_move()
        self.say(text, warn=warn)
        if prep:
            self.restart("big turn preparation over - looking again to check the room for the turn ...")
            return
        self.restart(f"look {len(self.looks) + 1}/{self.phase_max}{self.phase_tag()} - keep the robot still, looking around ...")

    def combine(self):
        """Candidates of all looks, moved to the robot's last pose with the odometry between the looks, refined and
        scored against ALL looks at once (mean score). Decision as in GlobalLocalizer.localize."""
        t0 = time.monotonic()
        L, loc = self.looks, self.loc
        cur = L[-1]["odom"]
        rel = [compose(inverse(look["odom"]), cur) for look in L]   # motion from look i to the last look

        # 2026-12-13: the compass is checked again here. Before, each look searched only headings near its compass
        # hint, but the combined candidates were refined without it: between two desks a place turned ~90 deg
        # (85 deg, just inside the window around a 25 deg hint) drifted to 101 deg and was accepted - 5 m wrong.
        # Now a pose whose heading at ANY look is more than compass_tolerance_deg from that look's hint is invalid.
        tol = math.radians(self.compass_tol)

        def compass_ok(x, y, a):
            for look, d in zip(L, rel):
                p = look.get("prior")
                if p is not None:
                    yi = compose((x, y, a), inverse(d))[2]
                    if abs(math.atan2(math.sin(yi - p), math.cos(yi - p))) > tol:
                        return False
            return True

        def total(x, y, a, s):
            if not compass_ok(x, y, a):
                return -1.0
            sc = 0.0
            for look, d in zip(L, rel):
                ci = compose((x, y, a), inverse(d))                 # robot pose at look i
                sc += loc.score_pose(look["occ"], look["free"], ci[0], ci[1], ci[2], s)[0]
            return sc / len(L) - loc.scale_penalty * abs(s - 1.0)

        cands = []
        for look, d in zip(L, rel):
            for h in (look["R"].hypotheses or [])[:6]:
                c = compose((h.x, h.y, h.yaw), d)
                sc = total(c[0], c[1], c[2], h.scale)
                if sc > -1.0:
                    cands.append(Hypothesis(c[0], c[1], c[2], sc, h.scale))
        if not cands:
            return Result("NO_MATCH", hypotheses=[], reason="no candidate in any of the looks (that fits the compass)",
                          seconds=time.monotonic() - t0)
        cands.sort(key=lambda h: h.score, reverse=True)
        start = []                                                   # distinct starting points (0.3 m / 10 deg)
        for h in cands:
            if all(h.dist(o) > 0.3 or h.dyaw(o) > math.radians(10) for o in start):
                start.append(h)
        refined = []
        for h in start[:8]:                                          # coordinate descent, shrinking steps
            best = (h.score, h.x, h.y, h.yaw)
            step, astep = 0.10, math.radians(1.0)
            for _ in range(4):
                improved = True
                while improved:
                    improved = False
                    _, x0, y0, a0 = best
                    for dx, dy, da in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, astep),
                                       (0, 0, -astep)):
                        sc = total(x0 + dx, y0 + dy, a0 + da, h.scale)
                        if sc > best[0] + 1e-6:
                            best, improved = (sc, x0 + dx, y0 + dy, a0 + da), True
                step, astep = step / 2, astep / 2
            refined.append(Hypothesis(best[1], best[2], wrap1(best[3]), best[0], h.scale))
        refined.sort(key=lambda h: h.score, reverse=True)
        hyps = []
        for h in refined:
            if all(h.dist(o) > loc.nms_xy or h.dyaw(o) > loc.nms_yaw for o in hyps):
                hyps.append(h)
        best = hyps[0]
        rivals = [h for h in hyps[1:] if h.dist(best) > loc.ambig_xy or h.dyaw(best) > loc.ambig_yaw]
        rival = rivals[0] if rivals else None
        margin = best.score - (rival.score if rival else 0.0)
        dt = time.monotonic() - t0
        if best.score < loc.min_score:
            return Result("NO_MATCH", best, hyps, margin, rival, f"best combined score {best.score:.2f} < "
                          f"{loc.min_score:.2f}: the looks do not fit the sketch anywhere", dt)
        if margin < loc.min_margin:
            return self.furniture_tiebreak(Result("AMBIGUOUS", best, hyps, margin, rival,
                          f"2 places fit almost equally over all looks ({best.score:.3f} vs {rival.score:.3f}): "
                          f"({best.x:.1f}, {best.y:.1f}, {math.degrees(best.yaw):.0f} deg) and ({rival.x:.1f}, "
                          f"{rival.y:.1f}, {math.degrees(rival.yaw):.0f} deg)", dt), L, rel)
        return Result("LOCALIZED", best, hyps, margin, rival, "", dt)

    def furniture_tiebreak(self, R, looks, rel):
        """AMBIGUOUS on the walls -> score the tied places with the LOW LiDAR band (desk edges, cupboards) against
        every obstacle drawn in the sketch (inside a drawn desk block counts as a hit). Returns R unchanged, or a
        LOCALIZED Result if one place wins by furniture_margin. looks: dicts with 'low' (points of that look, robot
        frame); rel: motion from each look to the pose the hypotheses are given at."""
        if not getattr(self, "furn_on", False) or R.best is None or not R.hypotheses:
            return R
        loc = self.loc
        if getattr(self, "furn_field", None) is None or self.furn_field[0] is not loc:
            d = cv2.distanceTransform((~loc.occ).astype(np.uint8), cv2.DIST_L2, 5) * loc.res
            self.furn_field = (loc, np.exp(-0.5 * (d / self.furn_sigma) ** 2).astype(np.float32))
        F = self.furn_field[1]
        if sum(len(lk.get("low", ())) for lk in looks) < 50:
            return R

        def furn(h):
            v = []
            for lk, d in zip(looks, rel):
                pts = lk.get("low")
                if pts is None or len(pts) == 0:
                    continue
                x, y, a = compose((h.x, h.y, h.yaw), inverse(d))
                c, s = math.cos(a), math.sin(a)
                px, py = pts[:, 0] * h.scale, pts[:, 1] * h.scale
                v.append(loc._sample(F, x + c * px - s * py, y + s * px + c * py, loc.res))
            return float(np.concatenate(v).mean()) if v else 0.0

        tied = [h for h in R.hypotheses if h.score >= R.best.score - loc.min_margin][:6]   # places tied on the walls
        if len(tied) < 2:
            return R
        sc = sorted(((furn(h), h) for h in tied), key=lambda t: -t[0])
        top = sc[0]
        riv = [t for t in sc[1:] if t[1].dist(top[1]) > loc.ambig_xy or t[1].dyaw(top[1]) > loc.ambig_yaw]
        m = top[0] - (riv[0][0] if riv else 0.0)
        txt = ", ".join(f"({h.x:.1f}, {h.y:.1f}, {math.degrees(h.yaw):.0f} deg) {f:.2f}" for f, h in sc[:3])
        self.get_logger().info(f"furniture tie-break (LiDAR {self.furn_band[0]}-{self.furn_band[1]} m on the drawn "
                               f"desks / cupboards): {txt}; margin {m:.2f} (need {self.furn_margin:.2f})")
        if m < self.furn_margin or top[1].score < loc.min_score:
            return R
        hyps = [top[1]] + [h for h in R.hypotheses if h is not top[1]]
        return Result("LOCALIZED", top[1], hyps, R.margin, riv[0][1] if riv else None,
                      f"walls alone were AMBIGUOUS; the drawn desks / cupboards decided (furniture fit {top[0]:.2f} vs "
                      f"{riv[0][0] if riv else 0.0:.2f})", R.seconds)

    # ── outputs ─────────────────────────────────────────────────────────────
    def publish_pose(self, h, operator=False):
        m = PoseWithCovarianceStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y = float(h.x), float(h.y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(h.yaw / 2), math.cos(h.yaw / 2)
        # spread for the particle filter: tested error ~0.3 m / 1-2 deg; a bit wider so it can correct
        sxy, syaw = (0.5, math.radians(10)) if operator else (0.35, math.radians(5))
        m.pose.covariance[0] = m.pose.covariance[7] = sxy ** 2
        m.pose.covariance[35] = syaw ** 2
        self.pose_pub.publish(m)

    def publish_candidates(self, R, chosen=None):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for i, h in enumerate((R.hypotheses or [])[:6]):
            good = (R.status == "LOCALIZED" and i == 0) or chosen == i
            for kind in ("arrow", "text"):
                mk = Marker()
                mk.header.frame_id, mk.header.stamp = "map", stamp
                mk.ns, mk.id = f"global_{kind}", i
                mk.pose.position.x, mk.pose.position.y = float(h.x), float(h.y)
                mk.color.a = 1.0
                mk.color.r, mk.color.g, mk.color.b = (0.1, 0.9, 0.1) if good else (1.0, 0.55, 0.0)
                if kind == "arrow":
                    mk.type = Marker.ARROW
                    mk.pose.orientation.z, mk.pose.orientation.w = math.sin(h.yaw / 2), math.cos(h.yaw / 2)
                    mk.scale.x, mk.scale.y, mk.scale.z = 0.8, 0.15, 0.15
                else:
                    mk.type = Marker.TEXT_VIEW_FACING
                    mk.pose.position.z = 0.6
                    mk.pose.orientation.w = 1.0
                    mk.scale.z = 0.35
                    mk.text = f"[{i + 1}] {h.score:.2f}"
                ma.markers.append(mk)
        self.cand_pub.publish(ma)


def main():
    rclpy.init()
    node = StationaryLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
