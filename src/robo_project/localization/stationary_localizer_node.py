#!/usr/bin/env python3
"""
Stationary global localization: the robot finds WHERE it is on the hand-drawn map WITHOUT moving and without a
typed start pose. It stands still, looks around once (360 deg LiDAR, optionally the ML local grid of the 4
cameras and a compass), matches that view against the whole sketch (localization/global_localizer.py) and hands
the result to the particle filter (sketch_pf_node), which then tracks the robot while it drives.

  ros2 run robo_project stationary_localizer --ros-args -p odom_topic:=/wheel_odom [-p compass_topic:=/bno055/imu]

Safety: this node never moves the robot. It only publishes a pose when the match is clearly unique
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
"""
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import Empty, Int32, String
from visualization_msgs.msg import Marker, MarkerArray

from robo_project.common.rig import drop_self_hits, lidar_to_base, load_rig
from robo_project.localization.global_localizer import GlobalLocalizer, grid_observation, lidar_observation


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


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
        self.band = tuple(p("wall_band", [0.3, 2.0]).value)          # m: heights counted as walls
        self.max_range = float(p("max_range", 15.0).value)
        self.loc_kw = dict(
            sigma_occ=float(p("sigma_occ", 0.35).value),               # m: how far the drawing may be off
            min_score=float(p("min_score", 0.65).value),
            min_margin=float(p("min_margin", 0.06).value),
            scales=tuple(p("scales", [0.96, 1.0, 1.04]).value),
            yaw_step_deg=float(p("yaw_step_deg", 2.0).value))
        self.rig = load_rig(str(p("rig", "").value))
        lid = self.rig["lidar"]
        self.lidar_xy = (float(lid.get("x", 0.0)), float(lid.get("y", 0.0)))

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
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/localization/global_pose", latched)
        self.status_pub = self.create_publisher(String, "/localization/global_status", latched)
        self.cand_pub = self.create_publisher(MarkerArray, "/localization/global_candidates", latched)
        self.create_timer(0.2, self.tick)
        self.say(f"waiting for /map ... (LiDAR {self.lidar_topic if self.use_lidar else 'off'}, ML grid "
                 f"{'on' if self.use_ml else 'off'}, compass {self.compass_topic or 'off'}). This node never moves "
                 f"the robot.")

    # ── helpers ─────────────────────────────────────────────────────────────
    def say(self, text, warn=False):
        # two call sites: rclpy does not allow one log statement to change its severity
        if warn:
            self.get_logger().warn(text)
        else:
            self.get_logger().info(text)
        self.status_pub.publish(String(data=f"{self.state}: {text}"))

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
        if self.state != "COLLECTING" or self.moving:
            return
        pts = read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        if msg.header.frame_id not in ("", "base_footprint"):
            pts = lidar_to_base(pts, self.rig)
            if not self.warned_frame:
                self.get_logger().info(f"{self.lidar_topic} in frame '{msg.header.frame_id}': moved to base_footprint "
                                       f"with the rig LiDAR mounting")
                self.warned_frame = True
        self.clouds.append(drop_self_hits(pts, self.rig))

    def on_grid(self, msg: OccupancyGrid):
        if self.state != "COLLECTING" or self.moving:
            return
        g = np.asarray(msg.data, np.int16).reshape(msg.info.height, msg.info.width)
        self.grids.append((g, (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution))

    def on_odom(self, msg: Odometry):
        o = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        self.last_odom_t = time.monotonic()
        tw = msg.twist.twist
        moving = abs(tw.linear.x) > 0.02 or abs(tw.linear.y) > 0.02 or abs(tw.angular.z) > 0.02
        if self.odom_ref is not None:
            d = math.hypot(o[0] - self.odom_ref[0], o[1] - self.odom_ref[1])
            da = abs(math.atan2(math.sin(o[2] - self.odom_ref[2]), math.cos(o[2] - self.odom_ref[2])))
            moving = moving or d > 0.02 or da > math.radians(1.0)
        elif self.state == "COLLECTING":
            self.odom_ref = o
        if moving and self.state == "COLLECTING" and (self.clouds or self.grids):
            self.restart("robot moved while looking - starting again (keep it still)")
        self.moving = moving

    def on_compass(self, msg: Imu):
        self.compass = (time.monotonic(), yaw_of(msg.orientation))

    def on_relocalize(self, _msg):
        self.result = None
        self.restart("relocalize requested - keep the robot still, looking around ...")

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
        R = self.loc.localize(occ, free, yaw_prior=prior, yaw_tol_deg=self.compass_tol)
        self.result = R
        self.publish_candidates(R)
        b = R.best
        head = (f"{n_scans} scans, {len(occ)} wall / {len(free)} free points, {R.seconds:.1f} s"
                + (f", compass hint {math.degrees(prior):.0f} deg" if prior is not None else ""))
        if R.status == "LOCALIZED":
            self.state = "LOCALIZED"
            self.publish_pose(b)
            self.say(f"LOCALIZED at ({b.x:.2f}, {b.y:.2f}, {math.degrees(b.yaw):.0f} deg), score {b.score:.2f}, "
                     f"margin {R.margin:.2f} to the next place, scale {b.scale:.2f} ({head}) - pose sent to the "
                     f"particle filter")
            if self.compass is not None and prior is None:
                off = math.degrees(math.atan2(math.sin(b.yaw - self.compass[1]), math.cos(b.yaw - self.compass[1])))
                self.get_logger().info(f"compass calibration: compass_offset_deg := {off:.1f}")
            if abs(b.scale - 1.0) > 0.03:
                self.get_logger().warn(f"the view fits best with the sketch scaled by {b.scale:.2f}: the sketch size "
                                       f"in config/sketches/ may be off by {100 * (1 / b.scale - 1):+.0f} %")
            return
        lines = "; ".join(f"[{i + 1}] ({h.x:.1f}, {h.y:.1f}, {math.degrees(h.yaw):.0f} deg) {h.score:.2f}"
                          for i, h in enumerate((R.hypotheses or [])[:4]))
        self.state = "COLLECTING"
        self.say(f"{R.status}: {R.reason} ({head}). Candidates: {lines}. NOT moving. Options: compass hint, "
                 f"pick one (ros2 topic pub --once /localization/select_candidate std_msgs/msg/Int32 \"{{data: 1}}\"), "
                 f"2D Pose Estimate in RViz, or add asymmetric features to the sketch. Retrying in {self.retry_s:.0f} s.",
                 warn=True)
        self.next_try = time.monotonic() + self.retry_s
        self.clouds, self.grids, self.collect_start, self.odom_ref = [], [], None, None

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
