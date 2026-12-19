#!/usr/bin/env python3
"""
Sketch-map particle filter: tracks the robot pose on the hand-drawn map (/map) with odometry and the
ML local occupancy grid (/fusion/local_grid). Continuous heading, no global search jumps.

  ros2 run robo_project sketch_pf_node --ros-args -p odom_topic:=/wheel_odom -p global_init:=true
  Start pose UNKNOWN (global_init:=true), global_mode:=stationary (default): the robot does NOT move - the
  stationary_localizer node looks around once, matches the view against the whole sketch and publishes
  /localization/global_pose; the filter starts there. Before that NO pose is published, so planner and path
  follower wait.
  global_mode:=drive (old): particles are spread over all free space of the sketch with random headings; drive
  the robot (joystick) - after >= conv_dist m the cloud converges to one pose ("LOCALIZED" in the log,
  /localization/status). Then the filter tracks as below.
  Start pose known (tests only): parameters init_x / init_y / init_yaw (all three; then global_init defaults to
  false), or "2D Pose Estimate" in RViz = /initialpose (also overrides a running global search).
  Without init_x / init_y / init_yaw the start pose is UNKNOWN (global_init defaults to true): there is no built-in
  start position.

  Never an old pose: /localization/global_pose is latched, so a filter that is (re)started later receives the
  stationary localizer's LAST result - possibly from minutes ago, before the robot drove away. A global pose
  stamped before this filter started is therefore NOT used: it is only logged as a reference, the localizer is
  asked to look again (/localization/relocalize - keep the robot still) and the filter starts from that new
  result (the log says how far it is from the old one). Until then no pose is published.

Inputs
  /map                 runner_node's map (0.02 m/cell, origin and size from msg.info, ROS row order)
  odom_topic           wheel odometry (default /wheel_odom; simulation: sim/tools/wheel_odom_sim.py)
  /fusion/local_grid   ML 64 x 64 grid in base_footprint (0 = free ... 100 = occupied)
  /initialpose         (re)start the filter at a pose (RViz "2D Pose Estimate")
Outputs
  /localization/odom   nav_msgs/Odometry in "map": the pose for runner / planner / ML node, published for
                       EVERY odometry message (PF correction x odometry, odometry timestamp) - remap their
                       /odom to this topic, no code change:  --ros-args -r /odom:=/localization/odom
  /localization/pose   PoseWithCovarianceStamped (estimate + spread), /localization/particles PoseArray

Measurement model: the sketch can be ~1 m off and has no furniture, so occupancy is compared with a
BLURRED sketch (sigma_m) - an ML obstacle close to a drawn wall scores well, free ML space on a drawn
wall scores badly - and the per-cell evidence is tempered (cells of one grid are strongly correlated).
The filter only updates after the robot moved (min_trans / min_rot), like AMCL.

Defaults are for wheels + IMU odometry (robot_localization EKF, ~1% turn error): motion noise 5% / 3%, sketch
weight 5, heading hardly corrected from the sketch. Tested over 12 seeded replays: no divergence (larger
motion noise let the sketch drag the filter off in 2 of 4 runs). Wheel odometry ONLY (tracks over-report
turns): -p noise_trans_per_m:=0.08 -p noise_rot_per_rad:=0.10 -p corr_rot_per_rad:=0.15 -p corr_rot_per_m:=0.05
(heading errors then reach ~25 deg - an IMU is needed for safe autonomous driving).
"""
import math
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformListener


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """2D pose a (x, y, yaw) then b in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


def limit_step(corr, target, odom, max_t, max_r):
    """New map<-odom correction: the ROBOT's corrected pose (corr x odom) moves towards target x odom by at
    most max_t (m) and max_r (rad) - the published pose never jumps (obstacles mapped just before a
    correction stay consistent). Done on the robot pose, so a heading change does not swing it around."""
    cur, tgt = compose(corr, odom), compose(target, odom)
    dx, dy = tgt[0] - cur[0], tgt[1] - cur[1]
    d = math.hypot(dx, dy)
    k = 1.0 if d <= max_t else max_t / d
    dr = math.atan2(math.sin(tgt[2] - cur[2]), math.cos(tgt[2] - cur[2]))
    dr = max(-max_r, min(max_r, dr))
    new = (cur[0] + k * dx, cur[1] + k * dy, wrap(cur[2] + dr))
    return compose(new, inverse(odom))


class PFCore:
    """The particle filter without ROS (used by the node and by sim/tools/pf_replay.py)."""

    def __init__(self, n=600, sigma_m=0.40, p_floor=0.10, effective_cells=5.0, noise=(0.05, 0.03, 0.05, 0.02),
                 init_xy_std=0.20, init_yaw_std=0.10, seed=0, robot_radius=0.30):
        self.n, self.sigma_m, self.p_floor, self.eff_obs = n, sigma_m, p_floor, effective_cells
        self.a_tt, self.a_rr, self.a_rt, self.a_tr = noise
        self.init_xy_std, self.init_yaw_std = init_xy_std, init_yaw_std
        self.robot_radius = robot_radius
        self.free_xy = None
        self.fit = 0.0
        self.rng = np.random.default_rng(seed)
        self.logp = self.log1mp = None
        self.origin = self.res = self.shape = None
        self.parts = self.w = None
        self.neff = float(n)

    def set_map(self, occ, origin_xy, res):
        """occ: H x W bool/0-1 occupied in ROS row order (row 0 = min y)."""
        s = self.sigma_m / res
        k = int(2 * round(3 * s) + 1)
        p_occ = cv2.GaussianBlur(np.asarray(occ, np.float32), (k, k), s)
        p_occ = np.clip(p_occ, self.p_floor, 1.0 - self.p_floor)
        self.logp, self.log1mp = np.log(p_occ).astype(np.float32), np.log(1 - p_occ).astype(np.float32)
        self.origin, self.res, self.shape = (float(origin_xy[0]), float(origin_xy[1])), float(res), p_occ.shape
        # free space where the robot body fits (for the global start): drawn free cells, eroded by robot_radius
        r = max(1, int(round(self.robot_radius / res)))
        free = cv2.erode((~np.asarray(occ, bool)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                                            (2 * r + 1, 2 * r + 1)))
        rows, cols = np.nonzero(free)
        self.free_xy = np.column_stack([self.origin[0] + (cols + 0.5) * res, self.origin[1] + (rows + 0.5) * res])

    def reset(self, pose, xy_std=None, yaw_std=None):
        xy_std = self.init_xy_std if xy_std is None else xy_std
        yaw_std = self.init_yaw_std if yaw_std is None else yaw_std
        self.parts = np.column_stack([
            self.rng.normal(pose[0], xy_std, self.n),
            self.rng.normal(pose[1], xy_std, self.n),
            wrap(self.rng.normal(pose[2], yaw_std, self.n))])
        self.w = np.full(self.n, 1.0 / self.n)

    def reset_global(self, n_global):
        """Unknown start: n_global particles spread uniformly over the free space of the sketch, random heading."""
        i = self.rng.integers(0, len(self.free_xy), n_global)
        jit = self.rng.uniform(-0.5, 0.5, (n_global, 2)) * self.res
        self.parts = np.column_stack([self.free_xy[i] + jit, self.rng.uniform(-np.pi, np.pi, n_global)])
        self.w = np.full(n_global, 1.0 / n_global)
        self.neff = float(n_global)

    def shrink(self, n):
        """Resample down to n particles (after the global start has converged)."""
        pos = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), pos), len(self.w) - 1)
        self.parts = self.parts[idx].copy()
        self.w = np.full(n, 1.0 / n)
        self.neff = float(n)

    def yaw_spread(self):
        """Circular standard deviation of the heading (rad)."""
        c = float(np.sum(self.w * np.cos(self.parts[:, 2])))
        s = float(np.sum(self.w * np.sin(self.parts[:, 2])))
        r = min(1.0, max(1e-9, math.hypot(c, s)))
        return math.sqrt(-2.0 * math.log(r))

    def predict(self, o0, o1):
        d = compose(inverse(o0), o1)                       # body-frame motion from odometry
        trans, rot = math.hypot(d[0], d[1]), abs(d[2])
        n = len(self.parts)
        st = self.a_tt * trans + self.a_tr * rot + 0.005
        sr = self.a_rr * rot + self.a_rt * trans + 0.005
        dx = d[0] + self.rng.normal(0, st, n)
        dy = d[1] + self.rng.normal(0, st, n)
        dth = d[2] + self.rng.normal(0, sr, n)
        c, s = np.cos(self.parts[:, 2]), np.sin(self.parts[:, 2])
        self.parts[:, 0] += c * dx - s * dy
        self.parts[:, 1] += s * dx + c * dy
        self.parts[:, 2] = wrap(self.parts[:, 2] + dth)

    def update(self, fx, ly, is_occ):
        """Observed cells in the robot frame (forward, left) and their state (True = occupied)."""
        ll = np.concatenate([self._loglik(self.parts[i:i + 2000], fx, ly, is_occ)
                             for i in range(0, len(self.parts), 2000)])   # chunks: global start has many particles
        # fit: how well the observed cells match the sketch at the best hypotheses (mean log-likelihood per cell,
        # weighted by the prior weights) - low for a wrong pose even when the cloud is tight
        self.fit = float(np.sum(self.w * ll) / len(fx))
        lw = np.log(self.w + 1e-300) + (self.eff_obs / len(fx)) * ll
        lw -= lw.max()
        w = np.exp(lw)
        self.w = w / w.sum()
        self.neff = 1.0 / np.sum(self.w ** 2)
        n = len(self.parts)
        if self.neff < 0.5 * n:
            pos = (self.rng.random() + np.arange(n)) / n
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), pos), n - 1)
            self.parts = self.parts[idx].copy()
            self.w = np.full(n, 1.0 / n)

    def _loglik(self, P, fx, ly, is_occ):
        c, s = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
        wx = P[:, 0:1] + c * fx[None] - s * ly[None]
        wy = P[:, 1:2] + s * fx[None] + c * ly[None]
        col = np.floor((wx - self.origin[0]) / self.res).astype(np.int32)
        row = np.floor((wy - self.origin[1]) / self.res).astype(np.int32)
        h, w = self.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        row, col = np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)
        ll = np.where(is_occ[None], self.logp[row, col], self.log1mp[row, col])
        return np.where(inside, ll, math.log(0.5)).sum(axis=1)

    def estimate(self):
        w = self.w
        x, y = float(np.sum(w * self.parts[:, 0])), float(np.sum(w * self.parts[:, 1]))
        yaw = math.atan2(float(np.sum(w * np.sin(self.parts[:, 2]))), float(np.sum(w * np.cos(self.parts[:, 2]))))
        return (x, y, yaw)

    def spread(self):
        return float(np.sqrt(max(np.cov(self.parts[:, 0], aweights=self.w), np.cov(self.parts[:, 1], aweights=self.w))))


def grid_cells(msg_info, data, stride=2, occ_min=65, free_max=35):
    """ML OccupancyGrid (base_footprint) -> observed cells (forward, left, occupied?)."""
    g = np.asarray(data, np.int16).reshape(msg_info.height, msg_info.width)[::stride, ::stride]
    iy, ix = np.mgrid[0:msg_info.height:stride, 0:msg_info.width:stride]
    fx = msg_info.origin.position.x + (ix + 0.5) * msg_info.resolution
    ly = msg_info.origin.position.y + (iy + 0.5) * msg_info.resolution
    occ_c, free_c = g >= occ_min, (g >= 0) & (g <= free_max)
    sel = occ_c | free_c
    return fx[sel], ly[sel], occ_c[sel]


class SketchPF(Node):
    def __init__(self):
        super().__init__("sketch_pf")
        p = self.declare_parameter
        self.n = int(p("particles", 600).value)
        self.odom_topic = str(p("odom_topic", "/wheel_odom").value)
        # no built-in start position: a known start pose only if init_x, init_y AND init_yaw are given (tests)
        self.init = (float(p("init_x", math.nan).value), float(p("init_y", math.nan).value),
                     float(p("init_yaw", math.nan).value))
        known_start = all(math.isfinite(v) for v in self.init)
        self.global_init = bool(p("global_init", not known_start).value)
        if not self.global_init and not known_start:
            raise ValueError("global_init:=false needs a start pose: init_x, init_y and init_yaw")
        # a latched global pose older than this filter is never used (see the module docstring)
        self.t_start = self.get_clock().now().nanoseconds * 1e-9
        self.reference = None                                        # (pose, age s) of an ignored old global pose
        self.reloc_wanted = False                                    # ask the stationary localizer to look again
        self.reloc_sent = None                                       # wall time of the last request
        self.global_mode = str(p("global_mode", "stationary").value)   # stationary | drive
        if self.global_mode not in ("stationary", "drive"):
            raise ValueError("global_mode must be 'stationary' or 'drive'")
        self.pending_global = None                                   # global pose waiting for odometry
        self.n_global = int(p("global_particles", 20000).value)
        self.conv_xy = float(p("conv_xy", 0.35).value)              # m: cloud spread to accept the global result
        self.conv_yaw = math.radians(float(p("conv_yaw_deg", 12.0).value))
        self.conv_dist = float(p("conv_dist", 1.0).value)           # m driven before accepting it
        self.searching = False
        self.travelled = 0.0
        self.init_xy_std = float(p("init_xy_std", 0.20).value)
        self.init_yaw_std = float(p("init_yaw_std", 0.10).value)
        self.stride = int(p("cell_stride", 2).value)
        self.min_trans = float(p("min_trans", 0.05).value)
        self.min_rot = float(p("min_rot", 0.05).value)
        # Corrections are blended in proportionally to the motion since the last update (no jumps, and never
        # faster than the ML obstacle map can follow): at most corr_per_m x distance + corr_per_rad x turn (m),
        # and corr_rot_per_rad x turn + corr_rot_per_m x distance (rad).
        self.k_t = float(p("corr_per_m", 0.10).value)
        self.k_tr = float(p("corr_per_rad", 0.05).value)
        self.k_r = float(p("corr_rot_per_rad", 0.02).value)
        self.k_rt = float(p("corr_rot_per_m", 0.005).value)
        self.core = PFCore(
            n=self.n,
            sigma_m=float(p("sigma_m", 0.40).value),                # sketch inaccuracy (blur)
            p_floor=float(p("p_floor", 0.10).value),                # robustness: never trust one cell fully
            effective_cells=float(p("effective_cells", 5.0).value),  # tempering of correlated cells
            noise=(float(p("noise_trans_per_m", 0.05).value), float(p("noise_rot_per_rad", 0.03).value),
                   float(p("noise_rot_per_m", 0.05).value), float(p("noise_trans_per_rad", 0.02).value)),
            init_xy_std=self.init_xy_std, init_yaw_std=self.init_yaw_std)
        self.info = None
        self.started = False
        self.odom_buf = deque(maxlen=400)                           # (t, (x, y, yaw))
        self.last_update_odom = None                                # odom pose of the last PF update
        self.corr = None                                            # map <- odom correction
        self.n_updates = 0

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, 10)
        self.create_subscription(Odometry, self.odom_topic, self.on_odom, 50)
        self.create_subscription(OccupancyGrid, "/fusion/local_grid", self.on_grid, 5)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initialpose, 5)
        self.create_subscription(PoseWithCovarianceStamped, "/localization/global_pose", self.on_global_pose, latched)
        self.odom_pub = self.create_publisher(Odometry, "/localization/odom", 20)
        # map -> odom TF, so RViz (fixed frame map) draws the robot model where the filter says it stands. On the
        # real robot odom -> base_footprint comes from the Roboteq (starts at 0,0 wherever it was switched on);
        # without this transform RViz shows the raw odometry pose, not the pose on the sketch.
        self.publish_tf = bool(p("publish_tf", True).value)
        self.odom_frame = str(p("odom_frame", "odom").value)
        self.base_frame = str(p("base_frame", "base_footprint").value)
        if self.publish_tf:
            self.tf_buf = Buffer()
            self.tf_listener = TransformListener(self.tf_buf, self)
            self.tf_pub = TransformBroadcaster(self)
            self.tf_warned = False
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/localization/pose", 5)
        self.parts_pub = self.create_publisher(PoseArray, "/localization/particles", 2)
        self.status_pub = self.create_publisher(String, "/localization/status", 2)
        self.reloc_pub = self.create_publisher(Empty, "/localization/relocalize", 2)
        self.create_timer(0.5, self.publish_particles)
        self.create_timer(1.0, self.request_relocalize)
        start = (("UNKNOWN - waiting for the stationary localizer (/localization/global_pose), robot stays still"
                  if self.global_mode == "stationary" else
                  "UNKNOWN - global localization: drive the robot a few metres") if self.global_init else
                 f"({self.init[0]:.2f}, {self.init[1]:.2f}, {math.degrees(self.init[2]):.0f} deg)")
        self.get_logger().info(f"Sketch PF: {self.n} particles, odometry {self.odom_topic}, start {start}. "
                               f"Waiting for /map ...")

    # ── map ────────────────────────────────────────────────────────────────
    def on_map(self, msg: OccupancyGrid):
        if self.info is not None:
            return
        h, w = msg.info.height, msg.info.width
        occ = np.asarray(msg.data, np.int16).reshape(h, w) != 0
        self.core.set_map(occ, (msg.info.origin.position.x, msg.info.origin.position.y), msg.info.resolution)
        self.info = msg.info
        self.get_logger().info(f"Map {w}x{h} @ {msg.info.resolution} m, origin ({msg.info.origin.position.x:.2f}, "
                               f"{msg.info.origin.position.y:.2f}); sketch blurred with sigma {self.core.sigma_m} m")
        if self.global_init and not self.started and self.global_mode == "stationary":
            text = "waiting for the stationary localizer (/localization/global_pose) - no pose published yet"
            self.get_logger().info(text)
            self.status_pub.publish(String(data=text))
        elif self.global_init and not self.started:
            self.core.reset_global(self.n_global)
            self.searching, self.travelled, self.last_update_odom = True, 0.0, None
            self.get_logger().warn(f"Start pose unknown: {self.n_global} particles over the whole sketch "
                                   f"({len(self.core.free_xy)} free cells). Drive the robot a few metres "
                                   f"(joystick, L1) until LOCALIZED - nothing moves autonomously before that.")

    # ── odometry ───────────────────────────────────────────────────────────
    def on_odom(self, msg: Odometry):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        o = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        self.odom_buf.append((t, o))
        if self.pending_global is not None and self.info is not None:
            self.start_from_global(*self.pending_global)
        if self.searching or (self.global_init and not self.started):
            return                                   # start pose unknown: no pose until localized
        if not self.started:
            self.reset(self.init, o)
        est = compose(self.corr, o)
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "map"
        out.child_frame_id = "base_footprint"
        out.pose.pose.position.x, out.pose.pose.position.y = est[0], est[1]
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(est[2] / 2), math.cos(est[2] / 2)
        out.twist = msg.twist
        self.odom_pub.publish(out)
        if self.publish_tf:
            self.send_map_odom(est, msg.header.stamp)

    def send_map_odom(self, est, stamp):
        """map -> odom = (robot pose on the map) * inverse(odom -> base_footprint from TF). Uses the TF odometry,
        not the filter's input odometry, so it is right even when the two differ (e.g. EKF vs Roboteq wheels)."""
        try:
            tf = self.tf_buf.lookup_transform(self.odom_frame, self.base_frame, Time())
        except Exception as e:                       # noqa: BLE001 - no odometry TF yet
            if not self.tf_warned:
                self.get_logger().warn(f"no TF {self.odom_frame} -> {self.base_frame} yet ({e}); "
                                       f"map -> odom not published until it appears")
                self.tf_warned = True
            return
        tr = tf.transform
        ob = (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
        mo = compose(est, inverse(ob))
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "map"
        t.child_frame_id = self.odom_frame
        t.transform.translation.x, t.transform.translation.y = mo[0], mo[1]
        t.transform.rotation.z, t.transform.rotation.w = math.sin(mo[2] / 2), math.cos(mo[2] / 2)
        self.tf_pub.sendTransform(t)

    def odom_at(self, t):
        if not self.odom_buf:
            return None
        best = min(self.odom_buf, key=lambda e: abs(e[0] - t))
        return best[1] if abs(best[0] - t) < 0.15 else None

    # ── filter ─────────────────────────────────────────────────────────────
    def reset(self, pose, odom):
        if len(self.core.parts if self.core.parts is not None else []) != self.n:
            self.core.parts = None
        self.core.reset(pose)
        self.searching = False
        self.started = True
        self.last_update_odom = odom
        self.corr = compose(pose, inverse(odom))
        self.get_logger().info(f"PF started at ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)")

    def on_global_pose(self, msg: PoseWithCovarianceStamped):
        """Result of the stationary localizer: start (or restart) the filter there. The robot stood still while
        it looked; any motion since the message's time is added from the odometry."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = msg.pose.pose
        pose = (q.position.x, q.position.y, yaw_of(q.orientation))
        if t < self.t_start:
            # the localizer's LAST (latched) result, from before this filter started: the robot may have driven
            # since. Keep it only as a reference and ask for a new look.
            age = self.get_clock().now().nanoseconds * 1e-9 - t
            self.reference = (pose, age)
            self.reloc_wanted, self.reloc_sent = True, None
            text = (f"old global pose ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg) from "
                    f"{age:.0f} s ago, before this filter started - NOT used (only a reference). Asking the "
                    f"stationary localizer to look again: keep the robot still. No pose until then.")
            self.get_logger().warn(text)
            self.status_pub.publish(String(data=text))
            return
        c = msg.pose.covariance
        stds = (math.sqrt(max(c[0], c[7], 0.01)), math.sqrt(max(c[35], math.radians(2) ** 2)))
        self.reloc_wanted = False
        self.pending_global = (pose, t, stds)
        if self.odom_buf and self.info is not None:
            self.start_from_global(pose, t, stds)

    def start_from_global(self, pose, t, stds):
        self.pending_global = None
        latest = self.odom_buf[-1][1]
        at = self.odom_at(t)
        if at is not None:       # motion between the look and now (normally none)
            pose = compose(pose, compose(inverse(at), latest))
        if len(self.core.parts if self.core.parts is not None else []) != self.n:
            self.core.parts = None
        self.core.reset(pose, xy_std=stds[0], yaw_std=stds[1])
        self.searching, self.started = False, True
        self.last_update_odom = latest
        self.corr = compose(pose, inverse(latest))
        text = (f"LOCALIZED (stationary global localization) at ({pose[0]:.2f}, {pose[1]:.2f}, "
                f"{math.degrees(pose[2]):.0f} deg), spread {stds[0]:.2f} m / {math.degrees(stds[1]):.0f} deg - "
                f"pose published on /localization/odom")
        if self.reference is not None:
            (rx, ry, ryaw), _ = self.reference
            dyaw = math.degrees(abs(math.atan2(math.sin(pose[2] - ryaw), math.cos(pose[2] - ryaw))))
            text += (f" (new look; the old pose ({rx:.2f}, {ry:.2f}, {math.degrees(ryaw):.0f} deg) was "
                     f"{math.hypot(pose[0] - rx, pose[1] - ry):.2f} m / {dyaw:.0f} deg away)")
            self.reference = None
        self.get_logger().warn(text)
        self.status_pub.publish(String(data=text))

    def request_relocalize(self):
        """After an old global pose was refused: ask the stationary localizer for a new look, once it is listening;
        again every 30 s while no new result arrives (it restarts its look when the robot moves)."""
        if not self.reloc_wanted:
            return
        now = time.monotonic()
        if self.reloc_sent is not None and now - self.reloc_sent < 30.0:
            return
        if self.reloc_pub.get_subscription_count() == 0:
            if self.reloc_sent is None:
                self.get_logger().warn("no stationary localizer listening on /localization/relocalize - "
                                       "start it (no pose is published before a new look)", throttle_duration_sec=10.0)
            return
        self.reloc_pub.publish(Empty())
        self.reloc_sent = now
        self.get_logger().info("asked the stationary localizer for a new look (/localization/relocalize)")

    def on_initialpose(self, msg: PoseWithCovarianceStamped):
        if not self.odom_buf:
            return
        q = msg.pose.pose
        self.reset((q.position.x, q.position.y, yaw_of(q.orientation)), self.odom_buf[-1][1])

    def on_grid(self, msg: OccupancyGrid):
        if self.searching:
            self.search_step(msg)
            return
        if self.info is None or not self.started:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        o = self.odom_at(t)
        if o is None:
            return
        d = compose(inverse(self.last_update_odom), o)
        if math.hypot(d[0], d[1]) < self.min_trans and abs(d[2]) < self.min_rot:
            return
        fx, ly, is_occ = grid_cells(msg.info, msg.data, self.stride)
        if len(fx) < 20:
            return
        self.core.predict(self.last_update_odom, o)
        self.last_update_odom = o
        self.core.update(fx, ly, is_occ)
        est = self.core.estimate()
        dist, turn = math.hypot(d[0], d[1]), abs(d[2])
        self.corr = limit_step(self.corr, compose(est, inverse(o)), o,
                               self.k_t * dist + self.k_tr * turn + 0.001,
                               self.k_r * turn + self.k_rt * dist + math.radians(0.05))
        self.n_updates += 1
        self.publish_pose(msg.header.stamp, est)
        if self.n_updates % 20 == 0:
            self.get_logger().info(f"PF update {self.n_updates}: ({est[0]:.2f}, {est[1]:.2f}, "
                                   f"{math.degrees(est[2]):.0f} deg), spread {self.core.spread():.2f} m, "
                                   f"Neff {self.core.neff:.0f}")

    def search_step(self, msg: OccupancyGrid):
        """Global localization: update the spread-out cloud (first grid at once, then after each motion) until it
        has converged to one pose after >= conv_dist m of driving; then track from there."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        o = self.odom_at(t)
        if o is None:
            return
        if self.last_update_odom is not None:
            d = compose(inverse(self.last_update_odom), o)
            if math.hypot(d[0], d[1]) < self.min_trans and abs(d[2]) < self.min_rot:
                return
        fx, ly, is_occ = grid_cells(msg.info, msg.data, self.stride)
        if len(fx) < 20:
            return
        if self.last_update_odom is not None:
            self.core.predict(self.last_update_odom, o)
            self.travelled += math.hypot(d[0], d[1])
        self.last_update_odom = o
        self.core.update(fx, ly, is_occ)
        spread, yaw_sp = self.core.spread(), self.core.yaw_spread()
        text = (f"searching: cloud {spread:.2f} m / {math.degrees(yaw_sp):.0f} deg wide, driven {self.travelled:.1f} m "
                f"(need < {self.conv_xy:.2f} m, < {math.degrees(self.conv_yaw):.0f} deg, >= {self.conv_dist:.1f} m)")
        if spread < self.conv_xy and yaw_sp < self.conv_yaw and self.travelled >= self.conv_dist:
            self.core.shrink(self.n)
            est = self.core.estimate()
            self.corr = compose(est, inverse(o))
            self.searching, self.started = False, True
            text = f"LOCALIZED at ({est[0]:.2f}, {est[1]:.2f}, {math.degrees(est[2]):.0f} deg) after {self.travelled:.1f} m"
            self.get_logger().warn(text + " - pose published on /localization/odom, autonomy can start.")
            self.publish_pose(msg.header.stamp, est)
        elif self.n_updates % 5 == 0:
            self.get_logger().info(text)
        self.n_updates += 1
        self.status_pub.publish(String(data=text))

    # ── outputs ────────────────────────────────────────────────────────────
    def publish_pose(self, stamp, est):
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y = est[0], est[1]
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(est[2] / 2), math.cos(est[2] / 2)
        cov = np.cov(self.core.parts[:, :2].T, aweights=self.core.w)
        m.pose.covariance[0], m.pose.covariance[1] = cov[0, 0], cov[0, 1]
        m.pose.covariance[6], m.pose.covariance[7] = cov[1, 0], cov[1, 1]
        m.pose.covariance[35] = float(np.cov(self.core.parts[:, 2], aweights=self.core.w))
        self.pose_pub.publish(m)

    def publish_particles(self):
        if not (self.started or self.searching):
            return
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = "map"
        for x, y, th in self.core.parts[::max(1, len(self.core.parts) // (1000 if self.searching else 200))]:
            q = Pose()
            q.position.x, q.position.y = float(x), float(y)
            q.orientation.z, q.orientation.w = math.sin(th / 2), math.cos(th / 2)
            pa.poses.append(q)
        self.parts_pub.publish(pa)


def main():
    rclpy.init()
    node = SketchPF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
