#!/usr/bin/python3
"""
Localization check with a KNOWN start pose: you choose where the robot stands and where it should go, then this
script checks node by node that the pipeline works (LiDAR -> ML local grid -> stationary localizer -> particle
filter -> RViz TF -> planner) and how far the localization is from where the robot really is.

The robot itself is never told the start pose: only the simulator (spawn) and this script (for comparing) know it.

Simulation, RViz first (recommended)
  ./run_sim_all.sh pick
      opens only the map + RViz. Choose the spawn with "2D Pose Estimate" (click = position, drag = heading) and
      the goal with "2D Goal Pose" - or type them in the 0_pick tab. Only then the simulator (robot spawned
      there), ML, localization and planner start, and this script checks them against your spawn.
Simulation, map window instead of RViz
  /usr/bin/python3 src/robo_project/sim/tools/loc_check.py pick --launch
      click on the map: 1) robot position, 2) a point the robot faces, 3) goal. Starts run_sim_all.sh with that
      spawn and goal, then runs the check. Truth = Habitat's pose (/odom).
  START="-4.1 4.9 0" GOAL="0 0" ./run_sim_all.sh ;  /usr/bin/python3 src/robo_project/sim/tools/loc_check.py check --sim
      the same with typed numbers (x y in m, yaw in rad).

Real robot (robot placed by hand at a spot you know on the map, pipeline started with autonomy.launch.py)
  /usr/bin/python3 src/robo_project/sim/tools/loc_check.py pick --real          # click where it stands + goal
  /usr/bin/python3 src/robo_project/sim/tools/loc_check.py check --true X Y YAW [--goal GX GY]

Options of check: --goal GX GY (sent on /goal_pose once localized), --timeout S (default 120),
  --watch (simulation: keep printing truth vs localization every 2 s while you drive), --lidar_topic.
Nothing is driven: motion_confirm still asks before every move. Report: logs/loc_check/<time>.txt

Run with the system python (ROS sourced): source /opt/ros/humble/setup.bash && source install/setup.bash
"""
import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[4] if (Path(__file__).resolve().parents[4] / "run_sim_all.sh").exists() \
    else Path.home() / "robo_project_ws_merged"
SKETCH = "imr_lab8_paper_old"            # simulation: the sketch lined up with the Habitat scene
SKETCH_REAL = "imr_lab8_calibrated"      # real robot: the drawing of the real room (2026-12-08)
ROBOT_HALF_W = 0.30        # m, half of the 0.60 m track width
TURN_RADIUS = 0.65         # m, half diagonal of the 1.15 x 0.60 m footprint (turning on the spot)
POS_OK, POS_WARN = 0.30, 0.60      # m
YAW_OK, YAW_WARN = 10.0, 20.0      # deg


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ── map ─────────────────────────────────────────────────────────────────────
class MapInfo:
    """The sketch exactly as runner_node publishes it on /map (same loader, same origin)."""

    def __init__(self, sketch):
        sys.path.insert(0, str(WS / "src"))
        from robo_project.common.sketch_map import load_sketch
        import cv2
        sm = load_sketch(sketch)
        self.free = sm.free.astype(bool)                     # row 0 = top = max y
        self.res = sm.resolution
        h, w = self.free.shape
        self.x0 = sm.shift[0] - w * self.res / 2             # left edge (m)
        self.y1 = sm.shift[1] + h * self.res / 2             # top edge (m)
        self.extent = (self.x0, self.x0 + w * self.res, self.y1 - h * self.res, self.y1)
        self.clear = cv2.distanceTransform(self.free.astype(np.uint8), cv2.DIST_L2, 5) * self.res

    def cell(self, x, y):
        return int((self.y1 - y) / self.res), int((x - self.x0) / self.res)

    def clearance(self, x, y):
        r, c = self.cell(x, y)
        if not (0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1]):
            return -1.0
        return float(self.clear[r, c]) if self.free[r, c] else 0.0


def judge_spot(m, x, y, what):
    """(ok, message) for a start or goal position on the drawn map. Only a click outside the room or on a drawn
    wall is refused: the sketch is up to ~1 m off, so a spot that looks tight on the drawing can be fine in the
    real room (the default spawn (-4.10, 4.90) is 0.14 m from a drawn wall). The simulator snaps the spawn onto
    its real floor (navmesh) anyway; the check reports the pose where the robot really is."""
    c = m.clearance(x, y)
    if c < 0:
        return False, f"{what} ({x:.2f}, {y:.2f}) is outside the map"
    if c == 0:
        return False, f"{what} ({x:.2f}, {y:.2f}) is on a drawn wall / outside the drawn room"
    if c <= ROBOT_HALF_W:
        return True, (f"{what} ({x:.2f}, {y:.2f}): only {c:.2f} m to a DRAWN wall - check that the real room has "
                      f"space there (the sketch can be ~1 m off)")
    if c < TURN_RADIUS:
        return True, (f"{what} ({x:.2f}, {y:.2f}): only {c:.2f} m to a drawn wall - fits, but cannot turn on the "
                      f"spot ({TURN_RADIUS} m needed)" + (" ; the planner moves goals to 0.80 m of room" if what == "goal" else ""))
    return True, f"{what} ({x:.2f}, {y:.2f}): {c:.2f} m to the nearest drawn wall"


# ── pick on the map ─────────────────────────────────────────────────────────
def pick(args):
    import matplotlib.pyplot as plt
    m = MapInfo(args.sketch)
    while True:
        fig, ax = plt.subplots(figsize=(8, 9))
        ax.imshow(m.free, cmap="gray", extent=m.extent, origin="upper")
        ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.grid(alpha=0.3)
        ax.set_title("click 1) robot position  2) a point it faces  3) goal\n(sketch "
                     f"{args.sketch}; black = wall / outside)")
        pts = plt.ginput(3, timeout=0)
        if len(pts) < 3:
            plt.close(fig)
            print("cancelled")
            return
        (sx, sy), (fx, fy), (gx, gy) = pts
        syaw = math.atan2(fy - sy, fx - sx)
        ax.arrow(sx, sy, 0.8 * math.cos(syaw), 0.8 * math.sin(syaw), width=0.08, color="tab:blue")
        ax.plot(gx, gy, "r*", ms=16)
        msgs = [judge_spot(m, sx, sy, "start"), judge_spot(m, gx, gy, "goal")]
        for ok, text in msgs:
            print(("  " if ok else "  NOT OK: ") + text)
        ax.set_title("\n".join(t for _, t in msgs) + "\nclose this window to continue", fontsize=8)
        plt.show()
        if all(ok for ok, _ in msgs):
            break
        print("pick again")
    start = f"{sx:.2f} {sy:.2f} {syaw:.3f}"
    goal = f"{gx:.2f} {gy:.2f}"
    print(f"\nstart x y yaw(rad) = {start}   ({math.degrees(syaw):.0f} deg)\ngoal  x y          = {goal}")
    if args.real:
        print("\nPlace the real robot there, start the pipeline (autonomy.launch.py), then this check runs.")
        input("Press Enter when the pipeline is running ... ")
        return check(argparse.Namespace(sim=False, true=[sx, sy, syaw], goal=[gx, gy], timeout=args.timeout,
                                        watch=False, lidar_topic=args.lidar_topic, sketch=args.sketch))
    if not args.launch:
        print(f'\nsimulation:  cd {WS} && START="{start}" GOAL="{goal}" ./run_sim_all.sh')
        print("then:        /usr/bin/python3 src/robo_project/sim/tools/loc_check.py check --sim")
        return 0
    print("\nstopping an old simulation (if any) and starting run_sim_all.sh ...")
    subprocess.run([str(WS / "run_sim_all.sh"), "stop"], cwd=WS, stdout=subprocess.DEVNULL)
    time.sleep(3)
    subprocess.run([str(WS / "run_sim_all.sh")], cwd=WS, env=dict(os.environ, START=start, GOAL=goal, SKETCH=args.sketch),
                   check=True)
    return check(argparse.Namespace(sim=True, true=None, goal=[gx, gy], timeout=args.timeout, watch=args.watch,
                                    lidar_topic=args.lidar_topic, sketch=args.sketch))


# ── pick in RViz (stage 1 of ./run_sim_all.sh pick) ─────────────────────────
def rviz_pick(args):
    """Wait for the spawn (/initialpose = RViz "2D Pose Estimate") and goal (/goal_pose = "2D Goal Pose"), or
    typed numbers; then start the rest of the simulation with that spawn and goal, and run the check."""
    import queue
    import threading
    import rclpy
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node

    m = MapInfo(args.sketch)
    rclpy.init()
    n = Node("loc_check_pick")
    q = queue.Queue()

    def yaw_of(o):
        return math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))

    n.create_subscription(PoseWithCovarianceStamped, "/initialpose",
                          lambda msg: q.put(("start", msg.pose.pose.position.x, msg.pose.pose.position.y,
                                             yaw_of(msg.pose.pose.orientation))), 5)
    n.create_subscription(PoseStamped, "/goal_pose",
                          lambda msg: q.put(("goal", msg.pose.position.x, msg.pose.position.y, 0.0)), 5)
    got_map = []
    n.create_subscription(OccupancyGrid, "/map", lambda msg: got_map.append(1), 1)

    def read_stdin():
        for line in sys.stdin:
            v = line.split()
            if line.strip().lower() in ("", "y", "yes", "n", "no"):
                q.put(("answer", line.strip().lower()[:1] or "y", 0.0, 0.0))
                continue
            try:
                if len(v) == 3:
                    q.put(("start", float(v[0]), float(v[1]), math.radians(float(v[2]))))
                elif len(v) == 2:
                    q.put(("goal", float(v[0]), float(v[1]), 0.0))
                elif v:
                    print("  type 'x y yaw_deg' for the spawn or 'x y' for the goal")
            except ValueError:
                print("  numbers only, e.g.  -4.1 4.9 0   or   0 0")
    threading.Thread(target=read_stdin, daemon=True).start()

    print("Choose where the robot stands and where it should go (the robot itself will NOT be told):\n"
          "  RViz: '2D Pose Estimate' = spawn (click = position, drag = heading), '2D Goal Pose' = goal\n"
          "  or type here:  x y yaw_deg  (spawn)   and   x y  (goal)\n"
          "The map appears in RViz once runner_node has loaded it (about 1 min).", flush=True)
    start = goal = None
    map_said = asked = False
    while True:
        rclpy.spin_once(n, timeout_sec=0.2)
        if got_map and not map_said:
            print("  map is in RViz now", flush=True)
            map_said = True
        try:
            kind, x, y, yaw = q.get_nowait()
        except queue.Empty:
            continue
        if kind == "answer":
            if not asked:
                continue
            if x == "y":
                break
            start = goal = None
            asked = False
            print("  choose again", flush=True)
            continue
        ok, text = judge_spot(m, x, y, kind)
        print(("  " if ok else "  NOT OK, choose again: ") + text +
              (f", heading {math.degrees(yaw):.0f} deg" if kind == "start" and ok else ""), flush=True)
        if ok and kind == "start":
            start = (x, y, yaw)
        elif ok:
            goal = (x, y)
        if start and goal:
            asked = True
            print(("  show the numbers for the terminals? " if args.print_only else
                   "  start the simulation with this spawn and goal? ") + "Enter = yes, n = choose again "
                  "(a new click replaces the spawn / goal)", flush=True)
    n.destroy_node()
    rclpy.try_shutdown()

    if args.print_only:                          # step-by-step terminals: just give the numbers to copy
        print("\n" + "=" * 70 + "\nYOUR CHOICE - copy these numbers into the next terminals\n" + "=" * 70)
        print(f"  start: x = {start[0]:.2f}   y = {start[1]:.2f}   yaw = {start[2]:.3f} rad "
              f"({math.degrees(start[2]):.0f} deg)")
        print(f"  goal : x = {goal[0]:.2f}   y = {goal[1]:.2f}")
        print("\n  TERMINAL 4 (Habitat), last line:")
        print(f"  python3 -m robo_project.sim.habitat_bridge --ros-args -p start_x:={start[0]:.2f} "
              f"-p start_y:={start[1]:.2f} -p start_yaw:={start[2]:.3f} -r /cmd_vel:=/cmd_vel_confirmed")
        print("\n  TERMINAL 11 (planner), last line:")
        print(f"  python3 -m robo_project.planning.motion_planner --ros-args -p goal_x:={goal[0]:.2f} "
              f"-p goal_y:={goal[1]:.2f} -r /odom:=/localization/odom")
        print("\n  TERMINAL 13 (check), last line:")
        print(f"  /usr/bin/python3 src/robo_project/sim/tools/loc_check.py check --sim --goal {goal[0]:.2f} {goal[1]:.2f}")
        print("=" * 70)
        return 0
    s = f"{start[0]:.2f} {start[1]:.2f} {start[2]:.3f}"
    g = f"{goal[0]:.2f} {goal[1]:.2f}"
    print(f"\nstarting: spawn {s} (x y yaw rad), goal {g} - in a new window", flush=True)
    env = dict(os.environ, START=s, GOAL=g, SKETCH=args.sketch, SKIP="5_runner_map 11_rviz")
    subprocess.run([str(WS / "run_sim_all.sh")], cwd=WS, env=env, check=True)
    return check(argparse.Namespace(sim=True, true=None, goal=list(goal), timeout=args.timeout, watch=args.watch,
                                    lidar_topic=args.lidar_topic, sketch=args.sketch))


def ml_fit(grid, pose, m):
    """Share of the ML model's obstacle cells that land within 0.40 m of a DRAWN wall when the local grid is
    placed on the sketch at `pose`. Same score at the true and the localized pose = the localization agrees with
    what the ML model sees. (Not 100 % even at the true pose: furniture is not drawn, the sketch is ~1 m off.)"""
    w, h, res = grid.info.width, grid.info.height, grid.info.resolution
    d = np.asarray(grid.data, np.int16).reshape(h, w)
    iy, ix = np.nonzero(d >= 65)
    if len(ix) == 0:
        return None, None
    bx = grid.info.origin.position.x + (ix + 0.5) * res
    by = grid.info.origin.position.y + (iy + 0.5) * res
    c, s = math.cos(pose[2]), math.sin(pose[2])
    mx, my = pose[0] + c * bx - s * by, pose[1] + s * bx + c * by
    rows = ((m.y1 - my) / m.res).astype(int)
    cols = ((mx - m.x0) / m.res).astype(int)
    inside = (rows >= 0) & (rows < m.free.shape[0]) & (cols >= 0) & (cols < m.free.shape[1])
    near = np.zeros(len(rows), bool)
    near[inside] = m.clear[rows[inside], cols[inside]] <= 0.40
    near[~inside] = True                                       # outside the drawing counts as wall
    return float(near.mean()), (mx, my)


def save_overlay(path, m, tru, loc, pts_true, pts_loc):
    """Picture: sketch around the robot, ML obstacles placed at the true pose (green) and localized pose (red)."""
    import cv2
    r0, c0 = m.cell(tru[0], tru[1])
    half = int(4.0 / m.res)
    img = cv2.cvtColor((m.free * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for pts, col in ((pts_true, (0, 170, 0)), (pts_loc, (0, 0, 230))):
        if pts is None:
            continue
        rr = ((m.y1 - pts[1]) / m.res).astype(int)
        cc = ((pts[0] - m.x0) / m.res).astype(int)
        ok = (rr >= 0) & (rr < img.shape[0]) & (cc >= 0) & (cc < img.shape[1])
        img[rr[ok], cc[ok]] = col
    for p, col in ((tru, (0, 140, 0)), (loc, (0, 0, 200))):
        if p is None:
            continue
        r, c = m.cell(p[0], p[1])
        cv2.circle(img, (c, r), 6, col, -1)
        cv2.line(img, (c, r), (int(c + 25 * math.cos(p[2])), int(r - 25 * math.sin(p[2]))), col, 2)
    crop = img[max(0, r0 - half):r0 + half, max(0, c0 - half):c0 + half]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(crop, "green = ML at TRUE pose, red = ML at LOCALIZED pose (8 x 8 m)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.imwrite(str(path), crop)


# ── check ───────────────────────────────────────────────────────────────────
def check(args):
    import rclpy
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    def yaw_of(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def pose_of(p):
        return (p.position.x, p.position.y, yaw_of(p.orientation))

    rclpy.init()
    n = Node("loc_check")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    st = dict(truth=None, truth_v=0.0, lidar=[], grid=[], grid_shape=None, gstatus=None, gpose=None, loc=None,
              pf_status=None, path=None, path_t=None, grid_msg=None)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = WS / "logs" / "loc_check"
    out.mkdir(parents=True, exist_ok=True)

    def on_truth(msg):
        st["truth"] = pose_of(msg.pose.pose)
        st["truth_v"] = abs(msg.twist.twist.linear.x) + abs(msg.twist.twist.angular.z)

    def on_grid(msg):
        st["grid"].append(time.monotonic())
        st["grid_msg"] = msg
        st["grid_shape"] = (msg.info.width, msg.info.height, msg.info.resolution)

    def on_path(msg):
        st["path"], st["path_t"] = msg, time.monotonic()

    if args.sim:
        n.create_subscription(Odometry, "/odom", on_truth, 10)        # Habitat ground truth (map frame)
    else:
        st["truth"] = tuple(float(v) for v in args.true)
    n.create_subscription(PointCloud2, args.lidar_topic, lambda m: st["lidar"].append(time.monotonic()),
                          qos_profile_sensor_data)
    n.create_subscription(OccupancyGrid, "/fusion/local_grid", on_grid, 5)
    n.create_subscription(String, "/localization/global_status", lambda m: st.update(gstatus=m.data), latched)
    n.create_subscription(PoseWithCovarianceStamped, "/localization/global_pose",
                          lambda m: st.update(gpose=pose_of(m.pose.pose)), latched)
    n.create_subscription(Odometry, "/localization/odom", lambda m: st.update(loc=pose_of(m.pose.pose)), 10)
    n.create_subscription(String, "/localization/status", lambda m: st.update(pf_status=m.data), 5)
    n.create_subscription(PathMsg, "/planned_path", on_path, 5)
    goal_pub = n.create_publisher(PoseStamped, "/goal_pose", 10)
    tf_buf = Buffer()
    TransformListener(tf_buf, n)

    def spin_for(s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.05)

    def rate(stamps, window=5.0):
        now = time.monotonic()
        recent = [t for t in stamps if now - t < window]
        return len(recent) / window

    def err(est, tru):
        return math.hypot(est[0] - tru[0], est[1] - tru[1]), abs(math.degrees(wrap(est[2] - tru[2])))

    def grade(d, a):
        if d is None:
            return "FAIL"
        return "PASS" if d <= POS_OK and a <= YAW_OK else ("WARN" if d <= POS_WARN and a <= YAW_WARN else "FAIL")

    lines = []

    def say(tag, text):
        line = f"[{tag:4}] {text}"
        lines.append(line)
        print(line, flush=True)

    print(f"waiting up to {args.timeout:.0f} s for the stationary localizer (robot must stand still) ...", flush=True)
    t0 = time.monotonic()
    last_print = 0.0
    while time.monotonic() - t0 < args.timeout:
        spin_for(0.5)
        s = st["gstatus"] or ""
        if s.startswith(("LOCALIZED", "AMBIGUOUS", "NO_MATCH", "FAILED")):
            break
        if time.monotonic() - last_print > 10:
            last_print = time.monotonic()
            print(f"  {time.monotonic() - t0:4.0f} s  LiDAR {rate(st['lidar']):.1f} Hz, ML grid "
                  f"{rate(st['grid']):.1f} Hz, localizer: {s[:70] or 'no status yet'}", flush=True)
    spin_for(3.0)                                    # let the filter start and TF arrive

    # 1. nodes
    names = set(n.get_node_names())
    need = ["fusion_obstacle_node", "sketch_pf", "stationary_localizer", "runner_node", "motion_planner",
            "motion_confirm"] + (["habitat_bridge"] if args.sim else [])
    missing = [x for x in need if not any(x in nm for nm in names)]
    say("FAIL" if missing else "PASS", "nodes running" + (f" - MISSING: {', '.join(missing)}" if missing else
                                                         f": {', '.join(need)}"))
    # 2. sensors and ML
    lr, gr = rate(st["lidar"]), rate(st["grid"])
    say("PASS" if lr >= 2 else "FAIL", f"LiDAR {args.lidar_topic}: {lr:.1f} Hz")
    shape = st["grid_shape"]
    say("PASS" if gr >= 1 else "FAIL", f"ML local grid /fusion/local_grid: {gr:.1f} Hz" +
        (f" ({shape[0]}x{shape[1]} cells, {shape[0] * shape[2]:.1f} m)" if shape else " - nothing received"))
    # 3. truth
    tru = st["truth"]
    if tru is None:
        say("FAIL", "no true pose (simulation: /odom from habitat_bridge missing)")
    else:
        src = "Habitat" if args.sim else "typed by you"
        say("INFO", f"true pose ({src}): ({tru[0]:.2f}, {tru[1]:.2f}, {math.degrees(tru[2]):.0f} deg)")
        if args.sim and st["truth_v"] > 0.01:
            say("WARN", "the robot was moving during the check - the stationary localizer expects it to stand still")
    # 4. stationary localizer
    s = st["gstatus"]
    if s is None:
        say("FAIL", "stationary localizer: no status on /localization/global_status")
    elif not s.startswith("LOCALIZED"):
        say("FAIL", f"stationary localizer: {s[:300]}")
    else:
        say("PASS", f"stationary localizer: {s[:160]}")
    start_tru = tru
    if args.sim:                                 # compare with the SPAWN (the robot may have driven since)
        import re
        log = WS / "logs" / "sim_run" / "1_habitat.log"
        # only a log written by the habitat_bridge that runs NOW (started by hand there is no log; an old one
        # from an earlier run_sim_all.sh would give the wrong spawn) - otherwise the current pose is used
        fresh = False
        try:
            out_ps = subprocess.run(["ps", "-eo", "etimes,args"], capture_output=True, text=True).stdout
            ages = [int(l.split()[0]) for l in out_ps.splitlines() if "habitat_bridge" in l and "grep" not in l]
            fresh = bool(ages) and log.exists() and log.stat().st_mtime >= time.time() - max(ages) - 5
        except Exception:                        # noqa: BLE001
            pass
        hits = re.findall(r"Robot spawned at x=(-?[\d.]+) y=(-?[\d.]+) yaw=(-?[\d.]+)", log.read_text(errors="ignore")) \
            if fresh else []
        if hits:
            x, y, yd = (float(v) for v in hits[-1])
            start_tru = (x, y, math.radians(yd))
            if tru is not None and math.hypot(tru[0] - x, tru[1] - y) > 0.10:
                say("INFO", f"the robot has moved since the spawn ({x:.2f}, {y:.2f}, {yd:.0f} deg): the start "
                            f"pose is compared with the spawn, the rest with where it is now")
    if st["gpose"] is not None and start_tru is not None:
        d, a = err(st["gpose"], start_tru)
        g = st["gpose"]
        say(grade(d, a), f"start pose found ({g[0]:.2f}, {g[1]:.2f}, {math.degrees(g[2]):.0f} deg): "
                         f"error {d:.2f} m, {a:.0f} deg   (PASS <= {POS_OK} m / {YAW_OK:.0f} deg)")
    # 5. particle filter
    if st["loc"] is None:
        say("FAIL", "particle filter: nothing on /localization/odom (not started or not localized)")
    elif tru is not None:
        d, a = err(st["loc"], tru)
        say(grade(d, a), f"particle filter /localization/odom ({st['loc'][0]:.2f}, {st['loc'][1]:.2f}): "
                         f"error {d:.2f} m, {a:.0f} deg")
    # 6. RViz TF
    try:
        t = tf_buf.lookup_transform("map", "base_footprint", Time()).transform
        tfp = (t.translation.x, t.translation.y, yaw_of(t.rotation))
        if st["loc"] is not None:
            d, a = err(tfp, st["loc"])
            say("PASS" if d < 0.05 and a < 3 else "FAIL",
                f"RViz robot (TF map->base_footprint) vs localization: {d:.2f} m, {a:.0f} deg apart")
    except Exception as e:                      # noqa: BLE001
        say("FAIL", f"RViz TF map->base_footprint missing: {str(e)[:120]}")
    # 7. ML view vs map at the true and at the localized pose
    if st["grid_msg"] is not None and tru is not None and st["loc"] is not None:
        try:
            m = MapInfo(getattr(args, "sketch", SKETCH))
            ft, pt = ml_fit(st["grid_msg"], tru, m)
            fl, pl = ml_fit(st["grid_msg"], st["loc"], m)
            if ft is None:
                say("WARN", "ML grid shows no obstacles here - nothing to compare with the map")
            else:
                gap = fl - ft
                say("PASS" if gap > -0.10 else ("WARN" if gap > -0.25 else "FAIL"),
                    f"ML obstacles on drawn walls (within 0.4 m): {100 * ft:.0f} % at the TRUE pose, "
                    f"{100 * fl:.0f} % at the LOCALIZED pose")
                png = out / f"{stamp}_ml_overlay.png"
                save_overlay(png, m, tru, st["loc"], pt, pl)
                say("INFO", f"picture: {png}")
        except Exception as e:                  # noqa: BLE001
            say("WARN", f"ML-vs-map comparison failed: {e}")
    elif st["grid_msg"] is None:
        say("FAIL", "ML-vs-map comparison: no ML grid received")
    # 8. planner
    goal = tuple(args.goal) if args.goal else None
    sent = time.monotonic()
    if goal is not None:
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.pose.position.x, msg.pose.position.y = float(goal[0]), float(goal[1])
        msg.pose.orientation.w = 1.0
        for _ in range(3):
            msg.header.stamp = n.get_clock().now().to_msg()
            goal_pub.publish(msg)
            spin_for(0.5)
        say("INFO", f"goal ({goal[0]:.2f}, {goal[1]:.2f}) sent on /goal_pose")
    else:
        sent = 0.0
    end = time.monotonic() + 15
    while time.monotonic() < end and (st["path_t"] is None or st["path_t"] < sent):
        spin_for(0.5)
    p = st["path"]
    if p is None or not p.poses or (st["path_t"] or 0) < sent:
        say("FAIL", "planner: no path on /planned_path (see the 9_planner tab / log)")
    else:
        xy = [(q.pose.position.x, q.pose.position.y) for q in p.poses]
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(xy, xy[1:]))
        txt = f"planner: path with {len(xy)} waypoints, {length:.1f} m, ends at ({xy[-1][0]:.2f}, {xy[-1][1]:.2f})"
        if goal is not None:
            txt += f", {math.hypot(xy[-1][0] - goal[0], xy[-1][1] - goal[1]):.2f} m from the goal (moved if near a wall)"
        say("PASS", txt)
    if st["pf_status"]:
        say("INFO", f"particle filter status: {st['pf_status'][:160]}")

    verdict = "FAIL" if any(x.startswith("[FAIL") for x in lines) else (
        "WARN" if any(x.startswith("[WARN") for x in lines) else "PASS")
    print(f"\nRESULT: {verdict}   (nothing was driven: motion_confirm asks before every move)")
    f = out / f"{stamp}.txt"
    f.write_text("\n".join(lines + [f"RESULT: {verdict}"]) + "\n")
    print(f"report: {f}")

    if args.watch and args.sim:
        print("\nwatching (Ctrl+C to stop): approve moves in the 10_motion_confirm tab, compare while driving")
        print("   time   true (x, y, deg)        localized (x, y, deg)    error")
        t1 = time.monotonic()
        try:
            while True:
                spin_for(2.0)
                if st["truth"] and st["loc"]:
                    d, a = err(st["loc"], st["truth"])
                    tr, lo = st["truth"], st["loc"]
                    print(f"  {time.monotonic() - t1:5.0f}s  ({tr[0]:6.2f}, {tr[1]:6.2f}, {math.degrees(tr[2]):4.0f})"
                          f"   ({lo[0]:6.2f}, {lo[1]:6.2f}, {math.degrees(lo[2]):4.0f})   {d:.2f} m {a:3.0f} deg",
                          flush=True)
        except KeyboardInterrupt:
            pass
    n.destroy_node()
    rclpy.try_shutdown()
    return 0 if verdict != "FAIL" else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rviz", help="(used by ./run_sim_all.sh pick) spawn + goal from RViz, then start and check")
    r.add_argument("--sketch", default=None, help=f"default: {SKETCH} (simulation), {SKETCH_REAL} (real robot)")
    r.add_argument("--watch", action="store_true")
    r.add_argument("--print-only", action="store_true",
                   help="only print the chosen start / goal as ready-to-copy commands (no automatic start)")
    r.add_argument("--timeout", type=float, default=150.0)
    r.add_argument("--lidar_topic", default="/livox/lidar")
    a = sub.add_parser("pick", help="click start and goal on the map")
    a.add_argument("--sketch", default=None, help=f"default: {SKETCH} (simulation), {SKETCH_REAL} (real robot)")
    a.add_argument("--launch", action="store_true", help="simulation: start run_sim_all.sh and check")
    a.add_argument("--real", action="store_true", help="real robot: check against the clicked start pose")
    a.add_argument("--watch", action="store_true")
    a.add_argument("--timeout", type=float, default=120.0)
    a.add_argument("--lidar_topic", default="/livox/lidar")
    c = sub.add_parser("check", help="check the running pipeline")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="true pose from Habitat (/odom)")
    g.add_argument("--true", nargs=3, type=float, metavar=("X", "Y", "YAW"), help="real robot: where it stands")
    c.add_argument("--goal", nargs=2, type=float, metavar=("GX", "GY"))
    c.add_argument("--timeout", type=float, default=120.0)
    c.add_argument("--watch", action="store_true")
    c.add_argument("--lidar_topic", default="/livox/lidar")
    c.add_argument("--sketch", default=None, help=f"default: {SKETCH} (simulation), {SKETCH_REAL} (real robot)")
    args = ap.parse_args()
    if args.sketch is None:
        real = getattr(args, "real", False) or getattr(args, "true", None) is not None
        args.sketch = SKETCH_REAL if real else SKETCH
    sys.exit({"pick": pick, "rviz": rviz_pick, "check": check}[args.cmd](args))


if __name__ == "__main__":
    main()
