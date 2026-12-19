#!/usr/bin/env python3
"""
Offline test of the stationary global localization against the REAL room geometry (Habitat scene), no ROS:
the robot is put at random floor positions / headings of IMR_lab8.glb, the realistic Mid-360 LiDAR model
(sim/lidar_sim.py, measured beam pattern) gives ONE look around, and global_localizer must find the pose on the
hand-drawn sketch - which is only roughly like the real room (furniture is not drawn, walls are ~0.5 m off).

  conda activate habitat
  cd ~/robo_project_ws_merged/src
  python -m robo_project.localization.tools.eval_global_localization --n 40 [--sketch imr_lab8] [--gpu -1]

Counts per pose: LOCALIZED + correct (good), LOCALIZED + wrong (DANGEROUS - the number that must stay 0),
AMBIGUOUS / NO_MATCH (safe: the robot waits). "correct" = within --tol_xy m and --tol_yaw deg of the truth.
The mean error vector of the correct ones shows how well the sketch is lined up with the simulation.
Writes a CSV next to --out.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from robo_project.common.rig import load_rig
from robo_project.common.sketch_map import load_sketch
from robo_project.localization.global_localizer import GlobalLocalizer, lidar_observation
from robo_project.sim.lidar_sim import DIRS, LidarModel, lidar_sensor_specs

YAW_OFFSET = math.pi / 2       # sim/habitat_bridge.py: ROS yaw = habitat yaw + 90 deg, x = X, y = -Z
FLOOR_MAX_Y = 0.5


def find_scene(name):
    for parent in Path(__file__).resolve().parents:
        cand = parent / "src" / "environment" / name
        if cand.exists():
            return str(cand)
        cand = parent / "environment" / name
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(name)


def make_sim(scene, rig, gpu):
    import habitat_sim
    b = habitat_sim.SimulatorConfiguration()
    b.scene_id = scene
    b.gpu_device_id = gpu
    a = habitat_sim.agent.AgentConfiguration()
    a.height = 0.6
    a.sensor_specifications = lidar_sensor_specs(rig)
    return habitat_sim.Simulator(habitat_sim.Configuration(b, [a]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch", default="imr_lab8")
    ap.add_argument("--scene", default="IMR_lab8.glb")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--band", type=float, nargs=2, default=(1.2, 2.4),
                    help="wall heights used (m), as stationary_localizer wall_band (was 0.3 2.0 before 2026-12-13)")
    ap.add_argument("--min_clear", type=float, default=0.4, help="m from obstacles for test poses")
    ap.add_argument("--tol_xy", type=float, default=1.0)
    ap.add_argument("--tol_yaw", type=float, default=15.0)
    ap.add_argument("--compass_noise_deg", type=float, default=None,
                    help="simulate a compass: heading hint = truth + N(0, this) deg (indoors ~20); default: none")
    ap.add_argument("--compass_tol_deg", type=float, default=60.0)
    ap.add_argument("--out", default="results/global_localization_eval.csv")
    args = ap.parse_args()

    import habitat_sim
    rig = load_rig()
    lidar = LidarModel(rig, seed=args.seed)
    sim = make_sim(find_scene(args.scene), rig, args.gpu)
    agent = sim.initialize_agent(0)
    sm = load_sketch(args.sketch)
    occ = np.flipud(sm.free == 0)
    h, w = occ.shape
    origin = (-w / 2 * sm.resolution + sm.shift[0], -h / 2 * sm.resolution + sm.shift[1])   # as runner_node
    loc = GlobalLocalizer(occ, origin, sm.resolution)
    rng = np.random.default_rng(args.seed)
    print(f"sketch {args.sketch}: {w}x{h} @ {sm.resolution} m; search {loc.sres} m, {len(loc.scales)} scales; "
          f"compass {'none' if args.compass_noise_deg is None else f'noise {args.compass_noise_deg} deg'}")

    rows, n_ok, n_bad, n_wait = [], 0, 0, 0
    errs = []
    pf = sim.pathfinder
    k = 0
    while k < args.n:
        p = pf.get_random_navigable_point()
        if float(p[1]) > FLOOR_MAX_Y or pf.distance_to_closest_obstacle(p, 2.0) < args.min_clear:
            continue
        k += 1
        hyaw = rng.uniform(-math.pi, math.pi)
        st = agent.get_state()
        st.position = p
        st.rotation = habitat_sim.utils.common.quat_from_angle_axis(hyaw, np.array([0.0, 1.0, 0.0], np.float32))
        agent.set_state(st)
        obs = sim.get_sensor_observations()
        pts = lidar.points({u: obs[u] for u, _ in DIRS})
        tx, ty, tyaw = float(p[0]), float(-p[2]), math.atan2(math.sin(hyaw + YAW_OFFSET), math.cos(hyaw + YAW_OFFSET))
        o, f = lidar_observation(pts, (float(rig["lidar"].get("x", 0.0)), float(rig["lidar"].get("y", 0.0))),
                                 band=tuple(args.band), res=loc.sres)
        prior = None
        if args.compass_noise_deg is not None:
            prior = tyaw + math.radians(rng.normal(0.0, args.compass_noise_deg))
        R = loc.localize(o, f, yaw_prior=prior, yaw_tol_deg=args.compass_tol_deg)
        b = R.best
        if b is not None:
            e = math.hypot(b.x - tx, b.y - ty)
            ey = abs(math.degrees(math.atan2(math.sin(b.yaw - tyaw), math.cos(b.yaw - tyaw))))
            correct = e <= args.tol_xy and ey <= args.tol_yaw
        else:
            e = ey = float("nan")
            correct = False
        if R.status == "LOCALIZED":
            if correct:
                n_ok += 1
                errs.append((b.x - tx, b.y - ty, ey))
            else:
                n_bad += 1
        else:
            n_wait += 1
        # is the truth among the candidates at all? (how often an operator choice would help)
        in_list = any(math.hypot(c.x - tx, c.y - ty) <= args.tol_xy and
                      abs(math.degrees(math.atan2(math.sin(c.yaw - tyaw), math.cos(c.yaw - tyaw)))) <= args.tol_yaw
                      for c in (R.hypotheses or []))
        tag = {True: "ok", False: "WRONG"}[correct] if R.status == "LOCALIZED" else "wait"
        print(f"{k:3d} truth ({tx:6.2f},{ty:6.2f},{math.degrees(tyaw):5.0f}) {R.status:9s} "
              + (f"({b.x:6.2f},{b.y:6.2f},{math.degrees(b.yaw):5.0f}) err {e:4.2f} m {ey:5.1f} deg "
                 f"score {b.score:.3f} (walls {b.occ_fit:.2f} free {b.free_fit:.2f}) margin {R.margin:.3f} "
                 f"scale {b.scale:.2f}" if b else "") + f" {R.seconds:.1f}s [{tag}]"
              + ("" if correct or not in_list else " (truth in candidate list)"))
        rows.append(dict(i=k, tx=tx, ty=ty, tyaw_deg=math.degrees(tyaw), status=R.status,
                         x=b.x if b else "", y=b.y if b else "", yaw_deg=math.degrees(b.yaw) if b else "",
                         err_m=e, err_yaw_deg=ey, score=b.score if b else "", margin=R.margin,
                         scale=b.scale if b else "", correct=correct, truth_in_candidates=in_list,
                         n_wall_pts=len(o), seconds=R.seconds))
    n = len(rows)
    print(f"\n{n} poses: LOCALIZED+correct {n_ok} ({100 * n_ok / n:.0f}%), LOCALIZED+WRONG {n_bad} "
          f"({100 * n_bad / n:.0f}%), waiting (ambiguous / no match) {n_wait} ({100 * n_wait / n:.0f}%)")
    if errs:
        e = np.array(errs)
        print(f"correct ones: mean error vector ({e[:, 0].mean():+.2f}, {e[:, 1].mean():+.2f}) m, "
              f"mean |err| {np.hypot(e[:, 0], e[:, 1]).mean():.2f} m, yaw {e[:, 2].mean():.1f} deg")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"written {out}")
    sim.close()


if __name__ == "__main__":
    main()
