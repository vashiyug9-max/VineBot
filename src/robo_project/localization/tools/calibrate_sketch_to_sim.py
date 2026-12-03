#!/usr/bin/env python3
"""
Measure how a hand-drawn sketch differs in SIZE and POSITION from the Habitat scene it shows, and print the
sketch-YAML values that fix it (image_width_m / image_height_m / shift_m). Simulation only: on the real robot the
real size comes from one tape measurement (room_width_m in the YAML).

  conda activate habitat; cd ~/robo_project_ws_merged/src
  python -m robo_project.localization.tools.calibrate_sketch_to_sim --sketch imr_lab8 --n 60

How: LiDAR views (realistic Mid-360 model) at random known poses are put into the world frame; then the
x scale, y scale, offset (and, for information, a rotation) of the sketch are searched so that the walls seen
fall on the drawn walls and the free space seen falls in the drawn room (same score as the localizer).
"""
import argparse
import math

import numpy as np
from scipy.optimize import minimize

from robo_project.common.rig import load_rig
from robo_project.common.sketch_map import load_config, load_sketch, resolve_sketch_yaml
from robo_project.localization.global_localizer import GlobalLocalizer, lidar_observation
from robo_project.localization.tools.eval_global_localization import FLOOR_MAX_Y, YAW_OFFSET, find_scene, make_sim
from robo_project.sim.lidar_sim import DIRS, LidarModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch", default="imr_lab8")
    ap.add_argument("--scene", default="IMR_lab8.glb")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    import habitat_sim
    rig = load_rig()
    lidar = LidarModel(rig, seed=args.seed)
    sim = make_sim(find_scene(args.scene), rig, args.gpu)
    agent = sim.initialize_agent(0)
    path = resolve_sketch_yaml(args.sketch)
    cfg = load_config(path)
    sm = load_sketch(str(path))
    occ = np.flipud(sm.free == 0)
    h, w = occ.shape
    origin = (-w / 2 * sm.resolution + sm.shift[0], -h / 2 * sm.resolution + sm.shift[1])
    loc = GlobalLocalizer(occ, origin, sm.resolution)
    f_occ, f_free, _ = loc.fine
    rng = np.random.default_rng(args.seed)

    O, F = [], []                      # world-frame points of all views
    pf = sim.pathfinder
    while len(O) < args.n:
        p = pf.get_random_navigable_point()
        if float(p[1]) > FLOOR_MAX_Y or pf.distance_to_closest_obstacle(p, 2.0) < 0.4:
            continue
        hy = rng.uniform(-math.pi, math.pi)
        st = agent.get_state()
        st.position = p
        st.rotation = habitat_sim.utils.common.quat_from_angle_axis(hy, np.array([0.0, 1.0, 0.0], np.float32))
        agent.set_state(st)
        obs = sim.get_sensor_observations()
        pts = lidar.points({u: obs[u] for u, _ in DIRS})
        o, f = lidar_observation(pts, (float(rig["lidar"].get("x", 0.0)), 0.0), res=0.1)
        x, y, a = float(p[0]), float(-p[2]), hy + YAW_OFFSET
        c, s = math.cos(a), math.sin(a)
        to_w = lambda q: np.column_stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]])
        O.append(to_w(loc._thin(o)))
        F.append(to_w(loc._thin(f)))
    O, F = np.concatenate(O), np.concatenate(F)
    print(f"{args.n} views, {len(O)} wall points, {len(F)} free points (world frame)")

    def score(v, rot=True):
        ax, ay, tx, ty = v[:4]
        th = v[4] if rot else 0.0
        c, s = math.cos(th), math.sin(th)
        tot = 0.0
        for P, fld, wgt in ((O, f_occ, 1.0), (F, f_free, loc.free_weight)):
            X, Y = c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1]
            tot += wgt * loc._sample(fld, ax * X + tx, ay * Y + ty, loc.res).mean()
        return tot / (1 + loc.free_weight)

    best = None
    for a0 in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):          # map coords = a * world + t
        r = minimize(lambda v: -score(v, rot=False), [a0, a0, 0.0, 0.0], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    ax, ay, tx, ty = best.x
    r_rot = minimize(lambda v: -score(v), list(best.x) + [0.0], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
    print(f"identity (sketch as it is): score {score([1, 1, 0, 0, 0]):.3f}")
    print(f"best fit: map = ({ax:.4f} x, {ay:.4f} y) * world + ({tx:+.3f}, {ty:+.3f})   score {-best.fun:.3f}")
    print(f"  with rotation: {math.degrees(r_rot.x[4]):+.2f} deg, score {-r_rot.fun:.3f} "
          f"({'small, ignored' if abs(math.degrees(r_rot.x[4])) < 2 else 'NOTE: the drawing is rotated'})")
    print(f"  -> the sketch is {100 * (1 / ax - 1):+.1f} % (x) and {100 * (1 / ay - 1):+.1f} % (y) off in size")

    # new YAML values: real metres per working pixel = old / a; map centre moves to -t / a (+ the old shift)
    if cfg["image_width_m"] is None:
        print("the YAML does not use image_width_m - apply the factors above to its size by hand")
        return
    wid = float(cfg["image_width_m"])
    hei = float(cfg["image_height_m"]) if cfg["image_height_m"] else wid * sm.work_shape[0] / sm.work_shape[1]
    old_shift = np.array(cfg["shift_m"], float)
    new_shift = (old_shift - np.array([tx, ty])) / np.array([ax, ay])
    print("\nsketch YAML values that line the sketch up with the simulation:")
    print(f"image_width_m: {wid / ax:.3f}")
    print(f"image_height_m: {hei / ay:.3f}")
    print(f"shift_m: [{new_shift[0]:.3f}, {new_shift[1]:.3f}]")
    sim.close()


if __name__ == "__main__":
    main()
