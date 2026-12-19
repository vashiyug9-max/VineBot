"""
COMPARISON COPY (2026-12-11, temporary, for the professor demo) of runs/vinebot_v3/vinebot_loader.py.
Models 1 / 2 / 4a / 4b from ~/vinebot_comparison (late_fusion.py) in the simulation:
  VINEBOT_COMPARE=1   C1_cameras_only.pt   cameras only (LiDAR hidden from the net, no safety layer)
  VINEBOT_COMPARE=2   C2_cameras_depth.pt  cameras + depth (in the simulation depth is NOT usable: 224x224 image)
  VINEBOT_COMPARE=4a  C1 + LiDAR, rule A "LiDAR first": LiDAR-seen cell -> LiDAR, unseen -> camera model
  VINEBOT_COMPARE=4b  C1 + LiDAR, rule B "LiDAR obstacles only": LiDAR occupied -> occupied, else camera model
The robot itself keeps using runs/vinebot_v3 (this folder is only used with MODEL=.../vinebot_compare/...).

Load the VineBot U-Nets into the team pipeline (FusionPredictor / fusion_obstacle_node):
  V3 = 4 cameras + LiDAR + front depth     V2 = 4 cameras + LiDAR (its checkpoint also loads with this file)

VineBotNet (model wrapper)
  1. sets the LiDAR input cells hidden by the robot's own parts to unknown (0.5), as in training,
  2. V3 keeps the depth grid, V2 ignores it (always 0.5),
  3. averages the 128 x 128 logits 2 x 2 to the pipeline's 64 x 64 grid,
  4. safety layer: a cell the LiDAR grid marks occupied stays occupied, the model cannot erase it.
     On by default; export VINEBOT_SAFETY=0 turns it off (for offline comparisons only, never for driving).
     The LiDAR grid also marks everything BEHIND an obstacle as occupied. Depth does NOT feed this layer.
drop_robot_parts()     LiDAR points -> without the robot's own parts
vinebot_depth_grid()   front depth image -> depth grid, as in V3's training (replaces FusionInputs.depth_grid)

DEPTH TIMING. In the 2026-11-30 recordings the depth images showed the scene 0.551 s BEFORE the LiDAR stamp. The
export does not contain the depth image's own stamp, so it is unknown whether the live robot has this delay.
  VINEBOT_DEPTH_DT not set   depth is used only while odometry shows the robot standing still (last 1 s),
                             where a delay cannot move the static scene. Otherwise depth is unknown (0.5).
  VINEBOT_DEPTH_DT=<s>       measured value: true image time = depth stamp + this (negative = image is older than
                             its stamp). Depth is then moved to the LiDAR time with odometry, also while driving.
                             Do NOT copy -0.551 without measuring it on the robot. Maximum size 1.0 s.
Depth needs odometry at the image time and the LiDAR time. Without it, depth is unknown.
"""

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from unet_model import FusionUNet


class VineBotNet(nn.Module):
    n_classes = 1

    def __init__(self, net, hidden, safety, use_depth, mode=""):
        super().__init__()
        self.net, self.safety, self.use_depth, self.mode = net, safety, use_depth, mode
        self.register_buffer("hidden", torch.from_numpy(hidden.astype(bool)))

    def forward(self, pano, geo):
        if self.mode:
            return self.compare_forward(pano, geo)
        raw, avail = geo[:, :1], geo[:, 2:3] > 0.5
        x = geo.clone()
        x[:, :1] = torch.where(self.hidden & avail, torch.full_like(raw, 0.5), raw)
        if not self.use_depth:
            x[:, 1:2] = 0.5                                    # V2: no depth input, as in training
        out = F.avg_pool2d(self.net(pano, x), 2)
        if self.safety:
            out = torch.where((raw < 0.5) & avail, torch.full_like(out, -10.0), out)
        return out


    def compare_forward(self, pano, geo):
        """late_fusion.py: camera model alone (LiDAR hidden, as in its training), then rule A / B with the LiDAR
        grid (robot's own parts removed, as for V3). Output: free-space logits 64 x 64 like V3."""
        avail = geo[:, 2:3] > 0.5
        lidar = torch.where(self.hidden & avail, torch.full_like(geo[:, :1], 0.5), geo[:, :1])
        lidar = torch.where(avail, lidar, torch.full_like(lidar, 0.5))
        x = geo.clone()
        x[:, 0], x[:, 2] = 0.5, 0.0                            # the camera models never saw the LiDAR
        if not self.use_depth:
            x[:, 1] = 0.5
        logit = self.net(pano, x)                              # 128 x 128 free-space logits
        if self.mode in ("1", "2"):
            return F.avg_pool2d(logit, 2)
        cam_occ = torch.sigmoid(logit) < 0.5
        li = F.interpolate(lidar, scale_factor=2, mode="nearest")
        li_occ, li_free = li < 0.5, li > 0.5
        occ = torch.where(li_occ | li_free, li_occ, cam_occ) if self.mode == "4a" else (cam_occ | li_occ)
        frac = F.avg_pool2d(occ.float(), 2)                    # share of occupied 128-cells in each 64-cell
        return (0.5 - frac) * 20.0                             # > 0 free, < 0 occupied


def load_vinebot_net(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"], n_classes=1)
    net = FusionUNet(pretrained=False, out_grid=128, prior=float(cfg["unet_prior"]))
    net.load_state_dict(ckpt["model_state"])
    hidden = np.load(Path(__file__).resolve().parent / "hidden_cells.npy")
    safety = os.environ.get("VINEBOT_SAFETY", "1") != "0"
    use_depth = bool(cfg.get("use_depth", False))
    mode = os.environ.get("VINEBOT_COMPARE", "").strip()
    if mode:
        if mode not in ("1", "2", "4a", "4b"):
            raise ValueError("VINEBOT_COMPARE must be 1, 2, 4a or 4b")
        names = {"1": "model 1: cameras only", "2": "model 2: cameras + depth (depth unusable in the simulation)",
                 "4a": "model 4a: cameras + LiDAR, rule A 'LiDAR first'",
                 "4b": "model 4b: cameras + LiDAR, rule B 'LiDAR obstacles only'"}
        print(f"VineBot COMPARISON {names[mode]} - {Path(path).name}", flush=True)
        return VineBotNet(net, hidden, False, use_depth, mode), cfg
    print(f"VineBot {'V3 U-Net (cameras + LiDAR + depth)' if use_depth else 'V2 U-Net'} loaded, "
          f"safety layer {'ON' if safety else 'OFF'}", flush=True)
    if use_depth:
        dt = depth_dt()
        print("VineBot depth: " + ("used only while standing still (VINEBOT_DEPTH_DT not set)" if dt is None
                                   else f"motion-corrected, VINEBOT_DEPTH_DT = {dt:+.3f} s"), flush=True)
    return VineBotNet(net, hidden, safety, use_depth), cfg


# ── LiDAR: the robot's own parts ─────────────────────────────────────────────
_mask = None
_RES = 0.05


def drop_robot_parts(pts_base, rig):
    """Remove returns from the robot's own parts next to the LiDAR (call AFTER lidar_to_base + drop_self_hits).
    drop_self_hits keeps points higher than LiDAR height + 0.10 m; in the 2026-11-30 recordings parts of the
    robot reach higher, and about 26% of the free cells became occupied. The mask holds the 5 cm cells
    within 0.6 m of the LiDAR that had returns in > 20% of the scans (+ 1 cell) in at least 2 of 3 recordings.
    Re-measure it if anything near the LiDAR is moved. Real objects inside these few cells are removed too."""
    global _mask
    if _mask is None:
        _mask = np.load(Path(__file__).resolve().parent / "self_mask.npy")
    if len(pts_base) == 0:
        return pts_base
    n, lid = _mask.shape[0] // 2, rig["lidar"]
    r = np.floor((pts_base[:, 0] - float(lid.get("x", 0.0))) / _RES).astype(int) + n
    c = np.floor((pts_base[:, 1] - float(lid.get("y", 0.0))) / _RES).astype(int) + n
    ok = (r >= 0) & (c >= 0) & (r < 2 * n) & (c < 2 * n)
    own = np.zeros(len(pts_base), bool)
    own[ok] = _mask[r[ok], c[ok]]
    return pts_base[~own]


# ── front depth ──────────────────────────────────────────────────────────────
# Calibration fitted on lidar1 + lidar2 (LiDAR points projected into the depth image): D455 depth aligned to
# colour at 1280 x 720. The position is stored relative to the LiDAR, because it was fitted against the LiDAR.
HFOV, SHAPE = math.radians(91.305), (720, 1280)
CAM_ROT = np.array([[-0.002360932940629356, 0.013209700436772057, 0.9999099608514863],
                    [-0.9999593905050843, 0.008665397019055747, -0.0024755272574889585],
                    [-0.00869731776758112, -0.9998751995668623, 0.013188705576243407]])
CAM_FROM_LIDAR = np.array([0.05473137537017464, -0.014181686490774156, -0.10192670048959557])
MAX_DEPTH, MIN_VALID, BAND, EXTENT, N = 6.0, 0.3, (0.10, 1.80), 3.0, 64
STILL_S, STILL_M, STILL_RAD, MAX_GAP_S, MAX_LAG_S = 1.0, 0.02, math.radians(1.0), 0.2, 0.1
MAX_SPEED, MAX_TURN = 2.0, 3.0                                 # m/s, rad/s: faster = a pose jump, not motion
_occ = None
_said = set()


def _note(key, text):
    if key not in _said:
        _said.add(key)
        print("VineBot depth: " + text, flush=True)


def depth_dt():
    """VINEBOT_DEPTH_DT in seconds, or None if it is not set."""
    s = os.environ.get("VINEBOT_DEPTH_DT", "").strip()
    if not s:
        return None
    dt = float(s)
    if not abs(dt) <= 1.0:                                     # also catches nan
        raise ValueError("VINEBOT_DEPTH_DT must be between -1.0 and 1.0 seconds")
    return dt


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _se2(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def _track(poses, t0, t1):
    """Odometry (rows of t, x, y, yaw; t in s relative to t1) covering t0 .. t1 (ns), or None if it is missing,
    has a gap, or jumps."""
    if not poses:
        return None
    p = np.array([((ns - t1) * 1e-9, x, y, a) for ns, x, y, a in poses], np.float64)
    p = p[np.argsort(p[:, 0], kind="stable")]
    p = p[np.r_[True, np.diff(p[:, 0]) > 1e-6]]
    start = (t0 - t1) * 1e-9
    if p[0, 0] > start or p[-1, 0] < -MAX_LAG_S:
        return None
    a = max(0, np.searchsorted(p[:, 0], start, side="right") - 1)
    b = min(len(p), np.searchsorted(p[:, 0], 0.0) + 1)
    p = p[a:b]
    p[:, 3] = np.unwrap(p[:, 3])
    d = np.diff(p, axis=0)
    if len(d) and (d[:, 0].max() > MAX_GAP_S
                   or (np.hypot(d[:, 1], d[:, 2]) > MAX_SPEED * d[:, 0] + 0.02).any()
                   or (np.abs(d[:, 3]) > MAX_TURN * d[:, 0] + 0.02).any()):
        return None
    return p


def depth_motion(poses, depth_ns, ref_ns, dt):
    """Robot pose at the depth image time, in the robot frame at ref_ns (3 x 3), or None = do not use depth."""
    if dt is None:
        p = _track(poses, min(depth_ns, ref_ns) - int(STILL_S * 1e9), max(depth_ns, ref_ns))
        if p is None:
            return None
        still = (np.hypot(p[:, 1] - p[-1, 1], p[:, 2] - p[-1, 2]).max() < STILL_M
                 and np.abs(_wrap(p[:, 3] - p[-1, 3])).max() < STILL_RAD)
        return np.eye(3) if still else None
    img_ns = depth_ns + int(round(dt * 1e9))
    end = max(img_ns, ref_ns)
    p = _track(poses, min(img_ns, ref_ns), end)
    if p is None:
        return None
    at = lambda ns: _se2(*(np.interp((ns - end) * 1e-9, p[:, 0], p[:, k]) for k in (1, 2, 3)))
    return np.linalg.inv(at(ref_ns)) @ at(img_ns)


def depth_to_grid(depth_m, motion, rig):
    """Depth image (metres, 1280 x 720) + robot motion -> 64 x 64 grid, the same steps as V3's training data:
    free / occupied from the camera position at image time, cells in the robot frame at the LiDAR time.
    0.5 = outside the view, or a bearing where < 30% of the depth pixels are valid (glass, too close)."""
    global _occ
    from robo_project.ml.fusion.lidar_local_occ import RangeLocalOcc
    if _occ is None:
        o = RangeLocalOcc(N, EXTENT, BAND[0], BAND[1], MAX_DEPTH, fov=HFOV, min_range=0.3)
        _occ = (o, o.cell_x.copy(), o.cell_y.copy())
    occ, cx0, cy0 = _occ
    lid = rig["lidar"]
    T = np.array([float(lid.get("x", 0.0)), float(lid.get("y", 0.0)), float(lid["height"])]) + CAM_FROM_LIDAR
    d = np.nan_to_num(np.asarray(depth_m, np.float32)[::2, ::2], nan=0.0, posinf=0.0, neginf=0.0)
    d = np.rint(d * 1000.0)                                    # mm, as in the recordings
    h, w = d.shape
    f, (vv, uu) = (w / 2) / math.tan(HFOV / 2), np.mgrid[:h, :w]
    ok = (d > 300) & (d < MAX_DEPTH * 1000)
    q = d[ok] / 1000.0
    ray = np.stack([(uu[ok] - (w - 1) / 2) / f * q, (vv[ok] - (h - 1) / 2) / f * q, q], axis=1)
    p = ray @ CAM_ROT.T + T
    inv = np.linalg.inv(motion)
    occ.cell_x = inv[0, 0] * cx0 + inv[0, 1] * cy0 + inv[0, 2]  # grid cells seen from the image-time robot
    occ.cell_y = inv[1, 0] * cx0 + inv[1, 1] * cy0 + inv[1, 2]
    g = occ.compute(p, (T[0], T[1]))[0]
    # bearings (whole degrees) with too few valid pixels are unknown
    col = np.degrees(np.arctan2(-(np.arange(w) - (w - 1) / 2), f)).round().astype(int)
    valid = ((d > 0) & (d < 65535)).mean(axis=0)
    seen = np.zeros(361)
    for a in np.unique(col):
        seen[a + 180] = valid[col == a].mean()
    cell = np.degrees(np.arctan2(occ.cell_y - T[1], occ.cell_x - T[0])).round().astype(int)
    g[seen[cell + 180] < MIN_VALID] = 0.5
    return g.astype(np.float32)


def vinebot_depth_grid(depth_m, depth_ns, ref_ns, poses, rig):
    """For fusion_obstacle_node. depth_ns = depth stamp, ref_ns = stamp of the LiDAR scan used (or of the front
    image if there is none), poses = the node's odometry (ns, x, y, yaw).
    -> depth grid, or None (= unknown) if depth cannot be trusted for this frame."""
    if depth_m.shape != SHAPE:
        _note("shape", f"NOT USED, image is {depth_m.shape[1]} x {depth_m.shape[0]}; the calibration needs "
                       f"{SHAPE[1]} x {SHAPE[0]} depth aligned to colour")
        return None
    dt = depth_dt()
    motion = depth_motion(poses, depth_ns, ref_ns, dt)
    if motion is None:
        _note("off", "skipped for a frame: " + ("robot moving, or no continuous odometry for the last second"
              if dt is None else "no continuous odometry between image and LiDAR time") + " (said only once)")
        return None
    _note("on", "IN USE for a frame (said only once)")
    return depth_to_grid(depth_m, motion, rig)
