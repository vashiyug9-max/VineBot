#!/usr/bin/env python3
"""
Stationary global localization on the hand-drawn map: WHERE is the robot, from ONE look around, without moving.

The robot stands still and looks around once (Livox Mid-360: 360 deg; 4 cameras -> ML local grid). That view is
matched against the whole sketch at every position and heading; the best match is the robot's pose.

  observation (robot frame)                      sketch (/map)
    occupied points  (LiDAR wall returns,          likelihood field: high near a drawn wall, falling off with
                      ML obstacle cells)             the sketch inaccuracy sigma_occ (drawings are ~0.3-1 m off)
    free points      (along each LiDAR ray up      "inside the room" field: 1 well inside the drawn free area,
                      to its hit, ML free cells)     0 in walls / outside the drawing (blurred by sigma_free)

  score(x, y, yaw) = weighted mean of  field_occ(occupied points)  and  field_free(free points)   in [0, 1]

Search (coarse to fine, exhaustive - no starting guess):
  1. every heading in yaw_step_deg steps: the rotated observation is rasterised into a kernel and correlated with
     both fields over the whole map at search_res (cv2.filter2D, FFT for big kernels) -> a score for every cell
  2. local maxima of all headings -> distinct hypotheses (non-maximum suppression in x, y and heading)
  3. the best hypotheses are refined at the full map resolution: position, heading (0.5 deg) and the
     drawing's scale (scales, e.g. 0.9 ... 1.1: hand drawings are never exactly to scale)

Decision (never guess): ACCEPT only if the best score is high enough AND clearly better than the best DIFFERENT
hypothesis (margin). Otherwise AMBIGUOUS (e.g. symmetric room: two places look the same) or NO MATCH, with the
candidate list - nothing should drive then.

No ROS imports: used by localization/stationary_localizer_node.py and by the offline test tools.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Hypothesis:
    x: float
    y: float
    yaw: float
    score: float
    scale: float = 1.0
    occ_fit: float = 0.0      # mean field_occ of the occupied points (how well walls line up)
    free_fit: float = 0.0     # mean field_free of the free points (how much "seen free" is inside the room)

    def dist(self, o):
        return math.hypot(self.x - o.x, self.y - o.y)

    def dyaw(self, o):
        return abs(math.atan2(math.sin(self.yaw - o.yaw), math.cos(self.yaw - o.yaw)))


@dataclass
class Result:
    status: str               # LOCALIZED | AMBIGUOUS | NO_MATCH | NO_DATA
    best: Hypothesis = None
    hypotheses: list = None
    margin: float = 0.0       # best score - score of the best DIFFERENT place (rival)
    rival: Hypothesis = None  # best hypothesis > ambig_xy m or > ambig_yaw deg away from the best
    reason: str = ""
    seconds: float = 0.0


# ── observation helpers ─────────────────────────────────────────────────────
def voxel_xy(p, res):
    if len(p) == 0:
        return p.reshape(0, 2)
    k = np.floor(p / res).astype(np.int64)
    _, idx = np.unique(k[:, 0] * 2_000_003 + k[:, 1], return_index=True)
    return p[idx]


def lidar_observation(pts_base, lidar_xy=(0.0, 0.0), band=(0.3, 2.0), res=0.10, max_range=15.0,
                      free_stop=0.25, n_bearings=720):
    """LiDAR points in base_footprint (N x 3: x forward, y left, z up from the floor)
       -> occupied points (wall-height returns) and free points (along each ray up to its nearest return).
    band: heights counted as walls. Low clutter (chairs, tables) is mostly below 0.75 m - sketches do not show it."""
    pts = np.asarray(pts_base, np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    z = pts[:, 2]
    p = pts[(z >= band[0]) & (z <= band[1]) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])][:, :2]
    ox, oy = float(lidar_xy[0]), float(lidar_xy[1])
    r = np.hypot(p[:, 0] - ox, p[:, 1] - oy)
    keep = (r > 0.3) & (r <= max_range)
    p, r = p[keep], r[keep]
    occ = voxel_xy(p, res)
    # free space: per bearing, from the sensor up to (nearest return - free_stop)
    a = np.arctan2(p[:, 1] - oy, p[:, 0] - ox)
    b = ((a + np.pi) / (2 * np.pi) * n_bearings).astype(int) % n_bearings
    near = np.full(n_bearings, np.inf)
    np.minimum.at(near, b, r)
    free = []
    for i in np.nonzero(np.isfinite(near))[0]:
        L = near[i] - free_stop
        if L <= 0.3:
            continue
        ang = (i + 0.5) / n_bearings * 2 * np.pi - np.pi
        d = np.arange(0.3, L, res)
        free.append(np.column_stack([ox + d * math.cos(ang), oy + d * math.sin(ang)]))
    free = voxel_xy(np.concatenate(free), res) if free else np.zeros((0, 2))
    return occ, free


def grid_observation(grid, origin_xy, cell, occ_min=65, free_max=35, res=0.10):
    """ML local grid (OccupancyGrid layout: rows = +y (left), cols = +x (forward), 0..100, -1 unknown) in
    base_footprint -> occupied / free points."""
    g = np.asarray(grid, np.float32)
    iy, ix = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    fx = origin_xy[0] + (ix + 0.5) * cell
    ly = origin_xy[1] + (iy + 0.5) * cell
    occ = np.column_stack([fx[g >= occ_min], ly[g >= occ_min]])
    fr = (g >= 0) & (g <= free_max)
    free = np.column_stack([fx[fr], ly[fr]])
    return voxel_xy(occ, res), voxel_xy(free, res)


# ── the localizer ───────────────────────────────────────────────────────────
class GlobalLocalizer:
    def __init__(self, occ, origin_xy, res, sigma_occ=0.35, sigma_free=0.25, free_weight=0.5,
                 search_res="auto", yaw_step_deg=2.0, scales=(0.96, 1.0, 1.04), scale_penalty=0.5,
                 min_score=0.65, min_margin=0.06, nms_xy=1.0, nms_yaw_deg=30.0, ambig_xy=2.0, ambig_yaw_deg=45.0,
                 n_refine=8, max_points=2500, seed=0):
        """occ: H x W bool, True = wall / outside, in ROS row order (row 0 = smallest y), cell size res (m),
        origin_xy = metric position of cell (0, 0)'s corner - exactly the /map message."""
        self.occ = np.asarray(occ, bool)
        self.origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.res = float(res)
        h, w = self.occ.shape
        if search_res == "auto":     # keep the coarse search map at <= ~400 cells per side
            search_res = max(0.10, math.ceil(max(h, w) * self.res / 400 * 100) / 100)
        self.sres = max(float(search_res), self.res)
        self.sigma_occ, self.sigma_free, self.free_weight = sigma_occ, sigma_free, free_weight
        self.yaw_step = math.radians(yaw_step_deg)
        # the sketch's size is known (YAML) to a few %: each view may differ by these factors, at a small cost
        # (scale_penalty x |scale - 1| off the score) so a wrong place cannot fit by bending the scale.
        # For a sketch of unknown size use a wide range, e.g. scales=(0.8, 0.9, 1.0, 1.1, 1.2).
        self.scales = tuple(scales) if scales else (1.0,)
        self.scale_penalty = float(scale_penalty)
        self.min_score, self.min_margin = min_score, min_margin
        self.nms_xy, self.nms_yaw = nms_xy, math.radians(nms_yaw_deg)
        # a rival = a really different place: hypotheses closer than this are the same place, slightly shifted
        # (a sketch is ~0.5-1 m off), and are not a reason to doubt the result
        self.ambig_xy, self.ambig_yaw = ambig_xy, math.radians(ambig_yaw_deg)
        self.n_refine, self.max_points = n_refine, max_points
        self.rng = np.random.default_rng(seed)
        self._prior = None
        self.fine = self._fields(self.occ, self.res)
        k = self.sres / self.res
        occ_c = cv2.resize(self.occ.astype(np.float32), (max(1, round(w / k)), max(1, round(h / k))),
                           interpolation=cv2.INTER_AREA) > 0.2 if k > 1 else self.occ
        self.coarse = self._fields(occ_c, self.sres)
        self.coarse_shape = occ_c.shape

    def _fields(self, occ, res):
        """field_occ: exp(-d^2 / 2 sigma^2), d = distance to the nearest wall EDGE (cells of a wall next to free
        space: points deep inside the black 'outside' area do not count as walls). field_free: blurred free."""
        free = (~occ).astype(np.uint8)
        edge = occ & (cv2.dilate(free, np.ones((3, 3), np.uint8)) > 0)
        d = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) * res
        f_occ = np.exp(-0.5 * (d / self.sigma_occ) ** 2).astype(np.float32)
        s = max(0.5, self.sigma_free / res)
        k = int(2 * round(3 * s) + 1)
        f_free = cv2.GaussianBlur(free.astype(np.float32), (k, k), s)
        return f_occ, f_free, free.astype(bool)

    # metric <-> cell (ROS row order)
    def _to_cell(self, x, y, res):
        return (np.asarray(x) - self.origin[0]) / res - 0.5, (np.asarray(y) - self.origin[1]) / res - 0.5

    def _sample(self, field, x, y, res):
        c, r = self._to_cell(x, y, res)
        c, r = np.asarray(c, np.float32).ravel(), np.asarray(r, np.float32).ravel()
        n = len(c)
        if n == 0:
            return np.zeros(0, np.float32)
        w = 4096                                   # cv2.remap needs < 32767 rows / cols: sample in a 2D block
        pad = (-n) % w
        c, r = np.pad(c, (0, pad), constant_values=-1e4), np.pad(r, (0, pad), constant_values=-1e4)
        out = cv2.remap(field, c.reshape(-1, w), r.reshape(-1, w), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return out.ravel()[:n]

    def _thin(self, p):
        if len(p) > self.max_points:
            p = p[self.rng.choice(len(p), self.max_points, replace=False)]
        return np.asarray(p, np.float64)

    def score_pose(self, occ_pts, free_pts, x, y, yaw, scale=1.0, fine=True):
        """Score of one pose (also used by the tests)."""
        f_occ, f_free, _ = self.fine if fine else self.coarse
        res = self.res if fine else self.sres
        c, s = math.cos(yaw), math.sin(yaw)
        tot, parts = 0.0, []
        for pts, field, wgt in ((occ_pts, f_occ, 1.0), (free_pts, f_free, self.free_weight)):
            if len(pts) == 0:
                parts.append(0.0)
                continue
            px, py = pts[:, 0] * scale, pts[:, 1] * scale
            v = self._sample(field, x + c * px - s * py, y + s * px + c * py, res).reshape(-1)
            parts.append(float(v.mean()))
        n_o, n_f = len(occ_pts), len(free_pts)
        wo, wf = (1.0 if n_o else 0.0), (self.free_weight if n_f else 0.0)
        tot = (wo * parts[0] + wf * parts[1]) / max(wo + wf, 1e-9)
        return tot, parts[0], parts[1]

    def localize(self, occ_pts, free_pts, yaw_prior=None, yaw_tol_deg=60.0) -> Result:
        """yaw_prior (rad, map frame, optional): rough heading from a compass (BNO055 magnetometer + the sketch's
        north_deg). Only headings within yaw_tol_deg of it are searched: this separates a room's symmetric
        twins (same view turned 180 deg), which LiDAR geometry alone cannot. Indoors a compass is often 20-30 deg
        off, so the tolerance is wide; the precise heading still comes from the LiDAR match."""
        import time
        t0 = time.monotonic()
        self._prior = None if yaw_prior is None else (float(yaw_prior), math.radians(yaw_tol_deg))
        occ_pts, free_pts = self._thin(np.asarray(occ_pts).reshape(-1, 2)), self._thin(np.asarray(free_pts).reshape(-1, 2))
        if len(occ_pts) < 20:
            return Result("NO_DATA", hypotheses=[], reason=f"only {len(occ_pts)} wall points seen",
                          seconds=time.monotonic() - t0)
        cands = self._coarse_search(occ_pts, free_pts)
        if not cands:
            return Result("NO_MATCH", hypotheses=[], reason="no candidate pose (no free sketch cell fits)",
                          seconds=time.monotonic() - t0)
        refined = [self._refine(h, occ_pts, free_pts) for h in cands[:self.n_refine]]
        if self._prior is not None:      # refinement may drift a little past the window edge: keep it inside
            refined = [h for h in refined if self._yaw_ok(h.yaw, extra=math.radians(5))] or refined
        refined.sort(key=lambda h: h.score, reverse=True)
        hyps = []
        for h in refined:                                      # distinct after refinement
            if all(h.dist(o) > self.nms_xy or h.dyaw(o) > self.nms_yaw for o in hyps):
                hyps.append(h)
        best = hyps[0]
        rivals = [h for h in hyps[1:] if h.dist(best) > self.ambig_xy or h.dyaw(best) > self.ambig_yaw]
        rival = rivals[0] if rivals else None
        margin = best.score - (rival.score if rival else 0.0)
        dt = time.monotonic() - t0
        if best.score < self.min_score:
            return Result("NO_MATCH", best, hyps, margin, rival, f"best score {best.score:.2f} < {self.min_score:.2f}: "
                          f"the view does not fit the sketch anywhere (wrong map / scale, or too few walls seen)", dt)
        if margin < self.min_margin:
            o = rival
            return Result("AMBIGUOUS", best, hyps, margin, rival,
                          f"2 places fit almost equally ({best.score:.3f} vs {o.score:.3f}): ({best.x:.1f}, {best.y:.1f}, "
                          f"{math.degrees(best.yaw):.0f} deg) and ({o.x:.1f}, {o.y:.1f}, {math.degrees(o.yaw):.0f} deg)", dt)
        return Result("LOCALIZED", best, hyps, margin, rival, "", dt)

    def _yaw_ok(self, yaw, extra=0.0):
        if self._prior is None:
            return True
        y0, tol = self._prior
        return abs(math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))) <= tol + extra

    def _coarse_search(self, occ_pts, free_pts):
        f_occ, f_free, free_c = self.coarse
        res = self.sres
        reach = float(max(np.hypot(*occ_pts.T).max(), np.hypot(*free_pts.T).max() if len(free_pts) else 0.0))
        reach *= max(self.scales)
        R = int(math.ceil(reach / res)) + 1
        size = 2 * R + 1
        # the robot itself must stand in the drawn free area (a little inside the boundary is fine)
        valid = cv2.GaussianBlur(free_c.astype(np.float32), (5, 5), 1.0) >= 0.5
        wo, wf = 1.0, (self.free_weight if len(free_pts) else 0.0)
        cands = []
        nyaw = int(round(2 * math.pi / self.yaw_step))
        for scale in ((1.0,) if len(self.scales) <= 3 else (min(self.scales), 1.0, max(self.scales))):
            for k in range(nyaw):
                yaw = -math.pi + k * self.yaw_step
                if not self._yaw_ok(yaw):
                    continue
                c, s = math.cos(yaw), math.sin(yaw)
                total = np.zeros(f_occ.shape, np.float32)
                for pts, field, wgt in ((occ_pts, f_occ, wo), (free_pts, f_free, wf)):
                    if len(pts) == 0 or wgt == 0:
                        continue
                    px, py = pts[:, 0] * scale, pts[:, 1] * scale
                    cx = np.rint((c * px - s * py) / res).astype(int) + R
                    cy = np.rint((s * px + c * py) / res).astype(int) + R
                    ker = np.zeros((size, size), np.float32)
                    np.add.at(ker, (cy, cx), 1.0)
                    ker /= len(pts)
                    # filter2D = correlation: out(r, c) = sum ker(i, j) field(r + i - R, c + j - R)
                    total += wgt * cv2.filter2D(field, cv2.CV_32F, ker, anchor=(R, R), borderType=cv2.BORDER_CONSTANT)
                total /= (wo + wf)
                total[~valid] = 0.0
                # local maxima of this heading
                peaks = (total >= cv2.dilate(total, np.ones((5, 5), np.uint8))) & (total > 0.2)
                rr, cc = np.nonzero(peaks)
                if len(rr) == 0:
                    continue
                top = np.argsort(total[rr, cc])[::-1][:4]
                for i in top:
                    x = self.origin[0] + (cc[i] + 0.5) * res
                    y = self.origin[1] + (rr[i] + 0.5) * res
                    cands.append(Hypothesis(x, y, yaw, float(total[rr[i], cc[i]]), scale))
        cands.sort(key=lambda h: h.score, reverse=True)
        out = []
        for h in cands:
            if all(h.dist(o) > self.nms_xy or h.dyaw(o) > self.nms_yaw for o in out):
                out.append(h)
            if len(out) >= 3 * self.n_refine:
                break
        return out

    def _refine(self, h, occ_pts, free_pts):
        """Local search around a coarse hypothesis at full resolution: shrinking steps in x, y, yaw and scale."""
        pen = lambda s: self.scale_penalty * abs(s - 1.0)
        best = (self.score_pose(occ_pts, free_pts, h.x, h.y, h.yaw, h.scale)[0] - pen(h.scale), h.x, h.y, h.yaw, h.scale)
        step_xy, step_yaw = self.sres, self.yaw_step
        scales = sorted(set(self.scales) | {h.scale})
        for _ in range(6):
            improved = True
            while improved:
                improved = False
                _, x0, y0, a0, s0 = best
                trials = [(x0 + dx, y0 + dy, a0 + da, s0) for dx in (-step_xy, 0, step_xy)
                          for dy in (-step_xy, 0, step_xy) for da in (-step_yaw, 0, step_yaw)]
                trials += [(x0, y0, a0, s) for s in scales if s != s0]
                for x, y, a, s in trials:
                    sc = self.score_pose(occ_pts, free_pts, x, y, a, s)[0] - pen(s)
                    if sc > best[0] + 1e-6:
                        best, improved = (sc, x, y, a, s), True
            step_xy, step_yaw = max(step_xy / 2, self.res / 2), max(step_yaw / 2, math.radians(0.25))
        sc, x, y, a, s = best
        _, fo, ff = self.score_pose(occ_pts, free_pts, x, y, a, s)
        return Hypothesis(x, y, float(wrap(a)), sc, s, fo, ff)
