#!/usr/bin/env python3
"""
Hand-drawn map (photo of a sketch) -> metric occupancy map, for ANY sketch and ANY room size.

Why: the old loader shrank the phone photo to 20 % and called every pixel 0.02 m. The map size in metres then
came from the phone camera's resolution, not from the room: every sketch became 20.48 x 15.36 m, whether it
showed a 10 m room or a 100 m hall. Here the real size comes from a small YAML file per sketch.

Sketch YAML (config/sketches/<name>.yaml; see config/sketches/TEMPLATE.yaml for all options):

  image: sketch_map_imr_lab8.jpeg     # in src/resources/, next to the YAML, or an absolute path
  # --- the real size: give exactly ONE of these ---
  room_width_m: 10.0                  # inner width of the drawn room (wall to wall, along the image x axis)
  # room_height_m: 8.0                #   optional: inner height, if x and y were drawn with different scales
  # image_width_m: 20.48              # real width covered by the whole (rectified) photo
  # scale_points: [[x1, y1], [x2, y2]]   # two pixels in the ORIGINAL photo ...
  # scale_distance_m: 5.0                #   ... and their real distance
  # scale_ratio: 500                  # drawing scale 1:500 (needs paper_corners, so the paper size is known)
  resolution: auto                    # m per map cell; auto = 0.02 m or coarser for big rooms (<= ~800 cells)
  threshold: 150                      # 0-255 grey level: brighter = paper (free); auto = Otsu
  paper_corners: none                 # none | auto | [[x,y] x 4] in the original photo -> removes perspective
  crop: true                          # cut the map to the drawn room (+ crop_margin_m)
  shift_m: [0, 0]                     # move the map in the 'map' frame (default: map centre at (0, 0))

Processing (all drawing-related steps are done on a fixed-size working image, so the result does not depend on
the phone's camera resolution):
  1. read the photo in grey; optionally remove the perspective using the 4 paper corners
  2. working image: longest side work_size_px (1024)
  3. threshold: paper = free, pen = wall; close pen-stroke gaps (close_gaps_px); keep the largest free area
  4. metres per working pixel from the YAML size
  5. resample to the map resolution (thin walls are kept: a cell is a wall if it is partly covered by pen)
  6. crop to the room (+ margin)

Check a sketch before using it (writes a preview with a 1 m / 10 m grid and prints the size):
  python3 -m robo_project.common.sketch_map src/robo_project/config/sketches/imr_lab8.yaml --preview /tmp/p.png
"""
import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULTS = dict(
    image=None,
    room_width_m=None, room_height_m=None,
    image_width_m=None, image_height_m=None,
    scale_points=None, scale_distance_m=None,
    scale_ratio=None,
    resolution="auto",
    max_cells=800,
    threshold=150,
    paper_corners="none",
    paper_size_mm=[210.0, 297.0],
    work_size_px=1024,
    close_gaps_px=9,
    crop=True,
    crop_margin_m=1.0,
    shift_m=[0.0, 0.0],
)


@dataclass
class SketchMap:
    free: np.ndarray            # H x W uint8, 1 = free, 0 = wall / outside; IMAGE row order (row 0 = top = max y)
    resolution: float           # m per cell
    m_per_px: tuple             # (x, y) metres per working-image pixel
    work_shape: tuple           # working image (h, w)
    source: str
    shift: tuple = (0.0, 0.0)  # m added to the map origin (map centre at (0, 0) + shift)
    notes: list = field(default_factory=list)

    @property
    def size_m(self):
        return self.free.shape[1] * self.resolution, self.free.shape[0] * self.resolution


def resources_dirs(start: Path):
    """src/resources/ of the workspace this file lives in (works from src/ and from install/)."""
    out = []
    for parent in [start] + list(start.parents):
        cand = parent / "src" / "resources"
        if cand.is_dir():
            out.append(cand)
    return out


def find_file(name: str, yaml_dir: Path) -> Path:
    p = Path(name).expanduser()
    if p.is_absolute():
        return p
    for base in [yaml_dir] + resources_dirs(yaml_dir) + resources_dirs(Path(__file__).resolve()):
        if (base / p).exists():
            return base / p
    raise FileNotFoundError(f"sketch image '{name}' not found next to the YAML or in src/resources/")


def sketches_dir() -> Path:
    """config/sketches/ (source tree or installed share)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        for cand in (parent / "config" / "sketches", parent / "src" / "robo_project" / "config" / "sketches",
                     parent / "share" / "robo_project" / "config" / "sketches"):
            if cand.is_dir():
                return cand
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("robo_project")) / "config" / "sketches"
    except Exception:
        return here.parent.parent / "config" / "sketches"


def resolve_sketch_yaml(name_or_path: str) -> Path:
    """'imr_lab8', 'imr_lab8.yaml' or a path -> the YAML file."""
    p = Path(name_or_path).expanduser()
    if p.exists():
        return p.resolve()
    d = sketches_dir()
    for cand in (d / name_or_path, d / (name_or_path + ".yaml")):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"sketch config '{name_or_path}' not found (looked in {d})")


def load_config(path: Path) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    if not cfg["image"]:
        raise ValueError(f"{path}: 'image' is missing")
    given = [k for k in ("room_width_m", "image_width_m", "scale_points", "scale_ratio") if cfg[k] is not None]
    if len(given) != 1:
        raise ValueError(f"{path}: give exactly ONE real size (room_width_m, image_width_m, scale_points + "
                         f"scale_distance_m, or scale_ratio); got {given or 'none'}")
    if cfg["scale_points"] is not None and not cfg["scale_distance_m"]:
        raise ValueError(f"{path}: scale_points needs scale_distance_m")
    return cfg


# ── perspective ──────────────────────────────────────────────────────────────
def order_corners(pts) -> np.ndarray:
    """4 points -> top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def detect_paper_corners(grey: np.ndarray):
    """The sheet of paper = the largest bright 4-sided shape in the photo (None if not found)."""
    scale = 1000.0 / max(grey.shape)
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, bright = cv2.threshold(cv2.GaussianBlur(small, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < 0.2 * small.size:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2) / scale)
    return None


# ── main processing ──────────────────────────────────────────────────────────
def keep_largest(free: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    if n <= 1:
        return free.astype(np.uint8)
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def process(cfg: dict, yaml_dir: Path) -> SketchMap:
    notes = []
    src = find_file(cfg["image"], yaml_dir)
    grey = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise FileNotFoundError(f"cannot read {src}")
    work = int(cfg["work_size_px"])
    H_total = np.eye(3)
    paper_mm_per_px = None

    corners = cfg["paper_corners"]
    if isinstance(corners, str) and corners.lower() == "auto":
        corners = detect_paper_corners(grey)
        if corners is None:
            raise ValueError("paper_corners: auto - no sheet of paper found in the photo; give the 4 corners "
                             "by hand or use paper_corners: none")
        notes.append(f"paper corners found: {np.round(corners).astype(int).tolist()}")
    elif isinstance(corners, str) and corners.lower() == "none":
        corners = None
    if corners is not None:
        c = order_corners(corners)
        w_px = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
        h_px = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
        short_mm, long_mm = sorted(float(v) for v in cfg["paper_size_mm"])
        w_mm, h_mm = (long_mm, short_mm) if w_px >= h_px else (short_mm, long_mm)
        k = work / max(w_mm, h_mm)
        W, H = int(round(w_mm * k)), int(round(h_mm * k))
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
        H_total = cv2.getPerspectiveTransform(c, dst).astype(np.float64)
        img = cv2.warpPerspective(grey, H_total, (W, H), flags=cv2.INTER_AREA, borderValue=255)
        paper_mm_per_px = 1.0 / k
    else:
        s = work / max(grey.shape)
        size = (int(grey.shape[1] * s), int(grey.shape[0] * s))
        img = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        H_total = np.diag([s, s, 1.0])

    # paper = free, pen = wall
    thr = cfg["threshold"]
    if isinstance(thr, str) and thr.lower() == "auto":
        t, binary = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        notes.append(f"threshold auto (Otsu) = {t:.0f}")
    else:
        _, binary = cv2.threshold(img, float(thr), 1, cv2.THRESH_BINARY)
    walls = (binary == 0).astype(np.uint8)
    k = int(cfg["close_gaps_px"])
    if k > 1:
        walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    free = keep_largest(1 - walls)
    if free.sum() < 0.01 * free.size:
        raise ValueError("almost no free space found: check 'threshold' (pen must be darker than the paper)")

    # metres per working pixel
    if cfg["image_width_m"] is not None:
        sx = float(cfg["image_width_m"]) / img.shape[1]
        sy = float(cfg["image_height_m"]) / img.shape[0] if cfg["image_height_m"] else sx
    elif cfg["room_width_m"] is not None:
        cols, rows = np.nonzero(free.any(0))[0], np.nonzero(free.any(1))[0]
        w_px, h_px = cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
        sx = float(cfg["room_width_m"]) / w_px
        sy = float(cfg["room_height_m"]) / h_px if cfg["room_height_m"] else sx
        notes.append(f"drawn room {w_px} x {h_px} px on the working image")
    elif cfg["scale_points"] is not None:
        p = np.asarray(cfg["scale_points"], np.float64).reshape(2, 2)
        q = cv2.perspectiveTransform(p.reshape(1, 2, 2), H_total).reshape(2, 2)
        d = float(np.linalg.norm(q[1] - q[0]))
        if d < 5:
            raise ValueError("scale_points are too close together")
        sx = sy = float(cfg["scale_distance_m"]) / d
    else:
        if paper_mm_per_px is None:
            raise ValueError("scale_ratio needs paper_corners (auto or 4 points) so the paper size is known")
        sx = sy = paper_mm_per_px / 1000.0 * float(cfg["scale_ratio"])

    # map resolution
    res = cfg["resolution"]
    if isinstance(res, str) and res.lower() == "auto":
        cols, rows = np.nonzero(free.any(0))[0], np.nonzero(free.any(1))[0]
        longest = max((cols[-1] - cols[0] + 1) * sx, (rows[-1] - rows[0] + 1) * sy)
        res = max(0.02, math.ceil(longest / float(cfg["max_cells"]) * 100) / 100)
    res = float(res)

    # resample the working image to the map resolution
    if abs(sx / res - 1) > 1e-9 or abs(sy / res - 1) > 1e-9:
        new = (max(1, int(round(img.shape[1] * sx / res))), max(1, int(round(img.shape[0] * sy / res))))
        wall_f = (1 - free).astype(np.float32)
        if new[0] < img.shape[1]:          # shrinking: a cell is wall if pen covers a noticeable part of it
            wall_f = cv2.resize(wall_f, new, interpolation=cv2.INTER_AREA)
            free = keep_largest(wall_f < 0.25)
        else:
            free = keep_largest(cv2.resize(wall_f, new, interpolation=cv2.INTER_NEAREST) < 0.5)

    if cfg["crop"]:
        cols, rows = np.nonzero(free.any(0))[0], np.nonzero(free.any(1))[0]
        m = int(math.ceil(float(cfg["crop_margin_m"]) / res))
        r0, r1, c0, c1 = rows[0] - m, rows[-1] + 1 + m, cols[0] - m, cols[-1] + 1 + m
        pad = max(0, -r0, -c0, r1 - free.shape[0], c1 - free.shape[1])
        if pad:
            free = cv2.copyMakeBorder(free, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            r0, r1, c0, c1 = r0 + pad, r1 + pad, c0 + pad, c1 + pad
        free = free[r0:r1, c0:c1]

    if abs(sx - sy) > 0.02 * sx:
        notes.append(f"x and y scales differ: {sx * 100:.2f} vs {sy * 100:.2f} cm per working pixel")
    return SketchMap(free=np.ascontiguousarray(free, np.uint8), resolution=res, m_per_px=(sx, sy),
                     work_shape=img.shape, source=str(src),
                     shift=(float(cfg['shift_m'][0]), float(cfg['shift_m'][1])), notes=notes)


def load_sketch(name_or_path: str) -> SketchMap:
    path = resolve_sketch_yaml(name_or_path)
    return process(load_config(path), path.parent)


def preview(sm: SketchMap, out: str):
    """Map image with a metric grid: thin lines every 1 m (or 10 m for big maps), thick every 5x."""
    img = cv2.cvtColor((sm.free * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    k = max(1, int(math.ceil(900 / max(img.shape[:2]))))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    w_m, h_m = sm.size_m
    step = 1.0 if max(w_m, h_m) <= 40 else 10.0
    px = step / sm.resolution * k
    for i in range(int(w_m / step) + 1):
        cv2.line(img, (int(i * px), 0), (int(i * px), img.shape[0]), (0, 160, 255) if i % 5 else (0, 0, 255), 1)
    for i in range(int(h_m / step) + 1):
        y = img.shape[0] - int(i * px)
        cv2.line(img, (0, y), (img.shape[1], y), (0, 160, 255) if i % 5 else (0, 0, 255), 1)
    cv2.putText(img, f"{w_m:.1f} x {h_m:.1f} m, {sm.resolution} m/cell, grid {step:g} m", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.imwrite(out, img)


def main():
    ap = argparse.ArgumentParser(description="Process a hand-drawn map and show its real size.")
    ap.add_argument("sketch", help="sketch YAML (name in config/sketches/ or a path)")
    ap.add_argument("--preview", help="write a preview PNG with a metric grid")
    a = ap.parse_args()
    sm = load_sketch(a.sketch)
    w_m, h_m = sm.size_m
    free_m = sm.free.sum() * sm.resolution ** 2
    print(f"source      {sm.source}")
    print(f"map         {sm.free.shape[1]} x {sm.free.shape[0]} cells @ {sm.resolution} m = {w_m:.2f} x {h_m:.2f} m")
    print(f"scale       {sm.m_per_px[0] * 100:.2f} x {sm.m_per_px[1] * 100:.2f} cm per working pixel "
          f"(working image {sm.work_shape[1]} x {sm.work_shape[0]})")
    print(f"free area   {free_m:.1f} m^2")
    if any(sm.shift):
        print(f"shift       map centre at ({sm.shift[0]:+.3f}, {sm.shift[1]:+.3f}) m in the 'map' frame")
    for n in sm.notes:
        print(f"note        {n}")
    if a.preview:
        preview(sm, a.preview)
        print(f"preview     {a.preview}")


if __name__ == "__main__":
    main()
