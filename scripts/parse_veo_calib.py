#!/usr/bin/env python3
"""
parse_veo_calib.py — convert Veo's factory calibration JSON → match.json.

Veo publishes a per-match calibration blob (observed on the network tab
when loading a Veo match in the browser). It contains everything we'd
otherwise try to reconstruct by clicking: per-lens intrinsics (K),
per-lens 14-coefficient rational distortion (D), lens-to-rig extrinsics,
and a camera-to-world extrinsic that places the whole unit in the pitch
coordinate frame. Field dimensions are included too.

Given this, calibrate_lens.py (self-calibration from line straightness)
and calibrate_match.py (homography from clicked keypoints) are
unnecessary — we have direct access to the full chain. This script
consumes the JSON and writes match.json with:

  cameras.top  = left  lens  (top  half of 2048×2048 stacked video)
  cameras.bot  = right lens  (bot  half)

Each camera carries `lens` (model="rational", K, D, P_undistorted) and
an auto-fit homography `H` (fit by forward-projecting a dense grid of
pitch points through world→lens→K, then cv2.findHomography).

Coordinate conventions used here
--------------------------------
Veo's world frame has been verified empirically (by forward-projecting
the four pitch corners and comparing against Veo's own `selected_corners`
block, which agrees on horizontal placement):

  world X  = pitch length axis (goal to goal), ± field_length/2 at corners
  world Y  = gravity/down (pitch plane at Y = 0)
  world Z  = pitch width axis (sideline to sideline), ± field_width/2
  origin   = center spot, on the pitch plane

This script maps world → project_to_pitch's (x_m, y_m) convention as:
  x_m = world X  (along length)
  y_m = world Z  (across width)

Downstream (project_to_pitch.py) expects H : undistorted_pixel → (x_m, y_m).

Usage
-----
  python scripts/parse_veo_calib.py                 # reads data/calibration/veo_raw.json
  python scripts/parse_veo_calib.py --veo-json path/to/veo.json
  python scripts/parse_veo_calib.py --dry-run       # print parsed values, no write
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Veo JSON parsing
# ---------------------------------------------------------------------------

def _parse_mat(s: str, rows: int, cols: int) -> np.ndarray:
    vals = [float(x) for x in s.split(",")]
    if len(vals) != rows * cols:
        raise ValueError(
            f"expected {rows*cols} comma-separated values, got {len(vals)}"
        )
    return np.array(vals, dtype=np.float64).reshape(rows, cols)


@dataclass
class VeoCalib:
    field_length_m: float
    field_width_m: float
    camera2world: np.ndarray       # 4x4
    # Per-lens at NATIVE resolution (the frame the calibration was fit against)
    K_left_native:  np.ndarray
    D_left:         np.ndarray     # 14 coefs
    lens_left2camera: np.ndarray   # 4x4
    K_right_native: np.ndarray
    D_right:        np.ndarray     # 14 coefs
    lens_right2camera: np.ndarray  # 4x4
    selected_corners: dict         # optional — sanity-check reference

    @classmethod
    def from_json(cls, data: dict) -> "VeoCalib":
        align = data["alignment"]
        return cls(
            field_length_m=float(align["field_length"]),
            field_width_m=float(align["field_width"]),
            camera2world=_parse_mat(align["camera2world"], 4, 4),
            K_left_native=_parse_mat(align["intrinsic_left"], 3, 3),
            D_left=np.array([float(x) for x in align["distortion_left"].split(",")]),
            lens_left2camera=_parse_mat(align["lens_left2camera"], 4, 4),
            K_right_native=_parse_mat(align["intrinsic_right"], 3, 3),
            D_right=np.array([float(x) for x in align["distortion_right"].split(",")]),
            lens_right2camera=_parse_mat(align["lens_right2camera"], 4, 4),
            selected_corners=data.get("selected_corners", {}).get("corners_stacked", {}),
        )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def scale_K_uniform_cropped(
    K_native: np.ndarray,
    native_w: float, native_h: float,
    video_w: int, video_h: int,
) -> np.ndarray:
    """Scale a native-resolution K matrix to video resolution, assuming the
    video is a UNIFORM downsample followed by a symmetric vertical crop.

    Veo ships 4K (3840×2160) native frames per lens but streams 2:1 halves
    (2048×1024). Empirically, the pipeline is:

        native 3840×2160  →  uniform scale by s = video_w / native_w
                           → 2048×(2160·s) = 2048×1152
                           → symmetric vertical crop to 2048×1024

    This preserves radial symmetry (fx == fy in the video frame) which is
    required for the rational distortion model to apply without warping,
    and shifts cy by the cropped rows.  An earlier version of this script
    used a true anamorphic scale (different sx, sy) — that produced a K
    where fx ≠ fy and the undistorted preview still bowed because the
    distortion field became elliptical in pixel space.  See commit log.
    """
    s = video_w / native_w
    # How many rows the uniform-scaled native image has before cropping
    scaled_h = native_h * s
    crop_top = (scaled_h - video_h) / 2.0  # symmetric vertical crop
    K = K_native.copy()
    K[0, 0] *= s                    # fx
    K[1, 1] *= s                    # fy  (same scale)
    K[0, 2] *= s                    # cx
    K[1, 2] = K[1, 2] * s - crop_top  # cy: scale, then subtract cropped rows
    return K


# Backwards-compat alias so calling code and old notebooks keep working.
scale_K_anamorphic = scale_K_uniform_cropped


def world_to_lens(lens2camera: np.ndarray, camera2world: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Compose (R, t) such that X_lens = R @ X_world + t.

    Standard reading: lens2camera maps lens→camera, camera2world maps
    camera→world, so world→lens = inv(lens2camera) · inv(camera2world).

    IMPORTANT — Y-flip on the right lens
    ------------------------------------
    Veo's right-lens extrinsics use a lens-frame Y axis opposite to
    OpenCV's pinhole convention (Y down in the image).  Forward-projecting
    the 4 pitch corners against Veo's own `selected_corners` block gives
    a Y residual of ~400–450 px for the right lens if Y-flip is NOT
    applied, vs ~10–90 px if we negate X_lens[1] before dividing by Z.
    The left lens is fine as-is.  The cause is a convention mismatch in
    Veo's internal stitching pipeline, not something we can fix inside
    the rotation matrix (cv2.Rodrigues won't accept diag(1,-1,1)·R
    because that rotation is improper, det = -1).  So the Y-flip is
    applied at projection time as `yflip=True` on `project_{un,}distorted`
    for the right lens.
    """
    W2L = np.linalg.inv(lens2camera) @ np.linalg.inv(camera2world)
    return W2L[:3, :3], W2L[:3, 3]


def _rational_distort(x_n: float, y_n: float, D: np.ndarray
                      ) -> tuple[float, float]:
    """Apply OpenCV's 14-coef rational distortion model to one normalized
    camera-ray coord.

    Coefs: [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y].
    Veo ships 14 coefs, of which k4..k6 (the denominator terms) are the
    thing that makes the rational model work at fisheye FOVs — the plain
    Brown-Conrady model would blow up past ~90°.  The thin-prism (s1..s4)
    and tilt (tau_x, tau_y) terms are almost always zero in practice; we
    ignore them here, matching cv2.projectPoints' behavior when they're 0.
    """
    D = np.asarray(D, dtype=np.float64).ravel()
    k1 = D[0]; k2 = D[1]; p1 = D[2]; p2 = D[3]
    k3 = D[4] if D.size > 4 else 0.0
    k4 = D[5] if D.size > 5 else 0.0
    k5 = D[6] if D.size > 6 else 0.0
    k6 = D[7] if D.size > 7 else 0.0
    r2 = x_n * x_n + y_n * y_n
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    x_d = x_n * radial + 2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n)
    y_d = y_n * radial + p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n
    return float(x_d), float(y_d)


def project_undistorted(X_world: np.ndarray, R: np.ndarray, t: np.ndarray,
                        K: np.ndarray, yflip: bool = False,
                        ) -> tuple[float, float] | None:
    """Project world → lens normalized coords → pixel via K (NO distortion).

    Returns None if the point is at or behind the lens plane (Z_lens <= 0).
    We skip distortion here because the downstream pipeline applies it at
    inference time: detections are in DISTORTED pixel coords, undistorted
    via (K, D) into the *same K frame*, then mapped through H to meters.
    So H must be fit on UNDISTORTED pixel coords — exactly what you get by
    projecting world → (x_n, y_n) → K without the D step.

    If `yflip`, negate X_lens[1] after applying (R, t) — this is the fix
    for Veo's right lens (see `world_to_lens` docstring).
    """
    X_l = R @ X_world + t
    if yflip:
        X_l = np.array([X_l[0], -X_l[1], X_l[2]])
    if X_l[2] <= 1e-3:
        return None
    x_n = X_l[0] / X_l[2]
    y_n = X_l[1] / X_l[2]
    u = K[0, 0] * x_n + K[0, 2]
    v = K[1, 1] * y_n + K[1, 2]
    return float(u), float(v)


def project_distorted(X_world: np.ndarray, R: np.ndarray, t: np.ndarray,
                      K: np.ndarray, D: np.ndarray,
                      yflip: bool = False,
                      ) -> tuple[float, float] | None:
    """World → pixel WITH distortion (for sanity-checking against Veo's own
    selected_corners, which reference the raw distorted image).

    Done manually instead of via cv2.projectPoints so we can handle the
    right-lens Y-flip.  Flipping Y in the lens frame makes the effective
    rotation diag(1,-1,1)·R improper (det=-1), which cv2.Rodrigues
    rejects.  Applying the flip directly on X_lens and then running the
    rational model + K ourselves sidesteps that restriction.
    """
    X_l = R @ X_world + t
    if yflip:
        X_l = np.array([X_l[0], -X_l[1], X_l[2]])
    if X_l[2] <= 1e-3:
        return None
    x_n = X_l[0] / X_l[2]
    y_n = X_l[1] / X_l[2]
    x_d, y_d = _rational_distort(x_n, y_n, D)
    u = K[0, 0] * x_d + K[0, 2]
    v = K[1, 1] * y_d + K[1, 2]
    return float(u), float(v)


# ---------------------------------------------------------------------------
# Homography fitting
# ---------------------------------------------------------------------------

def build_homography_for_lens(
    veo: VeoCalib,
    which: str,                # "left" | "right"
    video_w: int, video_h: int,
    grid_nx: int = 21,
    grid_ny: int = 13,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit H for one lens by forward-projecting a grid of pitch points.

    Returns (K_scaled, H, n_points_used, max_residual_px).

    Strategy
    --------
    1. Build a dense (grid_nx × grid_ny) grid over the pitch plane in world
       coords (Y = 0, X spans length, Z spans width).
    2. Project each via world → lens → K (no distortion) → (u, v).
    3. Keep points that (a) are in front of the lens and (b) land inside
       the 2048×1024 per-half video frame.
    4. cv2.findHomography(pixel, pitch) — gives H : undistorted_pixel → meters.

    The grid is generated at 5 m resolution (21 × 13 over 105 × 65) — dense
    enough for a stable RANSAC fit with a few hundred inliers per lens,
    without being so dense that outliers dominate.
    """
    if which == "left":
        K_native = veo.K_left_native
        lens2cam = veo.lens_left2camera
    elif which == "right":
        K_native = veo.K_right_native
        lens2cam = veo.lens_right2camera
    else:
        raise ValueError(which)

    # Veo natively shoots 4K (3840×2160) per lens and symmetrically crops the
    # vertical to produce 2:1 per-half video (2048×1024 per lens, stacked to
    # 2048×2048). We DO NOT infer native size from 2·cx × 2·cy — the principal
    # point isn't perfectly centered, and the earlier 2·cx inference produced
    # an anamorphic K that under-corrected distortion in the undistorted
    # preview (touchlines still bowed). Using uniform 3840×2160 → 2048 with a
    # symmetric vertical crop gives fx == fy, which the rational distortion
    # model needs for radially symmetric undistortion.
    native_w = 3840.0
    native_h = 2160.0
    K_v = scale_K_uniform_cropped(K_native, native_w, native_h, video_w, video_h)
    R, t = world_to_lens(lens2cam, veo.camera2world)

    # Right lens needs lens-frame Y negated — see world_to_lens docstring.
    yflip = (which == "right")

    L = veo.field_length_m / 2.0
    W = veo.field_width_m / 2.0
    xs = np.linspace(-L, L, grid_nx)
    zs = np.linspace(-W, W, grid_ny)

    pix_pts: list[list[float]] = []
    pitch_pts: list[list[float]] = []

    for x_m in xs:
        for z_m in zs:
            X_w = np.array([x_m, 0.0, z_m])
            uv = project_undistorted(X_w, R, t, K_v, yflip=yflip)
            if uv is None:
                continue
            u, v = uv
            # Allow some margin outside the frame so the homography is well
            # constrained near the edges.
            if not (-50 <= u <= video_w + 50 and -50 <= v <= video_h + 50):
                continue
            pix_pts.append([u, v])
            # project_to_pitch convention: x_m along length, y_m across width
            pitch_pts.append([x_m, z_m])

    if len(pix_pts) < 8:
        raise RuntimeError(
            f"[{which}] only {len(pix_pts)} valid grid points — lens may not "
            f"see enough of the pitch. Check lens2camera / camera2world."
        )

    pix = np.array(pix_pts, dtype=np.float32)
    pitch = np.array(pitch_pts, dtype=np.float32)
    H, mask = cv2.findHomography(pix, pitch, method=cv2.RANSAC,
                                 ransacReprojThreshold=0.5)
    if H is None:
        raise RuntimeError(f"[{which}] cv2.findHomography returned None")

    # Residuals: how well does H fit the (pixel, pitch) correspondences?
    # Project each pixel through H and compare against known pitch coord.
    proj = cv2.perspectiveTransform(pix.reshape(-1, 1, 2), H).reshape(-1, 2)
    residuals_m = np.linalg.norm(proj - pitch, axis=1)
    return K_v, H, int(len(pix_pts)), float(residuals_m.max())


# ---------------------------------------------------------------------------
# Sanity check against Veo's own selected_corners
# ---------------------------------------------------------------------------

def sanity_check(veo: VeoCalib, video_w: int, video_h: int,
                 K_left_v: np.ndarray, K_right_v: np.ndarray) -> float:
    """Forward-project the four pitch corners (distorted) and compare with
    Veo's `selected_corners` normalized block.

    Returns the mean per-corner pixel residual (0 if no selected_corners).
    A large residual means Veo's extrinsics don't line up with our world-
    frame convention — downstream H-mapping will still be internally
    consistent with whatever the extrinsics *do* describe, but player
    pitch-positions will be biased.  If the residual is high, fall back to
    the interactive 4-click calibration (`./run.sh v0-calibrate`).
    """
    if not veo.selected_corners:
        print("  (no selected_corners in JSON — skipping sanity check)")
        return 0.0

    L = veo.field_length_m / 2.0
    W = veo.field_width_m / 2.0
    corners = {
        "cl": np.array([-L, 0.0, -W]),   # near-left (camera side)
        "cr": np.array([+L, 0.0, -W]),   # near-right
        "fl": np.array([-L, 0.0, +W]),   # far-left
        "fr": np.array([+L, 0.0, +W]),   # far-right
    }
    R_L, t_L = world_to_lens(veo.lens_left2camera,  veo.camera2world)
    R_R, t_R = world_to_lens(veo.lens_right2camera, veo.camera2world)

    print("  sanity-check: forward-projected corners vs Veo's selected_corners")
    print(f"    {'':5s}  {'my L (u,v)':>22s}  {'Veo L':>16s}  "
          f"{'my R (u,v)':>22s}  {'Veo R':>16s}  {'err(px)':>8s}")

    # Veo's `stacked` coords are normalized to [0, 1] over the per-lens
    # half — pixel_x = sx * W_half, pixel_y = sy * H_half. Verified
    # against the raw video frame: marker positions land on the actual
    # painted pitch corners to within a few pixels of X and hh for Y.
    def _norm_to_px(nx: float, ny: float) -> tuple[float, float]:
        return (nx * video_w, ny * video_h)

    total_err = 0.0
    n_err = 0
    for label, X in corners.items():
        # Right lens needs Y-flipped lens-frame (see world_to_lens docstring).
        mL = project_distorted(X, R_L, t_L, K_left_v,  veo.D_left)
        mR = project_distorted(X, R_R, t_R, K_right_v, veo.D_right,
                               yflip=True)
        sc = veo.selected_corners.get(label, {})
        vL = sc.get("left",  {})
        vR = sc.get("right", {})
        if vL.get("valid"):
            u, v = _norm_to_px(*vL['stacked'])
            vL_px = (u, v)
            vL_s = f"({u:.0f}, {v:.0f})"
        else:
            vL_px = None; vL_s = "n/a"
        if vR.get("valid"):
            u, v = _norm_to_px(*vR['stacked'])
            vR_px = (u, v)
            vR_s = f"({u:.0f}, {v:.0f})"
        else:
            vR_px = None; vR_s = "n/a"
        mL_s = f"({mL[0]:.0f}, {mL[1]:.0f})" if mL else "n/a"
        mR_s = f"({mR[0]:.0f}, {mR[1]:.0f})" if mR else "n/a"

        # Err: use whichever lens has a valid ref + valid projection.
        err = None
        if vL_px and mL:
            err = float(np.hypot(mL[0]-vL_px[0], mL[1]-vL_px[1]))
        elif vR_px and mR:
            err = float(np.hypot(mR[0]-vR_px[0], mR[1]-vR_px[1]))
        err_s = f"{err:.0f}" if err is not None else "--"
        if err is not None:
            total_err += err
            n_err += 1
        print(f"    {label:5s}  {mL_s:>22s}  {vL_s:>16s}  "
              f"{mR_s:>22s}  {vR_s:>16s}  {err_s:>8s}")

    if n_err == 0:
        return 0.0
    avg = total_err / n_err
    print(f"  avg corner residual: {avg:.0f} px  (over {n_err} matched corners)")
    if avg > 100.0:
        print()
        print("  WARNING: corner residual is high.  The Veo extrinsics don't")
        print("  line up cleanly with our world-frame convention, so pitch")
        print("  positions from this calibration will be biased by roughly this")
        print("  many pixels.  For production accuracy, fall back to the")
        print("  interactive 4-click flow:   ./run.sh v0-calibrate")
    return avg


# ---------------------------------------------------------------------------
# match.json writing
# ---------------------------------------------------------------------------

def build_match_json(
    veo: VeoCalib,
    video_path: Path,
    video_w: int,
    video_h_per_half: int,
    cfg_teams: dict,
) -> dict:
    """Assemble the match.json dict by fitting per-lens H and collecting lens
    blocks. Mirrors the schema produced by calibrate_match.py so downstream
    tools are unchanged.
    """
    # NOTE on top/bot → lens_left/lens_right mapping:
    # Veo stacks the two fisheye views vertically.  The TOP half corresponds
    # to the LEFT physical lens (which looks toward the LEFT goal end — you
    # can verify by inspection: the goal posts appear at the LEFT edge of
    # the top half of the video frame).  The BOT half is the RIGHT lens.
    K_left_v,  H_top, n_top, err_top = build_homography_for_lens(
        veo, "left",  video_w, video_h_per_half)
    K_right_v, H_bot, n_bot, err_bot = build_homography_for_lens(
        veo, "right", video_w, video_h_per_half)

    print(f"  [top] H fit (lens_left):  {n_top} grid points, max residual {err_top:.3f} m")
    print(f"  [bot] H fit (lens_right): {n_bot} grid points, max residual {err_bot:.3f} m")

    out = {
        "video_path": str(video_path),
        "layout": "dual",
        "source": "veo_calibration_json",
        "pitch": {
            "length_m": veo.field_length_m,
            "width_m":  veo.field_width_m,
            "periods": [],
        },
        "teams": {
            tid: {
                "display_name": t.get("display_name", tid),
                "jersey_color": t.get("jersey_color"),
                "goalkeeper_color": None,
            }
            for tid, t in cfg_teams.items()
        },
        "cameras": {
            "top": {
                "image_size": [video_w, video_h_per_half],
                "H": H_top.tolist(),
                "keypoints": [],
                "lens": {
                    "model": "rational",
                    "K": K_left_v.tolist(),
                    "D": veo.D_left.tolist(),
                    # H was fit on undistorted pixels in the SAME K frame, so
                    # undistortPoints must project back into that same K.
                    "P_undistorted": K_left_v.tolist(),
                    "rms_px": None,   # not applicable — we didn't optimize
                    "lens2camera": veo.lens_left2camera.tolist(),
                    "camera2world": veo.camera2world.tolist(),
                    # Left lens uses the natural OpenCV convention — no flip.
                    "yflip_lens": False,
                    "source": "veo",
                },
            },
            "bot": {
                "image_size": [video_w, video_h_per_half],
                "H": H_bot.tolist(),
                "keypoints": [],
                "lens": {
                    "model": "rational",
                    "K": K_right_v.tolist(),
                    "D": veo.D_right.tolist(),
                    "P_undistorted": K_right_v.tolist(),
                    "rms_px": None,
                    "lens2camera": veo.lens_right2camera.tolist(),
                    "camera2world": veo.camera2world.tolist(),
                    # Veo's right-lens extrinsics store Y opposite to OpenCV.
                    # Forward projection negates X_lens[1] before dividing by
                    # Z.  H was fit under this convention; downstream code
                    # using (R, t) directly must apply the same flip.
                    "yflip_lens": True,
                    "source": "veo",
                },
            },
        },
    }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def video_dimensions(video_path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config",   type=Path, default=Path("config.yaml"))
    p.add_argument("--veo-json", type=Path, default=None,
                   help="path to Veo calibration JSON "
                        "(default: data/calibration/veo_raw.json)")
    p.add_argument("--video",    type=Path, default=None,
                   help="override source.video (used to read frame size "
                        "and record into match.json)")
    p.add_argument("--output",   type=Path, default=None,
                   help="path to match.json (default: data/calibration/match.json)")
    p.add_argument("--dry-run",  action="store_true",
                   help="parse + sanity-check + print summary, no write")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    root = args.config.resolve().parent

    def resolve(p: Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (root / p)

    video_path = args.video or resolve(Path(cfg["source"]["video"]))
    veo_path   = args.veo_json or (root / "data" / "calibration" / "veo_raw.json")
    out_path   = args.output or (root / "data" / "calibration" / "match.json")

    print("parse_veo_calib.py — Stage A via Veo factory calibration")
    print(f"  veo json : {veo_path}")
    print(f"  video    : {video_path}")
    print(f"  output   : {out_path}")

    if not veo_path.exists():
        print(f"ERROR: {veo_path} not found. Save Veo's calibration JSON "
              f"(from the network tab) to that path and re-run.")
        return 1

    with open(veo_path) as f:
        raw = json.load(f)
    veo = VeoCalib.from_json(raw)

    # Figure out video dimensions. For the stacked-dual layout, each half
    # is half the video height.
    if video_path.exists():
        W_full, H_full = video_dimensions(video_path)
    else:
        # Fall back to assumed 2048x2048 stacked format.
        print(f"  (video not found, assuming 2048x2048 stacked)")
        W_full, H_full = 2048, 2048

    layout = cfg.get("source", {}).get("layout", "dual")
    if layout != "dual":
        print(f"ERROR: parse_veo_calib only supports layout=dual "
              f"(got layout={layout!r}). Veo's calibration is two lenses; "
              f"a single-camera layout doesn't match.")
        return 1

    W_half = W_full
    H_half = H_full // 2
    print(f"  video dims: {W_full}x{H_full}  →  per half: {W_half}x{H_half}")
    print(f"  field     : {veo.field_length_m} x {veo.field_width_m} m")
    print(f"  lens native (assumed): 3840 x 2160 (4K, uniform scale + vertical crop)")

    # Scale Ks to video resolution for sanity check. Uniform scale from
    # 3840×2160 to video_w, then vertical crop — keeps fx == fy so the
    # rational distortion model applies isotropically.
    NATIVE_W, NATIVE_H = 3840.0, 2160.0
    K_left_v  = scale_K_uniform_cropped(veo.K_left_native,
                                        NATIVE_W, NATIVE_H, W_half, H_half)
    K_right_v = scale_K_uniform_cropped(veo.K_right_native,
                                        NATIVE_W, NATIVE_H, W_half, H_half)
    sanity_check(veo, W_half, H_half, K_left_v, K_right_v)

    # Warn if config.yaml pitch dims disagree with Veo's.
    cfg_L = float(cfg.get("pitch", {}).get("length_m", -1))
    cfg_W = float(cfg.get("pitch", {}).get("width_m", -1))
    if abs(cfg_L - veo.field_length_m) > 1 or abs(cfg_W - veo.field_width_m) > 1:
        print(f"\n  NOTE: config.yaml has pitch {cfg_L}x{cfg_W}m but Veo "
              f"measured {veo.field_length_m}x{veo.field_width_m}m. match.json "
              f"will use Veo's measurements. Consider updating config.yaml.")

    match_json = build_match_json(
        veo, video_path, W_half, H_half,
        cfg_teams=cfg.get("teams", {}),
    )

    if args.dry_run:
        print("\n[dry-run] match.json preview:")
        preview = json.dumps(match_json, indent=2)
        print(preview[:2000] + ("\n... (truncated)" if len(preview) > 2000 else ""))
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve any existing periods/teams block if match.json already exists
    # — periods come from calibrate_match, and the user may have entered
    # them already in a prior run.
    if out_path.exists():
        try:
            with open(out_path) as f:
                prior = json.load(f)
            prior_periods = prior.get("pitch", {}).get("periods")
            if prior_periods:
                match_json["pitch"]["periods"] = prior_periods
            prior_teams = prior.get("teams")
            if prior_teams:
                match_json["teams"] = prior_teams
        except Exception as e:
            print(f"  (could not read existing {out_path}: {e} — overwriting)")

    with open(out_path, "w") as f:
        json.dump(match_json, f, indent=2)

    print(f"\nWrote {out_path}")
    print("Next steps:")
    print(f"  1. (Optional) Fill in periods + goalkeeper colors by hand-editing "
          f"{out_path}")
    print(f"  2. Run the pipeline:  ./run.sh v0-test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
