#!/usr/bin/env python3
"""Stitch the LEFT and RIGHT lens frames into a single wide-angle view,
as if it were shot with one camera. This is a *cylindrical/panoramic*
stitch — same concept as Veo's web panorama.

How it works
------------
Both lenses share (approximately) a common optical center inside the
Veo camera housing, so any 3D point seen by one lens is seen at a
consistent direction from that shared origin. We build a virtual
"panoramic camera" centered there with a wide horizontal field of view,
and for each output-pano pixel we figure out what ray through the
shared origin it represents, then trace that ray back into each lens:
  1. ray_camera = direction in shared camera frame
  2. ray_lens   = camera2lens · ray_camera
  3. lens_pixel = K · rational_distort(ray_lens / ray_lens_z)

cv2.remap applies this as a lookup. Two maps — one per lens — fetch
from the raw lens frames; we blend in the overlap band.

This is essentially a single-step undistort + stitch: no intermediate
per-lens undistortion needed. Input is the RAW per-lens mp4s.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"


def parse_mat(s, r, c):
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


def load_calib():
    raw = json.loads(VEO_JSON.read_text())
    a = raw["alignment"]
    return {
        "L": {
            "K": parse_mat(a["intrinsic_left"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_left"].split(",")]),
            "lens2camera": parse_mat(a["lens_left2camera"], 4, 4),
            "yflip": False,
        },
        "R": {
            "K": parse_mat(a["intrinsic_right"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_right"].split(",")]),
            "lens2camera": parse_mat(a["lens_right2camera"], 4, 4),
            "yflip": False,  # Veo right-lens convention — was True for world→lens projection, test for pano→lens
        },
    }


def rational_distort_vec(x_n: np.ndarray, y_n: np.ndarray,
                          D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OpenCV 14-coef rational distortion."""
    k1, k2, p1, p2, k3, k4, k5, k6 = [D[i] for i in range(8)]
    r2 = x_n * x_n + y_n * y_n
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    x_d = x_n * radial + 2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n)
    y_d = y_n * radial + p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n
    return x_d, y_d


def build_pano_maps(
    lens: dict,
    pano_w: int, pano_h: int,
    fov_x: float, fov_y: float,
    yaw_offset: float = 0.0,
    pitch_offset: float = 0.0,
    lens_w: int = 3840, lens_h: int = 2160,
    projection: str = "cylindrical",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each panorama pixel (u, v), compute the source (mapx, mapy) in
    the lens's RAW-distorted image. Also return a validity mask.

    Panorama parameterization (equirectangular):
        lon = (u/W − 0.5) · fov_x         -fov_x/2 .. +fov_x/2
        lat = (0.5 − v/H) · fov_y         +fov_y/2 .. −fov_y/2  (v increases downward)

    Ray in camera frame (camera frame has Y pointing DOWN, Z pointing "forward"):
        d = (sin(lon)·cos(lat), −sin(lat), cos(lon)·cos(lat))
    """
    K = lens["K"]
    D = lens["D"]
    yflip = lens["yflip"]
    # camera-to-lens rotation (inverse of lens-to-camera)
    cam2lens = np.linalg.inv(lens["lens2camera"])[:3, :3]

    u, v = np.meshgrid(np.arange(pano_w), np.arange(pano_h), indexing="xy")
    if projection == "cylindrical":
        # Equirectangular: uniform angle per pixel
        lon = ((u + 0.5) / pano_w - 0.5) * fov_x + yaw_offset
        lat = (0.5 - (v + 0.5) / pano_h) * fov_y + pitch_offset
        cos_lat = np.cos(lat)
        ray_cam = np.stack([
            np.sin(lon) * cos_lat,
            -np.sin(lat),
            np.cos(lon) * cos_lat,
        ], axis=-1)
    elif projection == "panini":
        # Classic Panini (d=1): verticals straight, horizontals less curved
        # than cylindrical. x_screen = 2·tan(lon/2); vertical compressed by
        # (1+cos(lon))/2 so verticals render as straight lines.
        half_w = 2 * np.tan(fov_x / 4.0)
        half_h = np.tan(fov_y / 2.0)
        x_n = ((u + 0.5) / pano_w - 0.5) * 2 * half_w
        y_n = (0.5 - (v + 0.5) / pano_h) * 2 * half_h
        lon = 2 * np.arctan(x_n / 2) + yaw_offset
        lat = np.arctan(y_n * (1 + np.cos(lon - yaw_offset)) / 2) + pitch_offset
        cos_lat = np.cos(lat)
        ray_cam = np.stack([
            np.sin(lon) * cos_lat,
            -np.sin(lat),
            np.cos(lon) * cos_lat,
        ], axis=-1)
    elif projection == "pinhole":
        # Rectilinear: uniform tangent-of-angle per pixel
        # Image plane at z=1 in camera frame, scaled so horizontal half-width = tan(fov_x/2)
        half_w = np.tan(fov_x / 2.0)
        half_h = np.tan(fov_y / 2.0)
        x = ((u + 0.5) / pano_w - 0.5) * 2.0 * half_w
        y = (0.5 - (v + 0.5) / pano_h) * 2.0 * half_h
        # Apply yaw/pitch rotations so pinhole is centered at (yaw_offset, pitch_offset)
        # Ray before rotation: (x, -y, 1) normalized
        raw = np.stack([x, -y, np.ones_like(x)], axis=-1)
        # Rotation: pitch first (around X), then yaw (around Y)
        cp, sp = np.cos(pitch_offset), np.sin(pitch_offset)
        cy_, sy_ = np.cos(yaw_offset), np.sin(yaw_offset)
        R_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R_yaw   = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        R = R_yaw @ R_pitch
        ray_cam = raw @ R.T
    elif projection.startswith("zones"):
        # Three rectilinear zones that DO NOT overlap in azimuth. Each zone is
        # a pinhole; zone widths are proportional to zone FOVs for uniform
        # pixel density. Center yaws are derived so the zones tile edge-to-edge:
        #   middle zone centered at 0° (symmetric overlap band)
        #   left zone   ends where middle begins
        #   right zone  starts where middle ends
        # For 80/10/80 (default), yaws are exactly at -45°, 0°, +45°, the
        # physical lens optical axes. For 90/10/90, they land at -50°, 0°, +50°.
        spec = projection.split(":", 1)[1] if ":" in projection else "80,10,80"
        zone_fov_deg = [float(x) for x in spec.split(",")]
        if len(zone_fov_deg) != 3:
            raise ValueError(f"zones spec must have 3 FOVs; got {zone_fov_deg}")
        zf = np.radians(zone_fov_deg)
        total_fov = zf.sum()
        # Split pano width proportionally
        raw_widths = zf / total_fov * pano_w
        zone_widths = np.round(raw_widths).astype(int)
        zone_widths[-1] = pano_w - zone_widths[:-1].sum()
        # Non-overlapping center yaws: middle at 0, left and right at offsets
        # computed from half the middle FOV plus half of each outer FOV.
        half_M = zf[1] / 2.0
        zone_yaws = np.array([
            -(half_M + zf[0] / 2.0),   # left zone center
            0.0,                        # middle zone center
            +(half_M + zf[2] / 2.0),   # right zone center
        ])

        half_h = np.tan(fov_y / 2.0)
        cp, sp = np.cos(pitch_offset), np.sin(pitch_offset)
        R_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])

        ray_cols = []
        for yaw, fov_z, zw in zip(zone_yaws, zf, zone_widths):
            u_z, v_z = np.meshgrid(np.arange(zw), np.arange(pano_h),
                                     indexing="xy")
            half_w = np.tan(fov_z / 2.0)
            x = ((u_z + 0.5) / zw - 0.5) * 2.0 * half_w
            y = (0.5 - (v_z + 0.5) / pano_h) * 2.0 * half_h
            raw = np.stack([x, -y, np.ones_like(x)], axis=-1)
            cy_, sy_ = np.cos(yaw + yaw_offset), np.sin(yaw + yaw_offset)
            R_yaw = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
            R = R_yaw @ R_pitch
            ray_cols.append(raw @ R.T)
        ray_cam = np.concatenate(ray_cols, axis=1)
        # Record zone boundaries so caller can draw separator lines if they want
        _gen_rays_zone_edges = np.cumsum(zone_widths)[:-1].tolist()
        # Stuff into module global for retrieval — hacky but works for demo
        globals()["_LAST_ZONE_EDGES"] = _gen_rays_zone_edges
    elif projection.startswith("slices"):
        # "slicesN" — N side-by-side narrow pinhole slices covering total fov_x.
        # Each slice is rectilinear; boundaries have small direction kinks.
        # As N→∞ approaches cylindrical; as N→1 approaches one pinhole.
        n_slices = int(projection[len("slices"):]) if len(projection) > len("slices") else 5
        slice_fov = fov_x / n_slices
        half_w_slice = np.tan(slice_fov / 2.0)
        half_h = np.tan(fov_y / 2.0)
        slice_w = pano_w // n_slices
        y = (0.5 - (v + 0.5) / pano_h) * 2.0 * half_h
        # Identify which slice each pixel belongs to
        slice_idx = np.minimum(u // slice_w, n_slices - 1)
        u_local = (u + 0.5) - slice_idx * slice_w
        x = (u_local / slice_w - 0.5) * 2.0 * half_w_slice
        raw = np.stack([x, -y, np.ones_like(x)], axis=-1)
        # Yaw per slice, centered at 0 overall
        yaw_per_slice = (slice_idx + 0.5) / n_slices * fov_x - fov_x / 2.0
        # Rotate each pixel's ray by its slice's yaw (vectorized around Y axis)
        cos_y = np.cos(yaw_per_slice)
        sin_y = np.sin(yaw_per_slice)
        ray_x = cos_y * raw[..., 0] + sin_y * raw[..., 2]
        ray_y = raw[..., 1]
        ray_z = -sin_y * raw[..., 0] + cos_y * raw[..., 2]
        rotated = np.stack([ray_x, ray_y, ray_z], axis=-1)
        # Then global pitch+yaw offset
        cp, sp = np.cos(pitch_offset), np.sin(pitch_offset)
        cy_, sy_ = np.cos(yaw_offset), np.sin(yaw_offset)
        R_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R_yaw   = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        R = R_yaw @ R_pitch
        ray_cam = rotated @ R.T
    else:
        raise ValueError(f"unknown projection: {projection}")

    # Rotate into lens frame
    ray_lens = ray_cam @ cam2lens.T
    if yflip:
        ray_lens = ray_lens.copy()
        ray_lens[..., 1] *= -1

    # Only rays pointing into the lens (z > 0) are valid
    z = ray_lens[..., 2]
    in_front = z > 0.05

    # Normalize; apply distortion; project via K
    z_safe = np.where(in_front, z, 1.0)
    x_n = ray_lens[..., 0] / z_safe
    y_n = ray_lens[..., 1] / z_safe
    x_d, y_d = rational_distort_vec(x_n, y_n, D)
    px = K[0, 0] * x_d + K[0, 2]
    py = K[1, 1] * y_d + K[1, 2]

    in_frame = in_front & (px >= 0) & (px < lens_w - 1) & (py >= 0) & (py < lens_h - 1)

    # cv2.remap with out-of-frame coords → 0-filled with BORDER_CONSTANT
    mapx = np.where(in_frame, px, -1).astype(np.float32)
    mapy = np.where(in_frame, py, -1).astype(np.float32)
    return mapx, mapy, in_frame


def feather_mask(mask: np.ndarray, width_px: int = 120) -> np.ndarray:
    """Convert a boolean coverage mask to a soft-edge float weight in
    [0, 1] — 1 in the interior, ramps down near the edge to 0 outside.
    Useful for cross-fade blending in the overlap band."""
    m = mask.astype(np.uint8)
    # Distance (in pixels) from each pixel to the nearest non-mask pixel
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    w = np.clip(d / max(1, width_px), 0.0, 1.0)
    return w.astype(np.float32)


def grab_frame(path: Path, at_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(at_sec * fps))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read frame from {path}")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left",  type=Path,
                    default=ROOT / "data/clips/full_match_left.mp4")
    ap.add_argument("--right", type=Path,
                    default=ROOT / "data/clips/full_match_right.mp4")
    ap.add_argument("--at-sec", type=float, default=240.0,
                    help="timestamp (sec) to sample one frame from each")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "data/outputs/football/pano_stitch_demo.jpg")
    ap.add_argument("--pano-w", type=int, default=3840)
    ap.add_argument("--pano-h", type=int, default=1080)
    ap.add_argument("--fov-x-deg", type=float, default=170.0,
                    help="horizontal FOV of output panorama (degrees)")
    ap.add_argument("--fov-y-deg", type=float, default=60.0,
                    help="vertical FOV of output panorama (degrees)")
    ap.add_argument("--pitch-offset-deg", type=float, default=15.0,
                    help="tilt the virtual camera down by this many degrees "
                         "(both lenses actually tilt ~15° below horizontal)")
    ap.add_argument("--yaw-offset-deg", type=float, default=0.0,
                    help="pan virtual camera left/right in degrees")
    ap.add_argument("--projection",
                    default="cylindrical",
                    help="cylindrical | panini | pinhole | slicesN "
                         "(N = 2..20; piecewise pinhole slices)")
    ap.add_argument("--stitch-mode", choices=["feather", "hard"],
                    default="feather", help="overlap blend mode")
    args = ap.parse_args()

    cal = load_calib()

    # Grab one frame per lens
    frame_L = grab_frame(args.left,  args.at_sec)
    frame_R = grab_frame(args.right, args.at_sec)
    H_l, W_l = frame_L.shape[:2]
    print(f"lens frames: {W_l}×{H_l}")

    fov_x = np.radians(args.fov_x_deg)
    fov_y = np.radians(args.fov_y_deg)
    pitch_offset = np.radians(args.pitch_offset_deg)
    print(f"pano: {args.pano_w}×{args.pano_h}  "
          f"FOV {args.fov_x_deg}°×{args.fov_y_deg}°  "
          f"tilt {args.pitch_offset_deg}° down")

    yaw_offset = np.radians(args.yaw_offset_deg)
    # Build per-lens remap tables (pano pixel → lens pixel)
    mapx_L, mapy_L, in_L = build_pano_maps(
        cal["L"], args.pano_w, args.pano_h, fov_x, fov_y,
        yaw_offset=yaw_offset, pitch_offset=pitch_offset,
        lens_w=W_l, lens_h=H_l, projection=args.projection)
    mapx_R, mapy_R, in_R = build_pano_maps(
        cal["R"], args.pano_w, args.pano_h, fov_x, fov_y,
        yaw_offset=yaw_offset, pitch_offset=pitch_offset,
        lens_w=W_l, lens_h=H_l, projection=args.projection)
    print(f"coverage: L={in_L.sum()/in_L.size*100:.1f}%  "
          f"R={in_R.sum()/in_R.size*100:.1f}%  "
          f"overlap={(in_L & in_R).sum()/in_L.size*100:.1f}%")

    # Warp each lens into the pano
    warped_L = cv2.remap(frame_L, mapx_L, mapy_L, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
    warped_R = cv2.remap(frame_R, mapx_R, mapy_R, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)

    # Feathered blending
    w_L = feather_mask(in_L, width_px=150)
    w_R = feather_mask(in_R, width_px=150)
    total_w = w_L + w_R
    total_w = np.where(total_w < 1e-3, 1.0, total_w)  # avoid /0
    w_L_n = w_L / total_w
    w_R_n = w_R / total_w
    pano_feather = (warped_L.astype(np.float32) * w_L_n[..., None]
                    + warped_R.astype(np.float32) * w_R_n[..., None])
    pano_feather = np.clip(pano_feather, 0, 255).astype(np.uint8)

    # Hard-seam: pick lens per pixel based on which has the larger feather
    # weight (i.e. is further from its frame edge). This gives a natural
    # vertical-ish seam wherever the two lenses' reach is balanced.
    use_L = (w_L >= w_R)
    pano_hard = np.where(use_L[..., None], warped_L, warped_R)

    if args.stitch_mode == "hard":
        combo = pano_hard
        title = f"HARD SEAM  {args.projection}  "
    else:
        combo = pano_feather
        title = f"FEATHERED  {args.projection}  "
    title += f"{args.pano_w}x{args.pano_h}  {args.fov_x_deg:.0f}x{args.fov_y_deg:.0f}deg"
    cv2.putText(combo, title, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2,
                cv2.LINE_AA)

    # Draw zone separator lines if zones projection
    zone_edges = globals().get("_LAST_ZONE_EDGES") if args.projection.startswith("zones") else None
    if zone_edges:
        for x in zone_edges:
            cv2.line(combo, (x, 0), (x, combo.shape[0] - 1),
                     (0, 255, 255), 2, cv2.LINE_AA)

    # Optional shrink for sharing
    if combo.shape[1] > 3200:
        s = 3200 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s,
                            interpolation=cv2.INTER_AREA)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {args.output}  ({combo.shape[1]}×{combo.shape[0]})")


if __name__ == "__main__":
    main()
