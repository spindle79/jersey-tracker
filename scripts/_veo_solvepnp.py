#!/usr/bin/env python3
"""Given Veo's 4 selected_corners + per-lens K+D, solve PnP for each lens to
get the TRUE R, t that matches Veo's picks. Then compare to the R, t we
compute from camera2world·lens2camera. If they differ by a small rotation,
that rotation IS the missing correction.

Two flavors per lens:
  (a) yflip=False — direct PnP
  (b) yflip=True  — PnP on (u, -v+H) with synthetic re-derivation
For simplicity we do a brute-force comparison by running cv2.solvePnP and
reporting the residual on the 4 corners (which it's using all of, so a
perfect fit will collapse to 0).

More useful diagnostic: project a wider grid of pitch points (corners
+ midfield + penalty box corners) through BOTH (solved vs composed)
extrinsics and see where they diverge.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from parse_veo_calib import (
    VeoCalib, scale_K_uniform_cropped, _rational_distort,
)

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"


def parse_mat(s, r=4, c=4):
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


def _project(Xw: np.ndarray, R: np.ndarray, t: np.ndarray,
             K: np.ndarray, D: np.ndarray, yflip: bool
             ) -> tuple[float, float] | None:
    X = R @ Xw + t
    if yflip:
        X = np.array([X[0], -X[1], X[2]])
    if X[2] <= 1e-3:
        return None
    xn = X[0]/X[2]; yn = X[1]/X[2]
    xd, yd = _rational_distort(xn, yn, D)
    return (K[0,0]*xd + K[0,2], K[1,1]*yd + K[1,2])


def solve_pnp_for_lens(K: np.ndarray, D: np.ndarray,
                        world_pts: list[np.ndarray],
                        pixel_pts: list[np.ndarray],
                        yflip: bool,
                        ) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (R, t, rms_px). If yflip=True, we pre-flip pixels
    before PnP (and the resulting R, t are to be applied WITH yflip)."""
    # cv2.solvePnP uses (N, 1, 3) object points and (N, 1, 2) image points.
    # For the yflip case, a perfect fit requires us to account for the
    # negated y. cv2.solvePnP itself doesn't know about yflip — so we
    # un-yflip the image points: since yflip negates X[1] AFTER world2lens,
    # the image of a world point X under yflip is K·D(x/z, -y/z), which is
    # equivalent to projecting WITHOUT yflip after pre-negating the world
    # y. i.e., use world_pts with Y flipped. Simpler: use calibrated ray
    # undistortion, then solve linear system.
    obj = np.array(world_pts, dtype=np.float64).reshape(-1, 1, 3)
    img = np.array(pixel_pts, dtype=np.float64).reshape(-1, 1, 2)

    # Undistort image points to normalized camera rays (in K frame)
    # Even though cv2.undistortPoints is iterative, for PnP with 4 points
    # on flat pitch it usually converges fine.
    rays = cv2.undistortPoints(img, K, D).reshape(-1, 2)  # (N, 2), x_n, y_n
    if yflip:
        rays[:, 1] = -rays[:, 1]

    # Solve PnP with IDENTITY K (we've already removed K and distortion)
    K_identity = np.eye(3)
    # Package rays back as image pixels with K=I → (x_n, y_n) are already
    # in "image" coords for K=I.
    img_fake = rays.reshape(-1, 1, 2).astype(np.float64)
    # With 4 non-collinear coplanar points, SOLVEPNP_IPPE_SQUARE or _P3P.
    ok, rvec, tvec = cv2.solvePnP(obj, img_fake, K_identity,
                                   np.zeros(5), flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()

    # Measure residual in ORIGINAL pixel coords
    errs = []
    for Xw, px_ref in zip(world_pts, pixel_pts):
        p = _project(Xw, R, t, K, D, yflip=yflip)
        if p:
            errs.append(float(np.hypot(p[0] - px_ref[0], p[1] - px_ref[1])))
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")
    return R, t, rms


def decompose_rot(R: np.ndarray) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw) in degrees (ZYX convention)."""
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = 0.0
    return roll, pitch, yaw


def main():
    raw = json.loads(VEO_JSON.read_text())
    veo = VeoCalib.from_json(raw)

    L = veo.field_length_m / 2.0
    W = veo.field_width_m / 2.0

    # Map name → (world_point, which_lens, normalized stacked coords)
    # Use only corners where the correct lens validly saw it.
    sc = veo.selected_corners
    corners_world_all = {
        "cl": np.array([-L, 0, -W]), "cr": np.array([+L, 0, -W]),
        "fl": np.array([-L, 0, +W]), "fr": np.array([+L, 0, +W]),
    }

    # Split by lens
    L_pts_world, L_pts_pix = [], []
    R_pts_world, R_pts_pix = [], []
    for name, Xw in corners_world_all.items():
        e = sc.get(name, {})
        eL = e.get("left", {}); eR = e.get("right", {})
        if eL.get("valid"):
            L_pts_world.append(Xw)
            L_pts_pix.append([eL["stacked"][0] * 2048,
                              eL["stacked"][1] * 1024])
        if eR.get("valid"):
            R_pts_world.append(Xw)
            R_pts_pix.append([eR["stacked"][0] * 2048,
                              eR["stacked"][1] * 1024])

    print(f"L lens corners: {len(L_pts_world)}  R lens corners: {len(R_pts_world)}")

    K_L = scale_K_uniform_cropped(veo.K_left_native, 3840, 2160, 2048, 1024)
    K_R = scale_K_uniform_cropped(veo.K_right_native, 3840, 2160, 2048, 1024)

    # --- Solve PnP per lens (with yflip on R, no yflip on L) ---
    R_L_pnp, t_L_pnp, rms_L = solve_pnp_for_lens(
        K_L, veo.D_left, L_pts_world, L_pts_pix, yflip=False)
    R_R_pnp, t_R_pnp, rms_R = solve_pnp_for_lens(
        K_R, veo.D_right, R_pts_world, R_pts_pix, yflip=True)
    print(f"\nPnP fit residual: L lens = {rms_L:.2f} px  R lens = {rms_R:.2f} px")

    # --- Compose current-convention R, t from Veo's matrices ---
    camera2world = veo.camera2world
    world2camera = np.linalg.inv(camera2world)
    for name, lens2cam, Rp, tp, which in [
        ("L", veo.lens_left2camera,  R_L_pnp, t_L_pnp, "L"),
        ("R", veo.lens_right2camera, R_R_pnp, t_R_pnp, "R"),
    ]:
        W2L = np.linalg.inv(lens2cam) @ world2camera
        Rc, tc = W2L[:3, :3], W2L[:3, 3]
        print(f"\n--- Lens {name} ---")
        print(f"  PnP-solved R:\n{Rp}")
        print(f"  PnP-solved t: {tp}")
        print(f"  Composed R (current convention):\n{Rc}")
        print(f"  Composed t:   {tc}")
        # delta rotation between them: Rdiff = Rp · Rc^T (rotation that takes Rc to Rp)
        Rdiff = Rp @ Rc.T
        roll, pitch, yaw = decompose_rot(Rdiff)
        print(f"  Rdiff (to get from composed → PnP): "
              f"roll={roll:+.3f}°  pitch={pitch:+.3f}°  yaw={yaw:+.3f}°")
        tdiff = tp - tc
        print(f"  tdiff: {tdiff}  |tdiff|={np.linalg.norm(tdiff):.3f}")


if __name__ == "__main__":
    main()
