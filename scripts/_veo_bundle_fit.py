#!/usr/bin/env python3
"""Joint bundle fit: solve for a correction to camera2world that minimizes
the pixel residual on ALL 4 Veo selected_corners simultaneously (2 through
L lens, 2 through R lens). This uses the full veo matrix chain
    X_lens = (lens2camera)^-1 · delta · world2camera · X_world
where `delta` is a small correction (rotation+translation) we're fitting.
If delta ≈ identity, our current convention IS already correct and the
residual is Veo's own corner-pick noise. If delta is substantial, it
tells us what's systematically wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from parse_veo_calib import (
    VeoCalib, scale_K_uniform_cropped, _rational_distort,
)

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"


def project(Xw, R, t, K, D, yflip):
    X = R @ Xw + t
    if yflip:
        X = np.array([X[0], -X[1], X[2]])
    if X[2] <= 1e-3:
        return None
    xn = X[0]/X[2]; yn = X[1]/X[2]
    xd, yd = _rational_distort(xn, yn, D)
    return np.array([K[0, 0]*xd + K[0, 2], K[1, 1]*yd + K[1, 2]])


def rodrigues(rvec):
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    return R


def build_chain(delta_params, lens2cam, camera2world):
    """delta_params = [rx, ry, rz, tx, ty, tz] applied to camera2world."""
    r = delta_params[:3]
    t = delta_params[3:]
    R_delta = rodrigues(r)
    T_delta = np.eye(4)
    T_delta[:3, :3] = R_delta
    T_delta[:3, 3] = t
    # Apply delta as a post-correction to camera2world: camera2world_new = delta · camera2world
    # (i.e., rotation + translation in world frame)
    c2w_new = T_delta @ camera2world
    w2c = np.linalg.inv(c2w_new)
    W2L = np.linalg.inv(lens2cam) @ w2c
    return W2L[:3, :3], W2L[:3, 3]


def main():
    raw = json.loads(VEO_JSON.read_text())
    veo = VeoCalib.from_json(raw)

    L_m = veo.field_length_m / 2.0
    W_m = veo.field_width_m / 2.0
    world_corners = {
        "cl": np.array([-L_m, 0, -W_m]), "cr": np.array([+L_m, 0, -W_m]),
        "fl": np.array([-L_m, 0, +W_m]), "fr": np.array([+L_m, 0, +W_m]),
    }

    sc = veo.selected_corners
    obs = []  # list of (world_pt, which_lens, pixel_ref)
    for name, Xw in world_corners.items():
        e = sc.get(name, {})
        eL = e.get("left", {}); eR = e.get("right", {})
        if eL.get("valid"):
            obs.append((name, Xw, "L",
                        np.array([eL["stacked"][0]*2048,
                                  eL["stacked"][1]*1024])))
        if eR.get("valid"):
            obs.append((name, Xw, "R",
                        np.array([eR["stacked"][0]*2048,
                                  eR["stacked"][1]*1024])))

    K_L = scale_K_uniform_cropped(veo.K_left_native, 3840, 2160, 2048, 1024)
    K_R = scale_K_uniform_cropped(veo.K_right_native, 3840, 2160, 2048, 1024)

    camera2world = veo.camera2world

    def residuals(params):
        errs = []
        for (name, Xw, which, px_ref) in obs:
            lens2cam = veo.lens_left2camera if which == "L" else veo.lens_right2camera
            K = K_L if which == "L" else K_R
            D = veo.D_left if which == "L" else veo.D_right
            yflip = (which == "R")
            R, t = build_chain(params, lens2cam, camera2world)
            proj = project(Xw, R, t, K, D, yflip)
            if proj is None:
                errs.extend([1e4, 1e4])
            else:
                errs.extend((proj - px_ref).tolist())
        return np.array(errs)

    # Initial guess: no correction (delta = identity)
    x0 = np.zeros(6)
    r0 = residuals(x0)
    rms0 = float(np.sqrt(np.mean(r0**2)))
    max0 = float(np.max(np.abs(r0)))
    print(f"Initial (no correction):  RMS={rms0:.2f}  max|r|={max0:.2f}")

    res = least_squares(residuals, x0, method='lm', verbose=0)
    r1 = residuals(res.x)
    rms1 = float(np.sqrt(np.mean(r1**2)))
    max1 = float(np.max(np.abs(r1)))
    print(f"After bundle fit:         RMS={rms1:.2f}  max|r|={max1:.2f}")
    print(f"\nDelta parameters:")
    print(f"  rvec (rad): {res.x[:3]}")
    print(f"  rvec (deg): {np.degrees(res.x[:3])}")
    print(f"  tvec (m):   {res.x[3:]}")

    # Decompose delta rotation
    Rd = rodrigues(res.x[:3])
    print(f"\nDelta rotation matrix:\n{Rd}")

    # Per-corner residual after fit
    print(f"\n{'corner':6s}  {'lens':4s}  "
          f"{'mine (u,v)':>22s}  {'veo (u,v)':>22s}  {'err_px':>8s}")
    for (name, Xw, which, px_ref) in obs:
        lens2cam = veo.lens_left2camera if which == "L" else veo.lens_right2camera
        K = K_L if which == "L" else K_R
        D = veo.D_left if which == "L" else veo.D_right
        yflip = (which == "R")
        R, t = build_chain(res.x, lens2cam, camera2world)
        proj = project(Xw, R, t, K, D, yflip)
        err = float(np.hypot(*(proj - px_ref)))
        print(f"  {name:6s}  {which:4s}  "
              f"({proj[0]:7.1f}, {proj[1]:7.1f})  "
              f"({px_ref[0]:7.1f}, {px_ref[1]:7.1f})  {err:8.2f}")

    # Is delta close to identity?
    rot_deg = float(np.linalg.norm(np.degrees(res.x[:3])))
    trans_m = float(np.linalg.norm(res.x[3:]))
    print(f"\n|rotation correction|   = {rot_deg:.3f}°")
    print(f"|translation correction|= {trans_m:.3f} m")

    # What if we fix translation to zero and fit only rotation?
    def residuals_rot_only(r):
        p = np.concatenate([r, [0, 0, 0]])
        return residuals(p)
    r_only = least_squares(residuals_rot_only, np.zeros(3), method='lm')
    rr = residuals_rot_only(r_only.x)
    print(f"\nRotation-only fit:        RMS={np.sqrt(np.mean(rr**2)):.2f}  "
          f"max|r|={np.max(np.abs(rr)):.2f}")
    print(f"  rvec (deg): {np.degrees(r_only.x)}")


if __name__ == "__main__":
    main()
