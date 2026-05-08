#!/usr/bin/env python3
"""Test multiple extrinsic conventions against Veo's selected_corners.

Our current pipeline uses:
    X_lens = inv(lens2camera) · inv(camera2world) · X_world
and gets ~65 px average residual — v-errors 8–100 px, u-errors ~0.
That's a pitch systematic. Veo's JS reveals three related frames:
  camera2world, camera2logic, camera2presentation.
This script sweeps the six compositions you can build from those and
reports per-corner and overall residual, so we know which convention
matches Veo's `selected_corners` ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from parse_veo_calib import (
    VeoCalib,
    scale_K_uniform_cropped,
    _rational_distort,
)

ROOT = Path(__file__).resolve().parent.parent
VEO = ROOT / "data" / "calibration" / "veo_raw.json"


def parse_mat(s: str, r: int = 4, c: int = 4) -> np.ndarray:
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


def _project(X_world: np.ndarray, W2L_4x4: np.ndarray,
             K: np.ndarray, D: np.ndarray, yflip: bool
             ) -> tuple[float, float] | None:
    """World → lens → K+D pixel."""
    X = W2L_4x4 @ np.array([X_world[0], X_world[1], X_world[2], 1.0])
    X = X[:3]
    if yflip:
        X = np.array([X[0], -X[1], X[2]])
    if X[2] <= 1e-3:
        return None
    xn = X[0] / X[2]; yn = X[1] / X[2]
    xd, yd = _rational_distort(xn, yn, D)
    return (K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2])


def measure(W2L_L: np.ndarray, W2L_R: np.ndarray,
             veo: VeoCalib, K_L: np.ndarray, K_R: np.ndarray,
             video_w: int, video_h: int,
             label: str) -> dict:
    L = veo.field_length_m / 2.0
    W = veo.field_width_m / 2.0
    corners = {
        "cl": np.array([-L, 0, -W]), "cr": np.array([+L, 0, -W]),
        "fl": np.array([-L, 0, +W]), "fr": np.array([+L, 0, +W]),
    }
    errs = []
    rows = []
    for name, Xw in corners.items():
        mL = _project(Xw, W2L_L, K_L, veo.D_left, yflip=False)
        mR = _project(Xw, W2L_R, K_R, veo.D_right, yflip=True)
        sc = veo.selected_corners.get(name, {})
        vL = sc.get("left", {})
        vR = sc.get("right", {})
        refL = (vL["stacked"][0] * video_w, vL["stacked"][1] * video_h) \
            if vL.get("valid") else None
        refR = (vR["stacked"][0] * video_w, vR["stacked"][1] * video_h) \
            if vR.get("valid") else None
        err = None
        matched = None
        if refL is not None and mL is not None:
            err = float(np.hypot(mL[0] - refL[0], mL[1] - refL[1]))
            matched = ("L", mL, refL)
        elif refR is not None and mR is not None:
            err = float(np.hypot(mR[0] - refR[0], mR[1] - refR[1]))
            matched = ("R", mR, refR)
        if err is not None:
            errs.append(err)
        rows.append((name, matched, err))
    mean = float(np.mean(errs)) if errs else float("nan")
    return {"label": label, "mean_err": mean, "rows": rows}


def main() -> None:
    raw = json.loads(VEO.read_text())
    veo = VeoCalib.from_json(raw)
    align = raw["alignment"]
    cal_ver = raw.get("calibration_version", "6.2")
    print(f"calibration_version = {cal_ver}")

    camera2world = veo.camera2world   # 4x4, row-major numpy
    camera2logic = parse_mat(align["camera2logic"])
    camera2presentation = parse_mat(align["camera2presentation"])
    logic2camera = np.linalg.inv(camera2logic)
    presentation2camera = np.linalg.inv(camera2presentation)

    world2camera = np.linalg.inv(camera2world)
    lens2camera_L = veo.lens_left2camera
    lens2camera_R = veo.lens_right2camera
    camera2lens_L = np.linalg.inv(lens2camera_L)
    camera2lens_R = np.linalg.inv(lens2camera_R)

    video_w, video_h = 2048, 2048  # full stacked frame for normalized corners
    # (selected_corners.stacked are normalized to the full 2048x2048 stacked frame.
    # sanity_check in parse_veo_calib uses W_half × H_half which divides y by 2 —
    # but veo's normalized y IS relative to the full frame. Let me verify below.)

    # The current pipeline uses W_half × H_half = 2048 × 1024 for the scaled K.
    # We'll stick with that for K, but the Veo normalized corner refs use
    # full-frame normalization.
    K_L = scale_K_uniform_cropped(veo.K_left_native, 3840, 2160, 2048, 1024)
    K_R = scale_K_uniform_cropped(veo.K_right_native, 3840, 2160, 2048, 1024)

    # For corners: veo uses stacked-frame normalized coords. cl.left = (0.006, 0.267)
    # → pixel (0.006 × 2048, 0.267 × 2048) = (12, 547) in the full stacked 2048×2048.
    # The TOP lens occupies y ∈ [0, 1024) and the BOT lens occupies y ∈ [1024, 2048).
    # So cl.left at y=547 is in the TOP half (v=547 in top-lens local coords).
    # Whereas fl.left at (0.52, 0.192) → (1065, 393) — also in the top half.
    # For BOT lens (cr.right at (0.841, 0.742) → (1722, 1520)) we subtract 1024
    # to get bot-lens local y=496.
    # Our `_project` returns local lens coords. We'll compare against local refs.
    refs_local = {}
    sc = veo.selected_corners
    # Per-half normalization: veo's stacked.y × 1024 = local-lens y.
    # Matches parse_veo_calib.sanity_check (video_w=2048, video_h=1024 per half).
    for name in ("cl", "cr", "fl", "fr"):
        sc_c = sc.get(name, {})
        L = sc_c.get("left", {})
        R = sc_c.get("right", {})
        ref_L = None; ref_R = None
        if L.get("valid"):
            ref_L = (L["stacked"][0] * 2048, L["stacked"][1] * 1024)
        if R.get("valid"):
            ref_R = (R["stacked"][0] * 2048, R["stacked"][1] * 1024)
        refs_local[name] = (ref_L, ref_R)

    L_half = veo.field_length_m / 2.0
    W_half = veo.field_width_m / 2.0
    corners_world = {
        "cl": np.array([-L_half, 0, -W_half]),
        "cr": np.array([+L_half, 0, -W_half]),
        "fl": np.array([-L_half, 0, +W_half]),
        "fr": np.array([+L_half, 0, +W_half]),
    }

    def project_lens(Xw, which: str, W2L: np.ndarray) -> tuple[float, float] | None:
        K = K_L if which == "L" else K_R
        D = veo.D_left if which == "L" else veo.D_right
        yflip = (which == "R")
        X = W2L @ np.array([Xw[0], Xw[1], Xw[2], 1.0])
        X = X[:3]
        if yflip:
            X = np.array([X[0], -X[1], X[2]])
        if X[2] <= 1e-3:
            return None
        xn = X[0]/X[2]; yn = X[1]/X[2]
        xd, yd = _rational_distort(xn, yn, D)
        return (K[0,0]*xd + K[0,2], K[1,1]*yd + K[1,2])

    def try_convention(label: str, W2L_L: np.ndarray, W2L_R: np.ndarray):
        print(f"\n=== {label} ===")
        print(f"  {'corner':6s}  {'lens':4s}  {'mine (u,v)':>18s}  {'veo (u,v)':>18s}  {'err_px':>8s}")
        errs = []
        for name, Xw in corners_world.items():
            ref_L, ref_R = refs_local[name]
            if ref_L is not None:
                m = project_lens(Xw, "L", W2L_L)
                if m:
                    err = float(np.hypot(m[0]-ref_L[0], m[1]-ref_L[1]))
                    errs.append(err)
                    print(f"  {name:6s}  {'L':4s}  ({m[0]:7.1f}, {m[1]:7.1f})  "
                          f"({ref_L[0]:7.1f}, {ref_L[1]:7.1f})  {err:8.1f}")
            if ref_R is not None:
                m = project_lens(Xw, "R", W2L_R)
                if m:
                    err = float(np.hypot(m[0]-ref_R[0], m[1]-ref_R[1]))
                    errs.append(err)
                    print(f"  {name:6s}  {'R':4s}  ({m[0]:7.1f}, {m[1]:7.1f})  "
                          f"({ref_R[0]:7.1f}, {ref_R[1]:7.1f})  {err:8.1f}")
        if errs:
            print(f"  mean={np.mean(errs):.1f} px   max={np.max(errs):.1f} px")
        return np.mean(errs) if errs else float("nan")

    # ---- Conventions to try ----
    results = {}
    # 1) Current: world → camera → lens  (what parse_veo_calib does today)
    results["current"] = try_convention(
        "1. current: camera2lens · world2camera",
        camera2lens_L @ world2camera,
        camera2lens_R @ world2camera,
    )

    # 2) Add logic correction: treat what's called 'camera2world' as
    #    'logic2world', and use camera2logic to bridge to physical camera.
    #    world → logic → camera → lens
    results["logic_bridge"] = try_convention(
        "2. camera2lens · logic2camera · world2camera",
        camera2lens_L @ logic2camera @ world2camera,
        camera2lens_R @ logic2camera @ world2camera,
    )

    # 3) Opposite: camera2logic instead
    results["logic_inv"] = try_convention(
        "3. camera2lens · camera2logic · world2camera",
        camera2lens_L @ camera2logic @ world2camera,
        camera2lens_R @ camera2logic @ world2camera,
    )

    # 4) Presentation bridge
    results["presentation_bridge"] = try_convention(
        "4. camera2lens · presentation2camera · world2camera",
        camera2lens_L @ presentation2camera @ world2camera,
        camera2lens_R @ presentation2camera @ world2camera,
    )

    # 5) camera2presentation instead
    results["presentation_inv"] = try_convention(
        "5. camera2lens · camera2presentation · world2camera",
        camera2lens_L @ camera2presentation @ world2camera,
        camera2lens_R @ camera2presentation @ world2camera,
    )

    # 6) Both: logic · presentation (compose)
    results["both"] = try_convention(
        "6. camera2lens · logic2camera · presentation2camera · world2camera",
        camera2lens_L @ logic2camera @ presentation2camera @ world2camera,
        camera2lens_R @ logic2camera @ presentation2camera @ world2camera,
    )

    print("\n=== summary (mean residual, px) ===")
    for k, v in sorted(results.items(), key=lambda kv: kv[1]):
        print(f"  {k:25s} {v:6.1f}")


if __name__ == "__main__":
    main()
