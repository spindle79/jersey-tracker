#!/usr/bin/env python3
"""Overlay the projected pitch grid on a real frame using THREE conventions:
  A. Current (parse_veo_calib): camera2world · lens2camera
  B. Bundle-fit: adds a 6-DOF delta correction from _veo_bundle_fit
  C. Veo's selected_corners marked in RED for reference

Output: data/outputs/football/veo_overlay_compare.jpg (side-by-side).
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
from preview_calib import build_pitch_lines

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"
FRAME_TOP = ROOT / "data" / "outputs" / "football" / "fm2_t02min_top_und.jpg"  # undist not what we want
RAW_VIDEO = ROOT / "data" / "clips" / "full_match.mp4"
OUT = ROOT / "data" / "outputs" / "football" / "veo_overlay_compare.jpg"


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


def project_line_raw(line_world, R, t, K, D, yflip, W, H):
    pts = []
    segments = []
    for Xw in line_world:
        p = project(Xw, R, t, K, D, yflip)
        if p is None or not np.all(np.isfinite(p)):
            if pts:
                segments.append(np.array(pts))
                pts = []
        else:
            pts.append(p)
    if pts:
        segments.append(np.array(pts))
    return segments


def draw_segments(img, segs, color, thickness=2):
    for s in segs:
        if len(s) < 2:
            continue
        cv2.polylines(img, [s.astype(np.int32).reshape(-1, 1, 2)],
                      isClosed=False, color=color,
                      thickness=thickness, lineType=cv2.LINE_AA)


def bundle_fit(veo: VeoCalib, K_L, K_R):
    L = veo.field_length_m / 2.0
    W = veo.field_width_m / 2.0
    corners_world = {
        "cl": np.array([-L, 0, -W]), "cr": np.array([+L, 0, -W]),
        "fl": np.array([-L, 0, +W]), "fr": np.array([+L, 0, +W]),
    }
    sc = veo.selected_corners
    obs = []
    for name, Xw in corners_world.items():
        e = sc.get(name, {})
        eL = e.get("left", {}); eR = e.get("right", {})
        if eL.get("valid"):
            obs.append((Xw, "L", np.array([eL["stacked"][0]*2048,
                                            eL["stacked"][1]*1024])))
        if eR.get("valid"):
            obs.append((Xw, "R", np.array([eR["stacked"][0]*2048,
                                            eR["stacked"][1]*1024])))

    c2w = veo.camera2world

    def residuals(params):
        r = params[:3]; td = params[3:]
        R_d = rodrigues(r)
        T = np.eye(4); T[:3, :3] = R_d; T[:3, 3] = td
        c2w_new = T @ c2w
        w2c = np.linalg.inv(c2w_new)
        errs = []
        for Xw, which, px_ref in obs:
            l2c = veo.lens_left2camera if which == "L" else veo.lens_right2camera
            K = K_L if which == "L" else K_R
            D = veo.D_left if which == "L" else veo.D_right
            yflip = (which == "R")
            W2L = np.linalg.inv(l2c) @ w2c
            p = project(Xw, W2L[:3, :3], W2L[:3, 3], K, D, yflip)
            if p is None:
                errs.extend([1e4, 1e4])
            else:
                errs.extend((p - px_ref).tolist())
        return np.array(errs)

    res = least_squares(residuals, np.zeros(6), method='lm')
    return res.x


def main():
    raw = json.loads(VEO_JSON.read_text())
    veo = VeoCalib.from_json(raw)

    K_L = scale_K_uniform_cropped(veo.K_left_native, 3840, 2160, 2048, 1024)
    K_R = scale_K_uniform_cropped(veo.K_right_native, 3840, 2160, 2048, 1024)

    # Grab a raw frame
    cap = cv2.VideoCapture(str(RAW_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(120 * fps))  # t=120s
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read raw frame")

    H_full, W_full = frame.shape[:2]
    H_half = H_full // 2
    top = frame[:H_half].copy()
    bot = frame[H_half:].copy()
    # Also a BOT copy for the C (ref) panel
    top_ref = frame[:H_half].copy()
    bot_ref = frame[H_half:].copy()

    # --- extrinsics A: current convention ---
    c2w = veo.camera2world
    w2c = np.linalg.inv(c2w)
    W2L_L_A = np.linalg.inv(veo.lens_left2camera)  @ w2c
    W2L_R_A = np.linalg.inv(veo.lens_right2camera) @ w2c
    R_L_A, t_L_A = W2L_L_A[:3, :3], W2L_L_A[:3, 3]
    R_R_A, t_R_A = W2L_R_A[:3, :3], W2L_R_A[:3, 3]

    # --- extrinsics B: bundle-fit ---
    delta = bundle_fit(veo, K_L, K_R)
    print(f"Bundle-fit delta: rot(deg)={np.degrees(delta[:3])}  t(m)={delta[3:]}")
    R_d = rodrigues(delta[:3])
    T = np.eye(4); T[:3, :3] = R_d; T[:3, 3] = delta[3:]
    c2w_B = T @ c2w
    w2c_B = np.linalg.inv(c2w_B)
    W2L_L_B = np.linalg.inv(veo.lens_left2camera)  @ w2c_B
    W2L_R_B = np.linalg.inv(veo.lens_right2camera) @ w2c_B
    R_L_B, t_L_B = W2L_L_B[:3, :3], W2L_L_B[:3, 3]
    R_R_B, t_R_B = W2L_R_B[:3, :3], W2L_R_B[:3, 3]

    lines = build_pitch_lines(veo.field_length_m, veo.field_width_m,
                               samples_per_line=80)

    def overlay_on(img, R_, t_, K, D, yflip, color):
        for line in lines:
            segs = project_line_raw(line, R_, t_, K, D, yflip,
                                      img.shape[1], img.shape[0])
            draw_segments(img, segs, color, thickness=2)

    # A panel: current convention overlay, yellow
    overlay_on(top, R_L_A, t_L_A, K_L, veo.D_left,  False, (0, 255, 255))
    overlay_on(bot, R_R_A, t_R_A, K_R, veo.D_right, True,  (0, 255, 255))
    cv2.putText(top, "A: current  (yellow)", (12, 32),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    # B panel: bundle-fit overlay, green
    top_B = frame[:H_half].copy()
    bot_B = frame[H_half:].copy()
    overlay_on(top_B, R_L_B, t_L_B, K_L, veo.D_left,  False, (0, 255, 0))
    overlay_on(bot_B, R_R_B, t_R_B, K_R, veo.D_right, True,  (0, 255, 0))
    cv2.putText(top_B, "B: bundle-fit  (green)", (12, 32),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    # Mark Veo's selected corners as red circles
    sc = veo.selected_corners
    for name in ("cl", "cr", "fl", "fr"):
        entry = sc.get(name, {})
        eL = entry.get("left", {}); eR = entry.get("right", {})
        for panel in (top, top_B, top_ref):
            if eL.get("valid"):
                u, v = eL["stacked"][0]*2048, eL["stacked"][1]*1024
                cv2.circle(panel, (int(u), int(v)), 10, (0, 0, 255), 2,
                           cv2.LINE_AA)
        for panel in (bot, bot_B, bot_ref):
            if eR.get("valid"):
                u, v = eR["stacked"][0]*2048, eR["stacked"][1]*1024
                cv2.circle(panel, (int(u), int(v)), 10, (0, 0, 255), 2,
                           cv2.LINE_AA)

    cv2.putText(top_ref, "C: reference (red=Veo selected_corners)", (12, 32),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    def stack_lens(top_, bot_):
        gap = np.full((6, top_.shape[1], 3), 30, dtype=np.uint8)
        return np.vstack([top_, gap, bot_])

    panels = [stack_lens(top, bot),
               stack_lens(top_B, bot_B),
               stack_lens(top_ref, bot_ref)]

    # Label panels along top
    labels = ["A: current", "B: bundle-fit", "C: reference"]
    gap_h = np.full((6, panels[0].shape[1], 3), 30, dtype=np.uint8)
    # Side-by-side
    gap_v = np.full((panels[0].shape[0], 6, 3), 30, dtype=np.uint8)
    combo = np.hstack([panels[0], gap_v, panels[1], gap_v, panels[2]])
    # Shrink to fit display
    if combo.shape[1] > 3200:
        s = 3200 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s,
                            interpolation=cv2.INTER_AREA)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")


if __name__ == "__main__":
    main()
