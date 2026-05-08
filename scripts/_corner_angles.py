#!/usr/bin/env python3
"""Compute the yaw/pitch a virtual camera needs to look AT a given world
point from the Veo camera's position. Use these for corner-view renders."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
raw = json.loads((ROOT / "data/calibration/veo_raw.json").read_text())
a = raw["alignment"]


def parse_mat(s, r, c):
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


c2w = parse_mat(a["camera2world"], 4, 4)
R = c2w[:3, :3]
t = c2w[:3, 3]
L = float(a["field_length"]) / 2.0
W = float(a["field_width"]) / 2.0

points = {
    "far-left corner    ":  np.array([-L, 0,  +W]),
    "near-left corner   ":  np.array([-L, 0,  -W]),  # same sideline as camera
    "left goal center   ":  np.array([-L, 0,   0]),
    "field center       ":  np.array([0,  0,   0]),
    "right goal center  ":  np.array([+L, 0,   0]),
    "far-right corner   ":  np.array([+L, 0,  +W]),
    "near-right corner  ":  np.array([+L, 0,  -W]),  # same sideline as camera
    "sideline @ x=-20   ":  np.array([-20, 0, -W]),
    "sideline @ x=+20   ":  np.array([+20, 0, -W]),
}

print(f"Camera at world {t}  (note: x={t[0]:.2f} — camera is off-center)")
print(f"Field size: {2*L}m × {2*W}m")
print()
print(f"{'target':20s}  {'yaw (deg)':>10s}  {'pitch (deg)':>12s}  {'dist (m)':>9s}")
for name, p in points.items():
    d_world = p - t
    dist = float(np.linalg.norm(d_world))
    d_cam = R.T @ d_world
    d_cam /= np.linalg.norm(d_cam)
    # yaw: angle in camera XZ plane (around Y axis)
    # pitch: elevation above/below XZ plane (sin(-pitch) = y component with Y=down)
    yaw = np.degrees(np.arctan2(d_cam[0], d_cam[2]))
    pitch = -np.degrees(np.arcsin(d_cam[1]))
    print(f"{name:20s}  {yaw:>+9.1f}°  {pitch:>+11.1f}°  {dist:>8.1f}m")
