#!/usr/bin/env python3
"""
preview_undistort_split.py — test the "two-sensor stitch" hypothesis by
splitting each raw lens at the seam y (in raw coords) and undistorting each
strip with its OWN principal-point cy.

Rationale
---------
Diagnostic showed a ~1° angle break in painted pitch lines at undistorted
y≈766 across 5 sampled bands, with near-zero position jump and near-zero
X-clustering — i.e. a HORIZONTAL seam consistent with a two-sensor stitch.

IMPORTANT mathematical caveat (see also MEMORY.md)
---------
Splitting and applying the SAME K+D (same cx, cy, D) to each strip gives
BIT-IDENTICAL output to undistorting the whole image. To produce a different
result, we must vary *something* per strip. This script varies cy per strip
on the hypothesis that each physical sensor has its own optical center.

Three variants are produced side-by-side for each lens:
  A) whole-image baseline (current match.json K+D)
  B) split at seam, each strip uses shifted cy = strip center
  C) split at seam, each strip uses shifted cy = seam edge
     (treats seam as the boundary between two sensors)

None of these is "right" — without per-sensor calibration all we can do is
guess at the true optical centers. The goal is to empirically show how
sensitive the kink is to cy choice and to give Adam a visual comparison.

Output: data/outputs/undistort_split_compare.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_manual import build_remap  # noqa: E402


def forward_project_y(K: np.ndarray, D: np.ndarray,
                      u_undist: float, v_undist: float) -> tuple[float, float]:
    """Forward-project a single (u, v) undistorted pixel through K+D into
    the raw distorted pixel coords. Uses the same rational model as
    _rational_distort / build_remap."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xn = (u_undist - cx) / fx
    yn = (v_undist - cy) / fy
    D = np.asarray(D, dtype=np.float64).ravel()
    k1, k2, p1, p2 = D[0], D[1], D[2], D[3]
    k3 = D[4] if D.size > 4 else 0.0
    k4 = D[5] if D.size > 5 else 0.0
    k5 = D[6] if D.size > 6 else 0.0
    k6 = D[7] if D.size > 7 else 0.0
    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    u_raw = fx * xd + cx
    v_raw = fy * yd + cy
    return u_raw, v_raw


def map_undist_seam_to_raw(K: np.ndarray, D: np.ndarray, W: int,
                            y_undist: float, samples: int = 9) -> float:
    """Find the raw y value of the horizontal seam by forward-projecting a
    row of undistorted (u, y_undist) points and taking the median raw y."""
    us = np.linspace(0, W - 1, samples)
    ys_raw = [forward_project_y(K, D, u, y_undist)[1] for u in us]
    return float(np.median(ys_raw)), ys_raw


def undistort_with_custom_K(img: np.ndarray, K_src: np.ndarray, D: np.ndarray,
                             new_K: np.ndarray,
                             out_W: int, out_H: int) -> np.ndarray:
    """Undistort using build_remap but route output through new_K.

    K_src is used to map distorted-normalized back to source pixels.
    new_K defines the output-frame geometry (what cx, cy the output is
    treated as having).
    """
    map_x, map_y = build_remap(K_src, D, new_K, out_W, out_H)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def variant_whole(img: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Variant A: baseline, whole-image undistort with match.json K+D."""
    H, W = img.shape[:2]
    return undistort_with_custom_K(img, K, D, K, W, H)


def variant_split_cy_per_strip(img: np.ndarray, K: np.ndarray, D: np.ndarray,
                                 y_seam_undist: float,
                                 cy_mode: str = "center") -> np.ndarray:
    """Variants B/C: split the raw image at the mapped seam y, apply K+D to
    each strip independently with a per-strip cy.

    cy_mode:
      "center" — cy_strip = middle of each strip (variant B)
      "seam"   — cy_strip = seam edge (top for lower strip, bottom for upper)
                 (variant C)
    """
    H, W = img.shape[:2]
    # Map the undistorted seam y into raw image coords
    y_seam_raw, _ = map_undist_seam_to_raw(K, D, W, y_seam_undist)
    y_seam_raw_int = int(round(y_seam_raw))
    y_seam_raw_int = max(1, min(H - 1, y_seam_raw_int))

    upper_raw = img[:y_seam_raw_int]
    lower_raw = img[y_seam_raw_int:]
    H_up, H_lo = upper_raw.shape[0], lower_raw.shape[0]

    # Set principal points per strip (hypothesis-dependent)
    if cy_mode == "center":
        cy_upper = H_up / 2.0
        cy_lower = H_lo / 2.0
    elif cy_mode == "seam":
        cy_upper = H_up - 1.0  # bottom of upper strip
        cy_lower = 0.0         # top of lower strip
    else:
        raise ValueError(cy_mode)

    # Build per-strip K (same fx, fy, cx; shifted cy)
    K_up = K.copy()
    K_up[1, 2] = cy_upper
    K_lo = K.copy()
    K_lo[1, 2] = cy_lower

    # Undistort each strip independently; output is the same size as the strip
    und_up = undistort_with_custom_K(upper_raw, K_up, D, K_up, W, H_up)
    und_lo = undistort_with_custom_K(lower_raw, K_lo, D, K_lo, W, H_lo)

    # Stack back together
    return np.vstack([und_up, und_lo]), y_seam_raw_int


def label_panel(img: np.ndarray, label: str,
                seam_undist_y: float | None = None) -> np.ndarray:
    """Draw a small text label + optional seam marker on the image."""
    out = img.copy()
    cv2.rectangle(out, (6, 6), (6 + 14 * len(label), 36), (0, 0, 0), -1)
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if seam_undist_y is not None:
        y = int(round(seam_undist_y))
        cv2.line(out, (0, y), (out.shape[1] - 1, y),
                 (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path,
                    default=Path("data/calibration/match.json"))
    ap.add_argument("--video", type=Path,
                    default=Path("data/clips/test_clip_120s.mp4"))
    ap.add_argument("--frame-sec", type=float, default=60.0)
    ap.add_argument("--y-seam-undist", type=float, default=766.0,
                    help="Horizontal seam y in undistorted coords "
                         "(default 766 from painted-line diagnostic)")
    ap.add_argument("--output", type=Path,
                    default=Path("data/outputs/undistort_split_compare.jpg"))
    args = ap.parse_args()

    with args.calibration.open() as f:
        calib = json.load(f)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.frame_sec * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame")

    H_full, W_full = frame.shape[:2]
    mid = H_full // 2
    halves = {"top": frame[:mid], "bot": frame[mid:]}

    all_panels = []
    for name, img in halves.items():
        K = np.array(calib["cameras"][name]["lens"]["K"], dtype=np.float64)
        D = np.array(calib["cameras"][name]["lens"]["D"], dtype=np.float64)
        H, W = img.shape[:2]
        y_seam_raw, ys_raw_samples = map_undist_seam_to_raw(
            K, D, W, args.y_seam_undist)
        print(f"[{name}] K: fx={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
        print(f"       undist seam y={args.y_seam_undist:.0f} -> raw y={y_seam_raw:.1f}")
        print(f"       raw seam y samples across width: "
              f"min={min(ys_raw_samples):.1f} max={max(ys_raw_samples):.1f}")

        # --- Variant A: whole-image baseline ---
        und_A = variant_whole(img, K, D)

        # --- Variant B: split, cy = strip center ---
        und_B, y_cut_B = variant_split_cy_per_strip(
            img, K, D, args.y_seam_undist, cy_mode="center")

        # --- Variant C: split, cy = seam edge ---
        und_C, y_cut_C = variant_split_cy_per_strip(
            img, K, D, args.y_seam_undist, cy_mode="seam")

        # --- Quick identity check: Variant A with SAME K+D split at same y
        #     using cy UNCHANGED should be pixelwise identical to whole-image.
        #     (Documenting this as a sanity check.)
        print(f"       raw cut at y={y_cut_B}; producing variants A/B/C")

        # Label panels and show the undistorted seam location
        p_A = label_panel(und_A, f"{name}: A (whole)",
                          seam_undist_y=args.y_seam_undist)
        p_B = label_panel(und_B, f"{name}: B (split, cy=strip center)",
                          seam_undist_y=args.y_seam_undist)
        p_C = label_panel(und_C, f"{name}: C (split, cy=seam edge)",
                          seam_undist_y=args.y_seam_undist)
        # Also show raw with the cut line
        raw_marked = img.copy()
        cv2.line(raw_marked, (0, y_cut_B), (W - 1, y_cut_B),
                 (0, 0, 255), 1, cv2.LINE_AA)
        p_raw = label_panel(raw_marked, f"{name}: raw (cut at y={y_cut_B})")

        gap_col = np.full((H, 6, 3), 40, dtype=img.dtype)
        row = np.hstack([p_raw, gap_col, p_A, gap_col, p_B, gap_col, p_C])
        all_panels.append(row)

    gap_row = np.full((10, all_panels[0].shape[1], 3), 40, dtype=frame.dtype)
    combined = np.vstack([all_panels[0], gap_row, all_panels[1]])
    # Downscale for viewing
    if combined.shape[1] > 3600:
        s = 3600 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s,
                              interpolation=cv2.INTER_AREA)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.output}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
