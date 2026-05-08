#!/usr/bin/env python3
"""Local-contrast line mask: yardlines are locally brighter than surrounding
grass even when not globally white. For each row, subtract a wide horizontal
median and threshold on the residual. Save overlays for the undistorted
top/bot halves so we can verify yardline coverage visually."""

from pathlib import Path
import cv2
import numpy as np


DIR = Path("data/outputs/football")
OUT = Path("data/outputs/football/line_mask_overlay.jpg")


def local_contrast_line_mask(img: np.ndarray, horizon_y: int,
                              window: int = 41,
                              delta: int = 12) -> np.ndarray:
    """Each pixel: G+R brightness minus its horizontal median over `window`.
    If the residual is > delta, mark as line pixel. Works for lines that
    are locally brighter than grass even if not globally white."""
    # Use G+R since field is green — lines have extra R compared to grass
    g = img[:, :, 1].astype(np.int32)
    r = img[:, :, 2].astype(np.int32)
    brightness = (g + r).astype(np.uint8)  # 0..510 → safe to cast after np.clip? No — explicit.
    brightness = np.clip((img[:, :, 1].astype(np.int32)
                          + img[:, :, 2].astype(np.int32)) // 2,
                         0, 255).astype(np.uint8)
    # Horizontal median filter (1D along x per row)
    ksize = window | 1
    # cv2.medianBlur is 2D — use sepFilter2D with a box for approximate median
    # Actually easier: use a rolling mean, it's close enough for background
    kernel = np.ones((1, ksize), dtype=np.float32) / ksize
    bg = cv2.filter2D(brightness.astype(np.float32), -1, kernel)
    resid = brightness.astype(np.int32) - bg.astype(np.int32)
    mask = (resid >= delta).astype(np.uint8) * 255
    mask[:horizon_y] = 0
    # Clean up: remove isolated noise, keep thin structures
    # Small opening to remove single-pixel noise
    kernel_o = np.ones((2, 2), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_o)
    return mask


def overlay(img, m, col=(0, 0, 255)):
    out = img.copy()
    out[m > 0] = (np.array(col, dtype=np.float32) * 0.7
                  + out[m > 0].astype(np.float32) * 0.3).astype(np.uint8)
    return out


def add_grid(img, step=100, col=(60, 120, 180)):
    out = img.copy()
    H, W = out.shape[:2]
    for y in range(step, H, step):
        cv2.line(out, (0, y), (W - 1, y), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"y={y}", (6, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for x in range(step, W, step):
        cv2.line(out, (x, 0), (x, H - 1), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"x={x}", (x + 4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return out


def main():
    top = cv2.imread(str(DIR / "fm2_t40min_top_und.jpg"))
    bot = cv2.imread(str(DIR / "fm2_t40min_bot_und.jpg"))

    for name, img, horizon in [("top", top, 370), ("bot", bot, 430)]:
        m = local_contrast_line_mask(img, horizon)
        n = int((m > 0).sum())
        print(f"{name}: mask N={n}")
        ov = overlay(img, m)
        ov = add_grid(ov)
        cv2.rectangle(ov, (8, 8), (450, 36), (0, 0, 0), -1)
        cv2.putText(ov,
                    f"{name} local-contrast mask  N={n}",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(DIR / f"line_mask_{name}.jpg"),
                    ov, [cv2.IMWRITE_JPEG_QUALITY, 88])

    t_ov = overlay(top, local_contrast_line_mask(top, 370))
    b_ov = overlay(bot, local_contrast_line_mask(bot, 430))
    t_ov = add_grid(t_ov, step=50)
    b_ov = add_grid(b_ov, step=50)
    # shrink
    def thumb(img, w=1700):
        s = w / img.shape[1]
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t_ov = thumb(t_ov)
    b_ov = thumb(b_ov)
    gap = np.full((8, t_ov.shape[1], 3), 30, dtype=np.uint8)
    out = np.vstack([t_ov, gap, b_ov])
    cv2.imwrite(str(OUT), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
