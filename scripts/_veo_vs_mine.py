#!/usr/bin/env python3
"""Side-by-side: Veo's OWN panorama output (from saved web thumbnail) vs
my undistortion of the same camera. If a yardline bends in mine, it
should ALSO bend in Veo's — they both use a single-K+D rational model.

Our bot lens undistorted is at 2048x1024. Veo's thumbnail is 854x480
showing both lenses blended into one panorama. The panorama covers a
wider horizontal angle than a single lens, but the bot-half view is a
good visual approximation to the rightward slice of the Veo panorama.

Goal: overlay straight reference lines on both and eyeball the bending
at the yardlines.
"""

from pathlib import Path
import cv2
import numpy as np


VEO_THUMB = Path(
    "veo-site/Veo _ 13B MLS2 v Elk Grove_files/thumbnail-854x480(2).jpg")
MY_BOT = Path("data/outputs/football/fm2_t40min_bot_und.jpg")
OUT = Path("data/outputs/football/veo_vs_mine.jpg")


def draw_refs(img: np.ndarray, x_cols: list[int],
               y_horiz: list[int], label: str) -> np.ndarray:
    """Overlay vertical ref lines at x_cols and horizontal refs at y_horiz
    so the user can see any deviation between painted lines and straight
    references at a glance."""
    out = img.copy()
    H, W = out.shape[:2]
    # Vertical refs (for yardlines)
    for x in x_cols:
        cv2.line(out, (x, 0), (x, H - 1), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"x={x}", (x + 3, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    # Horizontal refs (for sidelines)
    for y in y_horiz:
        cv2.line(out, (0, y), (W - 1, y), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"y={y}", (6, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 220, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (6, 6), (550, 34), (0, 0, 0), -1)
    cv2.putText(out, label, (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    veo = cv2.imread(str(VEO_THUMB))
    mine = cv2.imread(str(MY_BOT))
    print(f"Veo thumb: {veo.shape}")
    print(f"My bot  : {mine.shape}")

    # Annotate Veo with reference lines at visible yardline x positions and
    # a horizontal ref along the far-sideline y position.
    veo_cols = [320, 420, 520]  # hand-picked near yardline centers
    veo_y = [195]               # far sideline approx
    veo_ref = draw_refs(
        veo, veo_cols, veo_y,
        "VEO panorama  (854x480 thumbnail from their viewer)")

    # My bot: undistorted at 2048x1024 — reference vertical lines at
    # corresponding yardline approximate x, horizontal ref at far sideline.
    my_cols = [800, 1050, 1300]
    my_y = [440]
    mine_ref = draw_refs(
        mine, my_cols, my_y,
        "MINE  undistorted bot lens (2048x1024)  — cv2.undistort(K,D)")

    # Rescale mine to same width as veo for side-by-side
    scale = veo_ref.shape[1] / mine_ref.shape[1]
    mine_scaled = cv2.resize(mine_ref, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
    gap = np.full((8, veo_ref.shape[1], 3), 30, dtype=np.uint8)
    stacked = np.vstack([veo_ref, gap, mine_scaled])
    cv2.imwrite(str(OUT), stacked, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {OUT}")

    # Also export a 2x-upscaled zoom crop of each around the midfield for a
    # truly high-resolution eyeball test of yardline bending
    veo_zoom = veo[100:, 300:700]
    mine_zoom = mine[500:, 850:1550]
    z_scale = 1200 / veo_zoom.shape[1]
    veo_zoom = cv2.resize(veo_zoom, None, fx=z_scale, fy=z_scale,
                           interpolation=cv2.INTER_CUBIC)
    # Scale mine to same width as veo_zoom
    m_scale = veo_zoom.shape[1] / mine_zoom.shape[1]
    mine_zoom = cv2.resize(mine_zoom, None, fx=m_scale, fy=m_scale,
                            interpolation=cv2.INTER_CUBIC)
    # Overlay vertical straight refs on both
    for im, lbl in [(veo_zoom, "VEO zoom"), (mine_zoom, "MINE zoom")]:
        H, W = im.shape[:2]
        for xpct in [0.25, 0.5, 0.75]:
            x = int(W * xpct)
            cv2.line(im, (x, 0), (x, H - 1), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(im, (6, 6), (300, 34), (0, 0, 0), -1)
        cv2.putText(im, lbl, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)
    # pad widths
    tw = max(veo_zoom.shape[1], mine_zoom.shape[1])
    def pad(img_in, w):
        if img_in.shape[1] == w:
            return img_in
        return np.hstack([img_in, np.full(
            (img_in.shape[0], w - img_in.shape[1], 3), 30, dtype=np.uint8)])
    veo_zoom = pad(veo_zoom, tw)
    mine_zoom = pad(mine_zoom, tw)
    gap2 = np.full((8, tw, 3), 30, dtype=np.uint8)
    zoom_stack = np.vstack([veo_zoom, gap2, mine_zoom])
    cv2.imwrite("data/outputs/football/veo_vs_mine_zoom.jpg",
                 zoom_stack, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote data/outputs/football/veo_vs_mine_zoom.jpg")


if __name__ == "__main__":
    main()
