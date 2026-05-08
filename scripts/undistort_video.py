#!/usr/bin/env python3
"""undistort_video.py — streamed fisheye undistortion for Veo per-lens footage.

Pipeline: ffmpeg decode → raw BGR frames via stdin pipe → cv2.remap (fast,
pre-computed maps) → raw BGR frames via stdout pipe → ffmpeg encode. The
encoder choice auto-detects your platform's best available hardware:

    macOS     → hevc_videotoolbox   (Apple Silicon GPU / Intel VT)
    NVIDIA    → hevc_nvenc          (NVENC, if visible to ffmpeg)
    AMD VAAPI → hevc_vaapi          (Linux with /dev/dri)
    Fallback  → libx264  CPU        (works everywhere)

Quality is controlled via the appropriate flag per encoder — see `-q` below.

Requirements
------------
Python:  python3 >= 3.9, opencv-python, numpy
Binary:  ffmpeg + ffprobe on PATH
        (on macOS:  `brew install ffmpeg`)
Optional: tqdm for a nicer progress bar

Usage
-----
  # Default: native 4K, auto-detected hardware encoder, quality ≈ 22
  python scripts/undistort_video.py \\
      --input  data/clips/full_match_left.mp4 \\
      --output data/clips/full_match_left_und.mp4 \\
      --lens   left

  # Force CPU encoder, adjust quality
  python scripts/undistort_video.py ... --encoder libx264 --q 20

  # Quick test on first 60 seconds
  python scripts/undistort_video.py ... --seconds 60

  # Downscale output to 1080p (halves encode time)
  python scripts/undistort_video.py ... --scale 0.5
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit("ERROR: opencv-python not installed. Run:\n"
             "    pip install opencv-python numpy\n")
try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: numpy not installed.  Run: pip install numpy")

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False


# ============================================================================
# Hardware encoder auto-detection
# ============================================================================

ENCODER_PRESETS = {
    # name:               (ffmpeg args template, quality-flag template)
    "hevc_videotoolbox":  ("-c:v hevc_videotoolbox -tag:v hvc1 -q:v {q}",
                            "hardware (Apple VideoToolbox HEVC)"),
    "h264_videotoolbox":  ("-c:v h264_videotoolbox -q:v {q}",
                            "hardware (Apple VideoToolbox H.264)"),
    "hevc_nvenc":         ("-c:v hevc_nvenc -tag:v hvc1 -preset p5 -cq {q}",
                            "hardware (NVIDIA NVENC HEVC)"),
    "h264_nvenc":         ("-c:v h264_nvenc -preset p5 -cq {q}",
                            "hardware (NVIDIA NVENC H.264)"),
    "hevc_vaapi":         ("-vaapi_device /dev/dri/renderD128 "
                            "-vf format=nv12,hwupload -c:v hevc_vaapi -qp {q}",
                            "hardware (VAAPI HEVC)"),
    "libx264":            ("-c:v libx264 -preset veryfast -crf {q}",
                            "software (libx264, CPU)"),
    "libx265":            ("-c:v libx265 -tag:v hvc1 -preset veryfast -crf {q}",
                            "software (libx265, CPU)"),
}

# Preference order per platform
PREFERENCE = {
    "Darwin":  ["hevc_videotoolbox", "h264_videotoolbox",
                 "libx264"],
    "Linux":   ["hevc_nvenc", "h264_nvenc",
                 "hevc_vaapi", "libx264"],
    "Windows": ["hevc_nvenc", "h264_nvenc", "libx264"],
}


def list_ffmpeg_encoders() -> set[str]:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return set()
    # Lines look like:  " V..... libx264  libx264 H.264 ..."
    names = set()
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return names


def test_encoder(name: str) -> bool:
    """Try encoding 1 frame through `name` to confirm the hardware
    encoder actually works at runtime (some are listed by ffmpeg but
    fail if the required GPU/driver is missing)."""
    preset, _ = ENCODER_PRESETS[name]
    args = preset.format(q=30).split()
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-v", "error",
             "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.1:r=5",
             *args, "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, check=False)
        return r.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def pick_encoder(user_choice: str | None) -> tuple[str, str]:
    """Return (encoder_name, description)."""
    available = list_ffmpeg_encoders()
    if user_choice:
        if user_choice not in available:
            sys.exit(f"ERROR: encoder '{user_choice}' not available in your "
                     f"ffmpeg build.\nAvailable: "
                     f"{sorted(a for a in available if a in ENCODER_PRESETS)}")
        return user_choice, ENCODER_PRESETS[user_choice][1]
    system = platform.system()
    prefs = PREFERENCE.get(system, ["libx264"])
    for name in prefs:
        if name in available and name in ENCODER_PRESETS:
            # Runtime-test hardware encoders — NVENC can be listed but
            # nonfunctional if no GPU is present, etc. libx264 is always fine.
            if name.startswith(("libx", "libopen")) or test_encoder(name):
                return name, ENCODER_PRESETS[name][1]
            print(f"  note: {name} is listed but failed a runtime test; "
                  f"trying next option...")
    sys.exit("ERROR: no working encoder available. Install ffmpeg with "
             "libx264 support (on macOS: `brew install ffmpeg`).")


# ============================================================================
# Calibration loading (inline so this script has no local imports)
# ============================================================================

def parse_flat_mat(s: str, r: int, c: int) -> np.ndarray:
    vals = [float(x) for x in s.split(",")]
    if len(vals) != r * c:
        raise ValueError(f"expected {r*c} floats, got {len(vals)}")
    return np.array(vals, dtype=np.float64).reshape(r, c)


def load_lens_calib(veo_json_path: Path, which: str
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Returns (K, D) at NATIVE resolution (3840×2160 per-lens)."""
    data = json.loads(veo_json_path.read_text())
    align = data["alignment"]
    K = parse_flat_mat(align[f"intrinsic_{which}"], 3, 3)
    D = np.array([float(x) for x in
                   align[f"distortion_{which}"].split(",")],
                  dtype=np.float64)
    return K, D


# ============================================================================
# Video probing
# ============================================================================

def probe_video(path: Path) -> dict:
    if not shutil.which("ffprobe"):
        sys.exit("ERROR: ffprobe not found. Install ffmpeg.")
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ], text=True)
    info = json.loads(out)
    v = info["streams"][0]
    num, den = v["r_frame_rate"].split("/")
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": float(num) / float(den),
        "duration": float(info["format"]["duration"]),
    }


# ============================================================================
# Main pipeline
# ============================================================================

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=None,
                    help="input mp4 (native per-lens 4K)")
    ap.add_argument("--output", type=Path, default=None,
                    help="output mp4 (undistorted)")
    ap.add_argument("--lens", choices=["left", "right"], default=None,
                    help="which lens's calibration to use")
    ap.add_argument("--veo-json", type=Path,
                    default=Path("data/calibration/veo_raw.json"),
                    help="path to veo_raw.json (default: data/calibration/veo_raw.json)")
    ap.add_argument("--start", type=float, default=None,
                    help="start at this many seconds from the beginning")
    ap.add_argument("--seconds", type=float, default=None,
                    help="limit output to N seconds (after --start)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="output scale factor: 1.0=4K, 0.5=1080p, 0.25=540p")
    ap.add_argument("--encoder", default=None,
                    help="force a specific ffmpeg encoder name "
                         "(default: auto-detect best hardware encoder)")
    ap.add_argument("--q", type=int, default=22,
                    help="quality: CRF for x264/x265, CQ for NVENC, qscale for "
                         "VideoToolbox. Lower = higher quality. Default 22.")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="newCameraMatrix alpha: 0=crop black borders, "
                         "1=keep all pixels (default 0)")
    ap.add_argument("--list-encoders", action="store_true",
                    help="print available encoders and exit")
    args = ap.parse_args()

    if args.list_encoders:
        avail = list_ffmpeg_encoders()
        print("Encoders available on your ffmpeg + recognized by this script:")
        seen: set[str] = set()
        for name in PREFERENCE.get(platform.system(), []) + list(ENCODER_PRESETS):
            if name in avail and name not in seen:
                _, desc = ENCODER_PRESETS[name]
                print(f"  {name:<22}  {desc}")
                seen.add(name)
        return

    # Required args check (deferred so --list-encoders works without them)
    for required_name in ("input", "output", "lens"):
        if getattr(args, required_name) is None:
            sys.exit(f"ERROR: --{required_name} is required "
                     f"(use --help for usage)")

    # Basic input checks
    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}")
    if not args.veo_json.exists():
        sys.exit(f"ERROR: veo_json not found: {args.veo_json}")

    # Calibration
    K, D = load_lens_calib(args.veo_json, args.lens)
    print(f"calibration: lens={args.lens}  "
          f"K=[fx={K[0,0]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}]  "
          f"|D|={len(D)} coefs")

    # Input probing
    info = probe_video(args.input)
    W, H, fps = info["width"], info["height"], info["fps"]
    duration = info["duration"]
    total_frames = int(round(duration * fps))
    print(f"input:  {W}×{H} @ {fps:.2f} fps, duration={duration/60:.1f} min, "
          f"~{total_frames} frames")

    # Output dimensions (scale, even)
    W_out = int(round(W * args.scale))
    H_out = int(round(H * args.scale))
    W_out -= W_out % 2
    H_out -= H_out % 2

    # Scale K to output resolution
    K_scaled = K.copy()
    for i in (0, 1):
        K_scaled[0, i] *= args.scale
        K_scaled[1, i] *= args.scale
    K_scaled[0, 2] *= args.scale
    K_scaled[1, 2] *= args.scale
    newK, _ = cv2.getOptimalNewCameraMatrix(
        K_scaled, D, (W_out, H_out), args.alpha, (W_out, H_out))
    map1, map2 = cv2.initUndistortRectifyMap(
        K_scaled, D, None, newK, (W_out, H_out), cv2.CV_16SC2)
    print(f"output: {W_out}×{H_out}  (scale={args.scale})  alpha={args.alpha}")

    # Pick encoder
    encoder, desc = pick_encoder(args.encoder)
    enc_args_template, _ = ENCODER_PRESETS[encoder]
    enc_args = enc_args_template.format(q=args.q).split()
    print(f"encoder: {encoder}  [{desc}]  q={args.q}")

    # Decoder command. Put -ss before -i for fast keyframe-accurate seek.
    dec_cmd = ["ffmpeg", "-hide_banner", "-v", "error"]
    if args.start is not None:
        dec_cmd += ["-ss", f"{args.start}"]
    dec_cmd += ["-i", str(args.input)]
    if args.seconds is not None:
        dec_cmd += ["-t", f"{args.seconds}"]
    if args.scale != 1.0:
        dec_cmd += ["-vf", f"scale={W_out}:{H_out}"]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    decoder = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE,
                                bufsize=10 * 1024 * 1024)

    # Encoder command
    args.output.parent.mkdir(parents=True, exist_ok=True)
    enc_cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", f"{fps:.5f}",
        "-i", "-",
        *enc_args,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(args.output),
    ]
    encoder_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                     bufsize=10 * 1024 * 1024)

    # Transcode loop
    frame_size = W_out * H_out * 3
    planned = int(round(args.seconds * fps)) if args.seconds else total_frames
    if HAVE_TQDM:
        pbar = tqdm(total=planned, unit="fr", dynamic_ncols=True,
                    smoothing=0.3)
    t0 = time.time()
    n = 0
    try:
        while True:
            buf = decoder.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(H_out, W_out, 3)
            und = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
            encoder_proc.stdin.write(und.tobytes())
            n += 1
            if HAVE_TQDM:
                pbar.update(1)
            elif n % 60 == 0:
                dt = time.time() - t0
                rate = n / max(dt, 1e-6)
                eta = (planned - n) / rate
                sys.stdout.write(
                    f"\r  frame {n}/{planned}  {100*n/planned:5.1f}%  "
                    f"{rate:5.1f} fps  eta {eta/60:5.1f} min")
                sys.stdout.flush()
    finally:
        if HAVE_TQDM:
            pbar.close()
        encoder_proc.stdin.close()
        decoder.terminate()
        encoder_proc.wait()
        decoder.wait()

    dt = time.time() - t0
    size_gb = args.output.stat().st_size / 1e9
    print(f"\ndone: {n} frames in {dt/60:.1f} min = {n/dt:.1f} fps")
    print(f"output: {args.output}  ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
