#!/usr/bin/env python3
"""
detect_objects.py - find the three stacking objects in an Aria Gen 2 recording.

Objects (detected by colour, only on the table):
  BOTTOM  green spiral notebook  (largest)
  MIDDLE  white box carton
  TOP     small teal/blue box    (smallest)

Usage:
  python detect_objects.py <recording.vrs> [-o out.mp4] [--show] [--debug]

  -o       output video with boxes + labels (default: <recording>_detected.mp4)
  --show   also show a live window while processing (press q to quit)
  --debug  also save the colour masks of every 10th frame to ./debug_masks/

v5: the room light is very warm (everything looks orange to the camera), so each
frame is colour-corrected first, and objects are only accepted on the table.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from projectaria_tools.core import data_provider

# ---------------------------------------------------------------------------
# Colour ranges in OpenCV HSV (H: 0-179, S: 0-255, V: 0-255), measured on
# colour-corrected frames from Correct-Recording-1. Tune here if needed.
# ---------------------------------------------------------------------------
OBJECTS = [
    # name,             label,    HSV low,        HSV high,         box colour (BGR)
    ("green notebook",  "BOTTOM", (33, 35, 40),   (85, 255, 255),   (0, 200, 0)),
    ("white carton",    "MIDDLE", (0, 0, 130),    (179, 60, 255),   (255, 255, 255)),
    ("teal small box",  "TOP",    (85, 45, 20),   (118, 255, 200),  (255, 160, 0)),
]
TABLE = ((12, 110, 40), (32, 255, 255))

# Fallback colour ranges, tried only when the main range finds nothing. On the live stream the carton looks
# warm off-white (orange hue, medium saturation); the wall looks yellow-green-grey, so
# limiting the hue keeps the wall out.
EXTRA_RANGES = {
    "white carton": [((0, 0, 85), (21, 95, 255))],
}   # light wood after colour correction

WORK_WIDTH = 640          # frames are resized to this width for speed
MIN_AREA_FRAC = 0.0008    # smallest blob kept (the small box is ~0.3% of a frame)
MAX_AREA_FRAC = 0.25
OUT_FPS = 10
ROTATE = None             # e.g. cv2.ROTATE_90_CLOCKWISE if your video comes out sideways


def find_rgb_stream(provider):
    for label in ("camera-rgb", "camera_rgb", "rgb"):
        try:
            sid = provider.get_stream_id_from_label(label)
            if sid is not None:
                return sid, label
        except Exception:
            pass
    for sid in provider.get_all_streams():
        label = provider.get_label_from_stream_id(sid)
        if "rgb" in label.lower():
            return sid, label
    print("Could not find the RGB stream. Streams in this file:")
    for sid in provider.get_all_streams():
        print("  ", sid, provider.get_label_from_stream_id(sid))
    sys.exit(1)


def to_bgr(img):
    if ROTATE is not None:
        img = cv2.rotate(img, ROTATE)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def wb_gains(frame):
    """White-patch correction: make the brightest 5% of pixels neutral grey."""
    r = np.percentile(frame.reshape(-1, 3), 95, axis=0).astype(np.float32)
    return r.max() / np.maximum(r, 1)


def white_balance(frame, gains):
    return np.clip(frame.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def table_region(hsv):
    """Filled outline of the table, so walls/screens/keyboard are ignored."""
    t = cv2.inRange(hsv, np.array(TABLE[0]), np.array(TABLE[1]))
    t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # join wood-grain speckle
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region = np.zeros(t.shape, np.uint8)
    if cs:
        big = max(cs, key=cv2.contourArea)
        cv2.fillPoly(region, [cv2.convexHull(big)], 255)
        region = cv2.dilate(region, np.ones((25, 25), np.uint8))
    return region


def _best_blob(m, name, lo_a, hi_a):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        if not (lo_a <= a <= hi_a):
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.3 <= w / float(h) <= 3.3):   # thin slivers: wall edges etc.
            continue
        min_fill = 0.25 if name == "green notebook" else 0.45   # notebook is often partly covered
        if a / float(w * h) < min_fill:        # books and boxes are roughly rectangular
            continue
        if best is None or a > best[4]:
            best = (x, y, w, h, a)
    return best


def detect(frame_bgr, gains):
    smooth = cv2.GaussianBlur(white_balance(frame_bgr, gains), (7, 7), 0)  # remove sensor noise
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    region = table_region(hsv)
    H, W = frame_bgr.shape[:2]
    lo_a, hi_a = MIN_AREA_FRAC * H * W, MAX_AREA_FRAC * H * W
    found, masks = {}, {}
    for name, _label, lo, hi, _col in OBJECTS:
        # main colour range first; extra ranges only if the main one finds nothing
        for rlo, rhi in [(lo, hi)] + EXTRA_RANGES.get(name, []):
            m = cv2.inRange(hsv, np.array(rlo), np.array(rhi))
            m = cv2.bitwise_and(m, region)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            masks[name] = m
            best = _best_blob(m, name, lo_a, hi_a)
            if best:
                break
        if best:
            found[name] = best
    return found, masks


def draw(frame, found, t_sec):
    for name, label, _lo, _hi, col in OBJECTS:
        if name not in found:
            continue
        x, y, w, h, _ = found[name]
        cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
        cv2.putText(frame, label, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    status = f"t={t_sec:5.1f}s  objects seen: {len(found)}/3"
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vrs")
    ap.add_argument("-o", "--output")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    out_path = args.output or os.path.splitext(args.vrs)[0] + "_detected.mp4"
    provider = data_provider.create_vrs_data_provider(args.vrs)
    sid, label = find_rgb_stream(provider)
    n = provider.get_num_data(sid)
    print(f"RGB stream '{label}': {n} frames")
    if args.debug:
        os.makedirs("debug_masks", exist_ok=True)

    writer, t0, gains = None, None, None
    counts = {name: 0 for name, *_ in OBJECTS}
    for i in range(n):
        img, rec = provider.get_image_data_by_index(sid, i)
        t_ns = rec.capture_timestamp_ns
        t0 = t_ns if t0 is None else t0
        t_sec = (t_ns - t0) / 1e9

        frame = to_bgr(img.to_numpy_array())
        scale = WORK_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, (WORK_WIDTH, int(frame.shape[0] * scale)))
        if gains is None:                       # colour correction fixed from the first frame
            gains = wb_gains(frame)
            print("colour correction gains (B, G, R):", np.round(gains, 2))

        found, masks = detect(frame, gains)
        for name in found:
            counts[name] += 1
        draw(frame, found, t_sec)

        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (w, h))
        writer.write(frame)

        if args.debug and i % 10 == 0:
            for name, m in masks.items():
                cv2.imwrite(f"debug_masks/{i:04d}_{name.replace(' ', '_')}.png", m)

        if args.show:
            cv2.imshow("detections", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        print(f"\rframe {i + 1}/{n}", end="")

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\nSaved {out_path}")
    print("Frames each object was detected in:")
    for name, label, *_ in OBJECTS:
        print(f"  {label:6s} {name:16s} {counts[name]}/{n}")


if __name__ == "__main__":
    main()
