#!/usr/bin/env python3
"""
export_vrs.py - unpack an Aria Gen 2 recording into plain files (run on the Orin).

Writes <name>_export/ and <name>_export.zip containing:
  rgb/000123.jpg               RGB camera, 640x480
  slam-front-left/000123.jpg   the 4 SLAM cameras, matched to each RGB frame
  frames.csv                   frame number, timestamps of every image
  calibration.json             every camera: model, parameters, pose on the glasses, size
  vio.jsonl, handtracking.jsonl, eyegaze.jsonl, imu-*.jsonl   (whatever the recording has)
  streams.txt                  list of everything in the file

Usage:
  python export_vrs.py ~/aria_stacking/recordings/Test_3_20261130_122733.vrs
  python export_vrs.py FILE.vrs --fps 10 --start 0 --seconds 90
"""
import argparse
import csv
import json
import os
import shutil
import sys

import cv2
import numpy as np
from projectaria_tools.core import data_provider

SLAM = ["slam-front-left", "slam-front-right", "slam-side-left", "slam-side-right"]
OTHER = ["vio", "vio_high_frequency", "handtracking", "eyegaze", "imu-left", "imu-right"]
MAX_OTHER = {"vio_high_frequency": 20000, "imu-left": 20000, "imu-right": 20000}


def ser(o, depth=0):
    """Turn any SDK object into plain JSON (numbers, lists, dicts)."""
    if depth > 6:
        return repr(o)
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (list, tuple)):
        return [ser(x, depth + 1) for x in o]
    if isinstance(o, dict):
        return {str(k): ser(v, depth + 1) for k, v in o.items()}
    for m in ("to_matrix", "to_numpy_array"):
        f = getattr(o, m, None)
        if callable(f):
            try:
                return np.asarray(f()).tolist()
            except Exception:
                pass
    try:
        return np.asarray(o, dtype=float).tolist()
    except Exception:
        pass
    out = {}
    for k in dir(o):
        if k.startswith("_"):
            continue
        try:
            v = getattr(o, k)
        except Exception:
            continue
        if callable(v):
            continue
        out[k] = ser(v, depth + 1)
    return out if out else repr(o)


def calib_json(p):
    c = p.get_device_calibration()
    cams = {}
    for lab in c.get_camera_labels():
        cc = c.get_camera_calib(lab)
        d = {"label": lab}
        for name, f in [("model", "get_model_name"), ("params", "get_projection_params"),
                        ("image_size", "get_image_size"), ("valid_radius", "get_valid_radius"),
                        ("T_device_camera", "get_transform_device_camera")]:
            try:
                d[name] = ser(getattr(cc, f)())
            except Exception as e:
                d[name] = f"n/a ({e})"
        cams[lab] = d
    out = {"cameras": cams}
    try:
        from projectaria_tools.core import calibration as C
        out["device_json"] = json.loads(C.device_calibration_to_json_string(c))
    except Exception as e:
        out["device_json"] = f"n/a ({e})"
    return out


def get_image(p, sid, i):
    img, rec = p.get_image_data_by_index(sid, i)
    return img.to_numpy_array(), rec.capture_timestamp_ns


def nearest(p, sid, t_ns):
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    img, rec = p.get_image_data_by_time_ns(sid, t_ns, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
    return img.to_numpy_array(), rec.capture_timestamp_ns


def dump_stream(p, sid, label, path, limit):
    """Write one JSON line per record, trying the data getters the SDK offers."""
    n = p.get_num_data(sid)
    getters = [g for g in dir(p) if g.startswith("get_") and g.endswith("_by_index")]
    fn = None
    for g in getters:                                   # find the getter that works for this stream
        try:
            getattr(p, g)(sid, 0)
            fn = getattr(p, g)
            if "image" not in g:
                break
        except Exception:
            continue
    if fn is None:
        return f"{label}: no reader found"
    step = max(1, n // limit) if limit else 1
    with open(path, "w") as f:
        for i in range(0, n, step):
            try:
                f.write(json.dumps(ser(fn(sid, i))) + "\n")
            except Exception as e:
                f.write(json.dumps({"error": str(e), "index": i}) + "\n")
    return f"{label}: {n} records via {fn.__name__} (every {step})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vrs")
    ap.add_argument("--fps", type=float, default=10.0, help="RGB frames per second to keep")
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the start")
    ap.add_argument("--seconds", type=float, default=0.0, help="length to export (0 = all)")
    args = ap.parse_args()

    vrs = os.path.expanduser(args.vrs)
    out = os.path.splitext(vrs)[0] + "_export"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    p = data_provider.create_vrs_data_provider(vrs)

    with open(os.path.join(out, "streams.txt"), "w") as f:
        for s in p.get_all_streams():
            f.write(f"{s}\t{p.get_label_from_stream_id(s)}\t{p.get_num_data(s)}\n")
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(calib_json(p), f, indent=1)
    print("calibration saved")

    rgb = p.get_stream_id_from_label("camera-rgb")
    slam = {}
    for lab in SLAM:
        try:
            slam[lab] = p.get_stream_id_from_label(lab)
            os.makedirs(os.path.join(out, lab))
        except Exception:
            print("missing stream", lab)
    os.makedirs(os.path.join(out, "rgb"))

    n = p.get_num_data(rgb)
    t_first = get_image(p, rgb, 0)[1]
    t_last = get_image(p, rgb, n - 1)[1]
    rate = (n - 1) / max(1e-9, (t_last - t_first) / 1e9)
    step = max(1, int(round(rate / args.fps)))
    t0 = t_first + args.start * 1e9
    t1 = t0 + args.seconds * 1e9 if args.seconds > 0 else t_last
    print(f"RGB: {n} frames at {rate:.1f} fps, keeping every {step}")

    rows = []
    for i in range(0, n, step):
        img, t = get_image(p, rgb, i)
        if t < t0 or t > t1:
            continue
        k = len(rows)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        small = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out, "rgb", f"{k:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        row = {"frame": k, "rgb_index": i, "rgb_t_ns": t, "rgb_w": img.shape[1], "rgb_h": img.shape[0]}
        for lab, sid in slam.items():
            try:
                s_img, s_t = nearest(p, sid, t)
                cv2.imwrite(os.path.join(out, lab, f"{k:06d}.jpg"), s_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                row[lab + "_t_ns"] = s_t
            except Exception as e:
                row[lab + "_t_ns"] = -1
        rows.append(row)
        if k % 50 == 0:
            print(f"  frame {k}  ({(t - t_first) / 1e9:.1f} s)")
    with open(os.path.join(out, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for lab in OTHER:
        try:
            sid = p.get_stream_id_from_label(lab)
        except Exception:
            continue
        print(dump_stream(p, sid, lab, os.path.join(out, lab + ".jsonl"), MAX_OTHER.get(lab, 0)))

    shutil.make_archive(out, "zip", out)
    mb = os.path.getsize(out + ".zip") / 1e6
    print(f"\nDone: {out}.zip  ({mb:.0f} MB, {len(rows)} frames)")


if __name__ == "__main__":
    sys.exit(main())
