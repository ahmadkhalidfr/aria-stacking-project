#!/usr/bin/env python3
"""
export_vio.py - save the glasses' head-motion track (VIO) from a recording as plain JSON.

Usage:
  python export_vio.py ~/aria_stacking/recordings/Test_3_20261130_122733.vrs
Writes <name>_vio.json and prints what it found.
"""
import json
import os
import sys

import numpy as np
from projectaria_tools.core import data_provider


def ser(o, depth=0):
    if depth > 5:
        return repr(o)
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (list, tuple)):
        return [ser(x, depth + 1) for x in o]
    for m in ("to_matrix", "to_numpy_array"):
        f = getattr(o, m, None)
        if callable(f):
            try:
                return np.asarray(f()).tolist()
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


def unwrap(sd, report):
    """A SensorData record hides its content behind a method such as vio_data()."""
    names = [n for n in dir(sd) if not n.startswith("_") and callable(getattr(sd, n))]
    for n in names:
        if "vio" in n or n.endswith("_data"):
            try:
                v = getattr(sd, n)()
            except Exception:
                continue
            if v is not None and not isinstance(v, (int, float, str)):
                if report:
                    print("   content via SensorData.%s()" % n)
                return v
    if report:
        print("   SensorData methods:", names)
    return sd


def main():
    vrs = os.path.expanduser(sys.argv[1])
    p = data_provider.create_vrs_data_provider(vrs)
    print("provider methods with 'vio':", [m for m in dir(p) if "vio" in m.lower()])
    out = {}
    for label in ("vio", "vio_high_frequency"):
        try:
            sid = p.get_stream_id_from_label(label)
        except Exception:
            continue
        n = p.get_num_data(sid)
        recs, how = [], None
        direct = [m for m in dir(p) if "vio" in m.lower() and m.endswith("by_index")]
        for i in range(n if label == "vio" else min(n, 20000)):
            if label == "vio_high_frequency" and i % 20:      # ~40 Hz is plenty
                continue
            item = None
            for m in direct:
                try:
                    item = getattr(p, m)(sid, i)
                    how = how or m
                    break
                except Exception:
                    continue
            if item is None:
                item = unwrap(p.get_sensor_data_by_index(sid, i), report=(i == 0))
                how = how or "get_sensor_data_by_index"
            recs.append(ser(item))
        print(f"{label}: {n} records, read with {how}; first record keys:",
              list(recs[0].keys())[:20] if recs and isinstance(recs[0], dict) else str(recs[0])[:200])
        out[label] = recs
    dst = os.path.splitext(vrs)[0] + "_vio.json"
    json.dump(out, open(dst, "w"))
    print("saved", dst, "%.1f MB" % (os.path.getsize(dst) / 1e6))


if __name__ == "__main__":
    main()
