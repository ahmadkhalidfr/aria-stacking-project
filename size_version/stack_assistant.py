#!/usr/bin/env python3
"""
stack_assistant.py - size-based stacking assistant for Aria Gen 2 (live, with hand skeleton).

  * Working area = inside the black marker box on the table.
  * Any three items: ranked by footprint (LARGE, MEDIUM, SMALL) when first seen apart.
  * Any building order is fine; an item may only go on a BIGGER item.
  * Wrong placements, items outside the area, and "hand over a smaller item while
    holding a bigger one" are shown on screen AND spoken through the glasses.
  * The hand skeleton the glasses track is drawn on the video.

Needs stack_detect.py and stack_tracker.py in the same folder.

Usage:
  python stack_assistant.py                         # live over USB
  python stack_assistant.py --interface wifi_sta    # live over Wi-Fi
  python stack_assistant.py --save ~/session        # also save raw + annotated .avi
  python stack_assistant.py --replay file.vrs|.avi  # test on a recording (no glasses needed)

Keys in the window: r = restart, q = quit (or Ctrl+C once in the terminal).
"""
import argparse
import glob
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

import stack_detect as SD
import stack_tracker as ST
import sheet_detect as SHD
try:
    import aria_geom as AG
    import world_box as WB
    import gaze_aim as GA
except Exception:                     # 3D files missing: run without head tracking
    AG = WB = GA = None

SPEECH = {
    "START": "Ready. Stack the items with the largest at the bottom and the smallest on top.",
    "OK": "Good.",
    "STACK COMPLETE": "Well done. The stack is complete.",
}

# Aria hand landmarks (21): 0-4 finger tips (thumb..pinky), 5 wrist, 6-7 thumb,
# 8-10 index, 11-13 middle, 14-16 ring, 17-19 pinky, 20 palm centre
POSE_GAP_S = 1.0        # head poses up to this far apart are interpolated (some profiles send few)
POSE_NEAR_S = 0.5       # otherwise the nearest pose is used if it is this close to the frame

HAND_LINKS = [(5, 6), (6, 7), (7, 0), (5, 8), (8, 9), (9, 10), (10, 1), (5, 11), (11, 12), (12, 13),
              (13, 2), (5, 14), (14, 15), (15, 16), (16, 3), (5, 17), (17, 18), (18, 19), (19, 4),
              (8, 11), (11, 14), (14, 17)]


def area_locked(det):
    """True once the work area is locked (sheet detector or marker-box detector)."""
    return bool(getattr(det, "locked", False) or det.lock.locked)


def speech_for(kind, text, tr=None):
    if kind == "START" and tr is not None and tr.objs:
        cols = [getattr(o, "colour", "") for o in tr.objs]
        if len(set(cols)) < 3:            # colours don't tell them apart: name them by size and place
            names = "the biggest item is large, the next is medium, the smallest is small"
        else:
            names = ", ".join(f"the {o.colour} item is {o.name}" for o in tr.objs)
        extra = (" Two items are close in size. If the order is wrong, press S." if getattr(tr, "close_call", False)
                 else " Order taken from the last completed stack." if getattr(tr, "used_memory", False) else "")
        return f"Ready. {names[0].upper() + names[1:]}. Largest at the bottom, smallest on top.{extra}"
    if tr is not None and tr.objs and kind in ("ERROR", "WARNING", "OK"):
        same = len(set(getattr(o, "colour", "") for o in tr.objs)) < 3
        for o in ([] if same else tr.objs):                 # "the small item" -> "the small teal item"
            text = text.replace(f"{o.name} item", f"{o.name} {getattr(o, 'colour', '')} item")
    if kind == "SWAPPED":
        return "Swapped. " + text.replace("now ", "Now ").replace(" item,", " item, and") + "."
    if kind in SPEECH:
        return SPEECH[kind]
    if kind == "ERROR":
        if "outside" in text:
            return "The " + text + ". Please put it back."
        return "Wrong. The " + text.replace(" - take it off", ". Please take it off.")
    if kind == "WARNING":
        return "Stop. " + text.split("- ", 1)[-1].capitalize() + "."
    return None


def draw_gaze(frame, trail):
    """Eye gaze (shown only, not used for stacking): a fading trail and a ring with a dot."""
    pts = [(int(p[0]), int(p[1])) for p in trail if p is not None]
    for i in range(1, len(pts)):
        a = i / float(len(pts))
        cv2.line(frame, pts[i - 1], pts[i], (0, int(140 * a), 255), 1 + int(2 * a))
    if trail and trail[-1] is not None:
        c = (int(trail[-1][0]), int(trail[-1][1]))
        cv2.circle(frame, c, 12, (0, 0, 0), 4)
        cv2.circle(frame, c, 12, (0, 140, 255), 2)
        cv2.circle(frame, c, 3, (0, 140, 255), -1)
        cv2.putText(frame, "gaze", (c[0] + 15, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(frame, "gaze", (c[0] + 15, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)


GOOD_SHOW_S = 4.0      # the green "GOOD" bar stays this long


def good_reason(text, tr):
    """'small item placed on the medium item' -> 'small teal on medium white - right order'
    (short, so it fits the video's width)."""
    text = text.replace(" item placed on the ", " on ").replace(" item", "")
    if tr is not None and tr.objs and len(set(getattr(o, "colour", "") for o in tr.objs)) == 3:
        for o in tr.objs:
            text = text.replace(o.name, f"{o.name} {o.colour}", 1)
    return text + " - right order"


# ------------------------------------------------------------------ hand projection
class HandProjector:
    """Projects the 3D hand points (device frame) into the RGB image, using the device
    calibration stored in any recording made with these glasses."""
    def __init__(self, calib_vrs):
        self.ok = False
        try:
            from projectaria_tools.core import data_provider
            p = data_provider.create_vrs_data_provider(calib_vrs)
            calib = p.get_device_calibration()
            self.cam = calib.get_camera_calib("camera-rgb")
            self.T_cam_dev = self.cam.get_transform_device_camera().inverse()
            self.size = self.cam.get_image_size()
            try:
                self.T_dev_cpf = np.asarray(calib.get_transform_device_cpf().to_matrix())
            except Exception:
                self.T_dev_cpf = None
            self.geom = {"params": list(self.cam.get_projection_params()),
                         "image_size": [int(self.size[0]), int(self.size[1])],
                         "T_device_camera": np.asarray(self.cam.get_transform_device_camera().to_matrix()).tolist()}
            self.ok = True
            print(f"Hand skeleton: using calibration from {os.path.basename(calib_vrs)}")
        except Exception as e:
            print(f"Hand skeleton disabled (no calibration: {e})")

    def project(self, pts_dev, out_w):
        if not self.ok:
            return []
        s = out_w / float(self.size[0])
        out = []
        for p in pts_dev:
            try:
                pc = self.T_cam_dev @ np.asarray(p, dtype=np.float64).reshape(3, 1)
                uv = self.cam.project(np.asarray(pc).reshape(3))
                out.append(None if uv is None else (float(uv[0]) * s, float(uv[1]) * s))
            except Exception:
                out.append(None)
        return out


def hand_points(hand):
    """21 landmarks if available, otherwise wrist + palm."""
    for attr in ("landmark_positions_device",):
        pts = hand.get(attr) if isinstance(hand, dict) else getattr(hand, attr, None)
        if pts is not None and len(pts) >= 21:
            return [np.asarray(p) for p in pts], True
    pts = []
    for fn in ("get_wrist_position_device", "get_palm_position_device"):
        try:
            pts.append(np.asarray(getattr(hand, fn)()))
        except Exception:
            pass
    return pts, False


# ------------------------------------------------------------------ drawing
def draw(frame, det, tr, assign, blobs, hands2d, t, status, good=None):
    if det.area_mask is not None and det.loop_found:
        cs, _ = cv2.findContours(det.area_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, cs, -1, (0, 255, 255), 2)
        if det.world is not None and det.world.W is not None and det.pose is not None:
            c = det.world.centre_px(det.pose)
            if np.isfinite(c).all():                     # centre can be out of the lens' view
                cv2.drawMarker(frame, tuple(int(v) for v in c), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        elif det.lock.locked:
            c = tuple(int(v) for v in det.lock.centre)
            cv2.drawMarker(frame, c, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
    if not tr.ready:
        for b in blobs:
            x, y, w, h = b["box"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 200), 1)
    for o in tr.objs:
        if o.name in assign:
            x, y, w, h = blobs[assign[o.name]]["box"]
            col = (0, 200, 0) if not any(k[1] == o.name for k in tr.errors) else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
            cv2.putText(frame, f"{o.name.upper()} ({getattr(o, 'colour', '')})", (x, max(y - 6, 44)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
    for pts, full in hands2d:
        P = [tuple(map(int, p)) if p is not None else None for p in pts]
        if full:
            for a, b in HAND_LINKS:
                if a < len(P) and b < len(P) and P[a] and P[b]:
                    cv2.line(frame, P[a], P[b], (255, 0, 255), 2)
        for p in P:
            if p:
                cv2.circle(frame, p, 3, (255, 255, 0), -1)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
    if not tr.ready:
        top = "Place the 3 items APART inside the box and look at them"
    else:
        top = f"t={t:5.1f}s  stack: {tr.stack_text()}"
    cv2.putText(frame, top, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(frame, status, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    lines = list(tr.errors.values())
    if lines:
        y0 = frame.shape[0] - 26 * len(lines) - 8
        cv2.rectangle(frame, (0, y0), (frame.shape[1], frame.shape[0]), (0, 0, 160), -1)
        for i, txt in enumerate(lines):
            cv2.putText(frame, "ERROR: " + txt, (10, y0 + 20 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    elif good:
        # last correct placement, with the reason (shown for a few seconds)
        y0 = frame.shape[0] - 34
        cv2.rectangle(frame, (0, y0), (frame.shape[1], frame.shape[0]), (0, 130, 0), -1)
        cv2.putText(frame, "GOOD: " + good, (10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    elif tr.done:
        y0 = frame.shape[0] - 40
        cv2.rectangle(frame, (0, y0), (frame.shape[1], frame.shape[0]), (0, 130, 0), -1)
        cv2.putText(frame, "STACK COMPLETE - well done", (10, y0 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


# ------------------------------------------------------------------ live plumbing
class Latest:
    def __init__(self):
        self.lock, self.item = threading.Lock(), None
        self.dropped = 0                 # frames replaced before they were processed
        self.skipped = 0                 # frames too late to show (skipped on arrival)
        self.last_put = 0.0

    def put(self, *item):
        with self.lock:
            if self.item is not None:
                self.dropped += 1
            self.item = item

    def take(self, keep=False):
        with self.lock:
            it = self.item
            if not keep:
                self.item = None
        return it


class Speaker:
    def __init__(self, device):
        self.device, self.q = device, queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        print(f"  >> SAY: {text}")
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.q.put(text)

    def _run(self):
        while True:
            text = self.q.get()
            if self.device is None:
                continue
            try:
                self.device.render_tts(text=text)
            except Exception as e:
                print(f"  (TTS failed: {e})")


def vio_pose(v):
    """T_world_device from a VIO record (low or high frequency), or None if not tracking."""
    try:
        st = str(getattr(v, "status", "VALID"))
        if "VALID" not in st or "INVALID" in st:
            return None
        if hasattr(v, "transform_odometry_device"):
            return np.asarray(v.transform_odometry_device.to_matrix())
        return (np.asarray(v.transform_odometry_bodyimu.to_matrix())
                @ np.asarray(v.transform_bodyimu_device.to_matrix()))
    except Exception:
        return None


class PoseTrack:
    """Head poses by time, from a recording; live poses are pushed in as they arrive."""
    def __init__(self):
        self.t, self.T = [], []

    def add(self, t_ns, T):
        if T is not None:
            if self.t and t_ns <= self.t[-1]:
                return                               # out of order or repeated
            self.t.append(t_ns)
            self.T.append(T)
            if len(self.t) > 4000:
                self.t, self.T = self.t[-2000:], self.T[-2000:]

    def at(self, t_ns):
        """Head pose at the frame time: interpolated between the two poses around it (a nearest
        pose that is 50-100 ms off makes the locked sheet trail the head when it turns)."""
        if not self.t:
            return None
        ts = np.asarray(self.t)
        i = int(np.searchsorted(ts, t_ns))
        if 0 < i < len(ts) and ts[i] - ts[i - 1] < POSE_GAP_S * 1e9 and ts[i] > ts[i - 1]:
            a = (t_ns - ts[i - 1]) / float(ts[i] - ts[i - 1])
            T0, T1 = self.T[i - 1], self.T[i]
            T = (1 - a) * T0 + a * T1
            U, _s, Vt = np.linalg.svd(T[:3, :3])        # back to a proper rotation
            T[:3, :3] = U @ Vt
            self.age_ms = 0.0
            return T
        j = int(np.argmin(np.abs(ts - t_ns)))
        self.age_ms = (t_ns - ts[j]) / 1e6               # >0: newest pose is older than the frame
        return self.T[j] if abs(ts[j] - t_ns) < POSE_NEAR_S * 1e9 else None

    @staticmethod
    def from_vrs(path):
        pt = PoseTrack()
        try:
            from projectaria_tools.core import data_provider
            p = data_provider.create_vrs_data_provider(path)
            sid = p.get_stream_id_from_label("vio")
            for i in range(p.get_num_data(sid)):
                v = p.get_vio_data_by_index(sid, i)
                pt.add(v.capture_timestamp_ns, vio_pose(v))
        except Exception as e:
            print("No head tracking in this recording:", e)
        return pt

    @staticmethod
    def from_json(path):
        import json
        pt = PoseTrack()
        for r in json.load(open(path)).get("vio", []):
            if '"VALID"' not in json.dumps(r.get("status", ""))[-40:]:
                continue
            pt.add(r["capture_timestamp_ns"], np.array(r["transform_odometry_bodyimu"]) @ np.array(r["transform_bodyimu_device"]))
        return pt


class GazeTrack:
    """Eye gaze records by time (recording) or the latest one (live)."""
    def __init__(self):
        self.t, self.g = [], []

    def add(self, t_ns, g):
        self.t.append(t_ns)
        self.g.append(g)
        if len(self.t) > 2000:
            self.t, self.g = self.t[-1000:], self.g[-1000:]

    def at(self, t_ns):
        if not self.t:
            return None
        i = int(np.argmin(np.abs(np.asarray(self.t) - t_ns)))
        return self.g[i] if abs(self.t[i] - t_ns) < 0.2e9 else None

    @staticmethod
    def stamp(g):
        ts = getattr(g, "capture_timestamp_ns", None)
        if ts is None:
            tt = getattr(g, "tracking_timestamp", None)
            ts = int(tt.total_seconds() * 1e9) if tt is not None else None
        return ts

    @staticmethod
    def from_vrs(path):
        gt = GazeTrack()
        try:
            from projectaria_tools.core import data_provider
            p = data_provider.create_vrs_data_provider(path)
            sid = p.get_stream_id_from_label("eyegaze")
            getter = next(getattr(p, m) for m in dir(p) if "gaze" in m and m.endswith("by_index"))
            for i in range(p.get_num_data(sid)):
                g = getter(sid, i)
                ts = GazeTrack.stamp(g)
                if ts is not None:
                    gt.add(ts, g)
        except Exception as e:
            print("No eye gaze in this recording:", e)
        return gt


def replay_frames(path):
    if os.path.isdir(path):                      # folder made by export_vrs.py
        import csv
        for r in csv.DictReader(open(os.path.join(path, "frames.csv"))):
            img = cv2.imread(os.path.join(path, "rgb", "%06d.jpg" % int(r["frame"])))
            yield img, int(r["rgb_t_ns"])
        return
    if path.lower().endswith(".vrs"):
        from projectaria_tools.core import data_provider
        p = data_provider.create_vrs_data_provider(path)
        sid = p.get_stream_id_from_label("camera-rgb")
        for i in range(p.get_num_data(sid)):
            img, rec = p.get_image_data_by_index(sid, i)
            yield cv2.cvtColor(img.to_numpy_array(), cv2.COLOR_RGB2BGR), rec.capture_timestamp_ns
    else:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 5
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f, int(i / fps * 1e9)
            i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interface", choices=["usb", "wifi_sta", "wifi_sap"], default="wifi_sta",
                    help="streaming link (default wifi_sta: glasses and computer on the same Wi-Fi)")
    ap.add_argument("--serial", default="")
    ap.add_argument("--profile-name", default="mp_streaming_demo",
                    help="streaming profile; mp_streaming_demo (2016x1512) keeps up on the Orin, "
                         "profile9 (2560x1920) fell ~10 s behind, low_latency_streaming lacks hand tracking")
    ap.add_argument("--calib-vrs", default="", help="recording to read the camera calibration from "
                                                     "(default: newest in ~/aria_stacking/recordings)")
    ap.add_argument("--replay", default="", help="run on a .vrs or video file instead of live")
    ap.add_argument("--vio", default="", help="head tracking file (_vio.json) for an exported folder")
    ap.add_argument("--area", choices=["frame", "sheet", "marker"], default="frame",
                    help="working area: a tape frame on the table (default), a dark sheet, "
                         "or a box drawn with a marker")
    ap.add_argument("--tape", choices=["blue", "black"], default="blue",
                    help="colour of the tape frame (default blue)")
    ap.add_argument("--confirm", choices=["point", "gaze"], default="point",
                    help="how the wearer confirms the middle item: point at it (default) or look at it")
    ap.add_argument("--no-gaze", action="store_true", help="set up the work area automatically, not by looking")
    ap.add_argument("--sim-gaze", action="store_true", help="testing: pretend the wearer looks at the middle of the view")
    ap.add_argument("--no-3d", action="store_true", help="do not use head tracking")
    ap.add_argument("--sheet-cm", nargs=2, type=float, default=None, metavar=("LENGTH", "WIDTH"),
                    help="real size in cm: of the tape frame's OUTER edge (default 58.4 35.6 = 23 x 14 in) "
                         "or of the black sheet (default 58.4 40.6 = 23 x 16 in); "
                         "lets the 3D lock work from one view. 0 0 = unknown size")
    ap.add_argument("--report-outside", action="store_true",
                    help="also look for items put down next to the sheet and report them (off by default: "
                         "in a busy or bright room, things beside the sheet can be mistaken for the items)")
    ap.add_argument("--skip-late", action="store_true",
                    help="skip frames that arrive more than 0.6 s late (only helps if this program, "
                         "not the SDK's decoding, is the slow part)")
    ap.add_argument("--save", default="", help="save <name>_raw.avi and <name>_annotated.avi")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    calib_vrs = args.calib_vrs or max(glob.glob(os.path.expanduser("~/aria_stacking/recordings/*.vrs"))
                                      + glob.glob(os.path.expanduser("~/aria_recordings/*.vrs")),
                                      key=os.path.getmtime, default="")
    proj = HandProjector(calib_vrs) if calib_vrs else HandProjector("")

    device = rx = None
    frames_src = None
    latest_img, latest_hand = Latest(), Latest()
    vio_count = [0, 0, None]              # head-tracking records received, valid, first bad status
    hand_live, hand_lock = GazeTrack(), threading.Lock()   # live hand poses by time, to match frames
    video_lag_ms, warned_clock = None, False
    MAX_BEHIND_S = 0.6                        # skip frames that arrive later than this
    poses = PoseTrack()
    gazes = GazeTrack()
    hand_track = GazeTrack()           # same time-indexed store, used for recorded hands
    if args.replay:
        if args.replay.lower().endswith(".vrs") and not args.no_gaze:
            gazes = GazeTrack.from_vrs(args.replay)
        if os.path.isdir(args.replay) and os.path.exists(os.path.join(args.replay, "handtracking.jsonl")):
            import json as _json
            for line in open(os.path.join(args.replay, "handtracking.jsonl")):
                h = _json.loads(line)
                tt = h.get("tracking_timestamp", {})
                try:
                    hand_track.add(int((tt["days"] * 86400 + tt["seconds"]) * 1e9 + tt["microseconds"] * 1e3), h)
                except Exception:
                    pass
        if False:
            pass
        elif os.path.isdir(args.replay) and not args.no_gaze and \
                os.path.exists(os.path.join(args.replay, "eyegaze.jsonl")):
            import json as _json
            for line in open(os.path.join(args.replay, "eyegaze.jsonl")):
                g = _json.loads(line)
                tt = g.get("tracking_timestamp", {})
                try:
                    gazes.add(int((tt["days"] * 86400 + tt["seconds"]) * 1e9 + tt["microseconds"] * 1e3), g)
                except Exception:
                    pass
        frames_src = replay_frames(args.replay)
        if args.vio:
            poses = PoseTrack.from_json(args.vio)
        elif args.replay.lower().endswith(".vrs"):
            poses = PoseTrack.from_vrs(args.replay)
        speaker = Speaker(None)
    else:
        if time.time() < 1735689600:          # before 2025: the system clock was reset (no clock battery)
            print("\nThe computer's clock is wrong: " + time.strftime("%Y-%m-%d %H:%M") +
                  "\nThe glasses reject the connection because their certificates look 'not yet valid'."
                  "\nSet the time, then start again:\n"
                  "    sudo date -s \"YYYY-MM-DD HH:MM:SS\"     (today's date and time)\n"
                  "To fix it for good, see 'Clock' in the README.")
            sys.exit(1)
        import aria.sdk_gen2 as sdk_gen2
        import aria.stream_receiver as receiver
        client = sdk_gen2.DeviceClient()
        client.set_client_config(sdk_gen2.DeviceClientConfig())
        device = None
        for k in range(4):                    # glasses can take a moment to wake / join the network
            try:
                device = client.connect(sdk_gen2.DeviceTarget(serial=args.serial))
                break
            except RuntimeError as e:
                if k == 3:
                    print("\nGlasses not found. The glasses are always found over the USB cable\n"
                          "(Wi-Fi only carries the video once streaming has started). Check:\n"
                          "  - USB cable plugged into the glasses and the Orin (a data cable, no hub)\n"
                          "  - glasses switched on and awake (put them on or press the button)\n"
                          "  - 'aria_gen2 device list' shows the glasses; if not, run 'aria_doctor'\n"
                          "  - then start again")
                    raise
                print(f"Glasses not found yet ({e}); trying again in 5 s...")
                time.sleep(5)
        print("Connected to the glasses")
        IFACES = {"usb": sdk_gen2.StreamingInterface.USB_NCM,
                  "wifi_sta": sdk_gen2.StreamingInterface.WIFI_STA,
                  "wifi_sap": sdk_gen2.StreamingInterface.WIFI_SAP}

        def start_stream(iface):
            cfg = sdk_gen2.HttpStreamingConfig()
            cfg.profile_name = args.profile_name
            cfg.streaming_interface = IFACES[iface]
            device.set_streaming_config(cfg)
            try:
                device.start_streaming()          # first: creates the streaming certificates
            except RuntimeError as e:
                if "already started" not in str(e):
                    raise
                # an old stream or a recording is still running on the glasses: stop it and retry
                print("Glasses were still busy (old stream or recording) - stopping it and retrying...")
                try:
                    device.stop_streaming()
                except Exception:
                    pass
                time.sleep(2)
                device.start_streaming()

        # 'Failed to connect to streaming network': the link (usually USB) is not up yet. Retry a
        # few times, then try Wi-Fi, then explain what to check.
        tries = [args.interface] * 3 + (["wifi_sta"] if args.interface == "usb" else [])   # Wi-Fi only: no USB
        for k, iface in enumerate(tries):
            try:
                start_stream(iface)
                if iface != args.interface:
                    print(f"Streaming over {iface} instead of {args.interface}")
                break
            except RuntimeError as e:
                if "streaming network" not in str(e) or k == len(tries) - 1:
                    if "streaming network" in str(e):
                        print("\nCould not start streaming. Check:\n"
                              "  - glasses on and awake; for USB: cable plugged in at both ends (replug it)\n"
                              "  - wait ~30 s after plugging in, then start again\n"
                              "  - or use Wi-Fi: add --interface wifi_sta (glasses and computer on the same network)")
                    raise
                nxt = tries[k + 1]
                print(f"Streaming over {iface} failed ({e}); trying {nxt} in 3 s...")
                time.sleep(3)
        server = sdk_gen2.HttpServerConfig()
        server.address, server.port = "0.0.0.0", 6768
        rx = receiver.StreamReceiver(enable_image_decoding=True)
        rx.set_server_config(server)
        def on_rgb(img, rec):
            # --skip-late: a frame that is already late is skipped before converting it. Off by
            # default: in demo6 the delay came from decoding inside the SDK (before this
            # callback), so skipping here only lowered the frame rate to 1 fps
            ts_f = rec.capture_timestamp_ns
            now = time.monotonic()
            late = (args.skip_late and hand_live.t and not warned_clock
                    and hand_live.t[-1] - ts_f > MAX_BEHIND_S * 1e9)
            if late and now - latest_img.last_put < 1.0:     # but always show one frame a second
                latest_img.skipped += 1
                return
            latest_img.last_put = now
            latest_img.put(img.to_numpy_array(), ts_f)
        rx.register_rgb_callback(on_rgb)
        def on_hand(h, *a):
            latest_hand.put(h)
            ts_h = GazeTrack.stamp(h)                # same device clock as the RGB frames
            if ts_h is not None and not warned_clock:
                with hand_lock:
                    hand_live.add(ts_h, h)
        rx.register_hand_pose_callback(on_hand)
        for name in ("register_vio_high_freq_callback", "register_vio_callback"):
            if hasattr(rx, name):
                def on_vio(v, *a):
                    vio_count[0] += 1
                    T = vio_pose(v)
                    if T is not None:
                        vio_count[1] += 1
                    elif vio_count[2] is None:
                        vio_count[2] = str(getattr(v, "status", "?"))[:60]
                    ts = getattr(v, "capture_timestamp_ns", None)
                    if ts is None:
                        tt = getattr(v, "tracking_timestamp", None)
                        ts = int(tt.total_seconds() * 1e9) if tt is not None else None
                    if ts is not None:
                        poses.add(ts, T)
                getattr(rx, name)(on_vio)
                print("Head tracking: listening via", name)
                break
        else:
            print("Head tracking: not offered by this SDK's stream receiver - using the 2D box lock")
        gz = [m for m in dir(rx) if m.startswith("register") and "gaze" in m.lower()]
        if gz and not args.no_gaze:
            def on_gaze(g, *a):
                ts = GazeTrack.stamp(g)
                gazes.add(ts if ts is not None else time.time_ns(), g)
            getattr(rx, gz[0])(on_gaze)
            print("Eye gaze: listening via", gz[0])
        elif not args.no_gaze:
            print("Eye gaze: not offered by this SDK's stream receiver - automatic set-up")
        rx.start_server()
        speaker = Speaker(device)
        print("Streaming. Put the three items apart on the sheet, then point at the MIDDLE item for 2 seconds.")

    def make_det():
        if args.area == "marker":
            return SD.Detector()
        d = SHD.FrameDetector(args.tape) if args.area == "frame" else SHD.SheetDetector()
        if args.sheet_cm is not None:
            d.sheet_m = (tuple(v / 100.0 for v in args.sheet_cm) if min(args.sheet_cm) > 0 else None)
        d.auto_lock = args.no_gaze or GA is None        # no gaze step: lock when the sheet is steady
        return d
    det, tr = make_det(), ST.StackTracker()
    world_ready = False
    MEM = os.path.expanduser("~/aria_stacking/item_order.json")

    def load_memory(tracker):
        try:
            import json
            tracker.memory = json.load(open(MEM))
        except Exception:
            tracker.memory = {}

    def save_memory(tracker):
        try:
            import json
            os.makedirs(os.path.dirname(MEM), exist_ok=True)
            json.dump(tracker.memory, open(MEM, "w"))
        except Exception as e:
            print("could not save item order:", e)
    load_memory(tr)

    geom = getattr(proj, "geom", None)
    cj = os.path.join(args.replay, "calibration.json") if args.replay and os.path.isdir(args.replay) else ""
    if cj and os.path.exists(cj):
        import json
        geom = json.load(open(cj))["cameras"]["camera-rgb"]

    def setup_world(d, frame_w):
        if AG is None or args.no_3d or geom is None:
            return
        cam = AG.FisheyeCam(geom, scale=frame_w / float(geom["image_size"][0]))
        d.world = WB.WorldBox(cam)
    def make_aim():
        if GA is None or args.no_gaze:
            return None
        if args.confirm == "point":
            return GA.GazeAim(dwell_s=2.0, no_input_s=1e9, label="Point at")
        return GA.GazeAim()
    aim = make_aim()
    focus = None                       # centres of the three items the wearer picked
    recent_items = []                  # (time, item) seen lately, for pointing
    focus_t = None
    said_look = False
    cut_t, said_cut = None, False         # frame running off the view before the lock
    good_txt, good_t = None, -1e9         # last correct placement, for the green bar
    gaze_trail, T_cpf_file = [], None     # recent eye-gaze points (drawn only)
    t0, n_events = None, 0
    fps, ms_avg, last_wall = 0.0, 0.0, None
    diag_done = False
    lock2d_t, said_fallback = None, False     # waiting for the 3D lock (head tracking)
    prelock_t, said_nolock = None, False      # waiting for the sheet to lock before learning
    WAIT_LOCK_S = 30.0
    WAIT_3D_S = 15.0                          # then start anyway; the 3D lock still comes later
    raw_w = ann_w = None
    base = args.save[:-4] if args.save.lower().endswith((".avi", ".mp4")) else args.save
    try:
        while True:
            if frames_src is not None:
                try:
                    bgr, ts = next(frames_src)
                except StopIteration:
                    break
            else:
                item = latest_img.take()
                if item is None:
                    if not args.no_window and cv2.waitKey(10) & 0xFF == ord("q"):
                        break
                    time.sleep(0.01)
                    continue
                rgb, ts = item
                bgr = None
                s = SD.WORK_WIDTH / rgb.shape[1]         # shrink first: converting 2560x1920 is slow
                frame = cv2.cvtColor(cv2.resize(rgb, (SD.WORK_WIDTH, int(rgb.shape[0] * s)),
                                                interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            t_proc = time.perf_counter()
            t0 = ts if t0 is None else t0
            t = (ts - t0) / 1e9
            if device is not None and not diag_done and t > 6.0:
                diag_done = True
                def rate(xs):
                    xs = [x for x in xs if x is not None]
                    return (len(xs) - 1) / max(1e-9, (xs[-1] - xs[0]) / 1e9) if len(xs) > 2 else 0.0
                vt, ht = list(poses.t), list(hand_live.t)
                print("\nSTREAM CHECK (after 6 s):"
                      f"\n  head poses: {rate(vt):.1f}/s, newest {((vt[-1] - ts) / 1e6 if vt else float('nan')):+.0f} ms from this frame"
                      f"\n  hand poses: {rate(ht):.1f}/s, newest {((ht[-1] - ts) / 1e6 if ht else float('nan')):+.0f} ms from this frame"
                      f"\n  head-tracking records: {vio_count[0]} received, {vio_count[1]} valid"
                      + (f" (first invalid status: {vio_count[2]})" if vio_count[2] else "") +
                      f"\n  pose for this frame: {'yes' if poses.at(ts) is not None else 'NO - 3D lock impossible'}")
            if bgr is not None:
                s = SD.WORK_WIDTH / bgr.shape[1]
                frame = cv2.resize(bgr, (SD.WORK_WIDTH, int(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA)

            if base:
                if raw_w is None:
                    h, w = frame.shape[:2]
                    four = cv2.VideoWriter_fourcc(*"MJPG")
                    raw_w = cv2.VideoWriter(base + "_raw.avi", four, 10, (w, h))
                    ann_w = cv2.VideoWriter(base + "_annotated.avi", four, 10, (w, h))
                raw_w.write(frame)

            # hands -> image points
            hands2d, hand_pts = [], []
            fingertips = []                   # index fingertips in the image (for pointing)
            # the hand pose captured at the same moment as this frame - not the newest one: frames
            # arrive late (decoding), so the newest pose would run ahead of the picture
            res = None
            if proj.ok and hand_live.t:
                with hand_lock:
                    res = hand_live.at(ts)
                    newest = hand_live.t[-1]
                video_lag_ms = (newest - ts) / 1e6           # how far the video is behind
                if not -2000 < video_lag_ms < 30000:         # different clocks: cannot match
                    if not warned_clock:
                        print(f"\n(hand and video timestamps differ by {video_lag_ms / 1000:.0f} s - "
                              "drawing the newest hand pose instead)")
                        warned_clock = True
                    video_lag_ms, res = None, None
                    with hand_lock:
                        hand_live.t, hand_live.g = [], []
            if res is None and proj.ok and (not hand_live.t or warned_clock):
                h_item = latest_hand.take(keep=True)          # no timestamps: newest pose
                res = h_item[0] if h_item is not None else None
            cam_r = None
            if res is None and hand_track.t and geom is not None:
                res = hand_track.at(ts)      # recorded hands (exported folder)
                cam_r = AG.FisheyeCam(geom, scale=frame.shape[1] / float(geom["image_size"][0]))
            if res is not None:
                get = (lambda o, k: o.get(k)) if isinstance(res, dict) else (lambda o, k: getattr(o, k, None))
                for side in ("left_hand", "right_hand"):
                    hand = get(res, side)
                    if not hand or (get(hand, "confidence") or 1.0) < 0.5:
                        continue
                    pts, full = hand_points(hand)
                    if cam_r is not None:
                        q = cam_r.project(cam_r.dev_to_cam(np.asarray(pts, float)))
                        p2 = [tuple(x) if np.isfinite(x).all() else None for x in q]
                    else:
                        p2 = proj.project(pts, frame.shape[1])
                    hands2d.append((p2, full))
                    hand_pts += [p for p in p2 if p is not None]
                    if full and p2[1] is not None:
                        fingertips.append(p2[1])
            hand_arr = np.array(hand_pts) if hand_pts else (np.zeros((0, 2)) if (proj.ok and device) or hand_track.t else None)

            hints = [(o.box[0] + o.box[2] / 2.0, o.box[1] + o.box[3] / 2.0) for o in tr.objs if o.seen] \
                if tr.ready else focus
            if not world_ready:
                setup_world(det, frame.shape[1])
                world_ready = True
            pose = poses.at(ts)
            det.hands = [[p for p in p2 if p is not None] for p2, _f in hands2d]
            det.want_cm2 = not tr.ready                  # real sizes only while learning the items
            det.look_outside = tr.ready and args.report_outside   # items put down next to the sheet
            blobs, _area, hsv = det(frame, hint_centers=hints, pose=pose)

            # ---- where the eyes look (drawn on the video always; used only for --confirm gaze)
            eye_px = None
            if GA is not None and not args.no_gaze:
                g = gazes.at(ts) if frames_src is not None else (gazes.g[-1] if gazes.g else None)
                T_cpf = getattr(proj, "T_dev_cpf", None)
                if T_cpf is None and cj and os.path.exists(cj):
                    if T_cpf_file is None:
                        import json as _json
                        T_cpf_file = GA.approx_T_device_cpf(_json.load(open(cj))["cameras"])
                    T_cpf = T_cpf_file
                if g is not None and T_cpf is not None:
                    pd = GA.gaze_point_device(g, T_cpf)
                    if pd is not None:
                        if proj.ok:
                            eye_px = proj.project([pd], frame.shape[1])[0]
                        elif geom is not None:
                            cam = AG.FisheyeCam(geom, scale=frame.shape[1] / float(geom["image_size"][0]))
                            q = cam.project(cam.dev_to_cam(np.asarray(pd)[None]))[0]
                            eye_px = tuple(q) if np.isfinite(q).all() else None
                if eye_px is not None and not np.isfinite(np.asarray(eye_px, float)).all():
                    eye_px = None
            gaze_trail = (gaze_trail + [eye_px])[-8:]

            # ---- set-up by looking: wearer looks at the middle item for a few seconds
            gaze_px = None
            aiming = aim is not None and not aim.done and not aim.gave_up
            if aiming:
                if not said_look:
                    speaker.say("Point at the middle item for two seconds." if args.confirm == "point"
                                else "Look at the middle item and keep looking for six seconds.")
                    said_look = True
                if args.confirm == "point":
                    # items seen now, plus items seen in the last 3 s that are hidden now - a hand
                    # touching an item usually hides it
                    now_items = list(blobs if blobs else getattr(det, "candidates", []))
                    kept = [(tt_, b) for tt_, b in recent_items if t - tt_ < 3.0 and
                            not any(np.hypot(b["center"][0] - c["center"][0], b["center"][1] - c["center"][1]) < 25
                                    for c in now_items)]
                    recent_items = [(t, b) for b in now_items] + kept
                    aim_pool = now_items + [b for _, b in kept]
                    tip = None
                    for f_ in fingertips:
                        if any(cv2.pointPolygonTest(b["contour"], (float(f_[0]), float(f_[1])), True) >= -20
                               for b in aim_pool):
                            tip = f_
                    gaze_px = tip
                elif args.sim_gaze:
                    if blobs:
                        c = min(blobs, key=lambda b: abs(b["center"][0] - frame.shape[1] / 2))["center"]
                        gaze_px = (c[0] + 3, c[1] + 2)
                else:
                    gaze_px = eye_px
                aim_blobs = aim_pool if args.confirm == "point" else (blobs if blobs else getattr(det, "candidates", []))
                if aim.update(t, gaze_px, aim_blobs):
                    focus = [b["center"] for b in aim.chosen]
                    focus_ref = [{"hist": b["hist"], "area": b["area"]} for b in aim.chosen]
                    focus_t = focus_seen = t
                    box_seen_t = -99.0
                    det.lock.skip_centre = True
                    if hasattr(det, "confirm"):
                        det.confirm()                 # sheet: lock the working area now
                    print(f"\n[{t:7.1f}s] AREA: picked by {'pointing' if args.confirm == 'point' else 'looking'} (centre item at {tuple(int(v) for v in focus[0])})")
                    speaker.say("Got it. Finding the working area around the three items.")
                elif aim.gave_up:
                    if hasattr(det, "auto_lock"):
                        det.auto_lock = True
                    print(f"\n[{t:7.1f}s] No confirmation - setting up the work area automatically")
                    speaker.say("Setting up automatically.")
            # once the sheet is locked it IS the work area: every item on it counts, and the
            # picked-items filter (which loses the items when the head sways) is no longer used
            if focus is not None and not tr.ready and not area_locked(det):
                # follow the three picked items; ignore everything else until they are learned
                # each picked item follows its own nearest shape; the head may move, so all
                # three move together: shift unmatched ones by the average motion of the matched
                picked, moves, newf = [], [], list(focus)
                for k, c in enumerate(focus):
                    ref = focus_ref[k]                       # look and size of the picked item
                    cands = [b for b in blobs if b not in picked
                             and ST.hist_dist(b["hist"], ref["hist"]) < 0.5
                             and 0.6 < b["area"] / ref["area"] < 1.7]
                    near = min(cands, key=lambda b: np.hypot(b["center"][0] - c[0], b["center"][1] - c[1]), default=None)
                    if near is not None and np.hypot(near["center"][0] - c[0], near["center"][1] - c[1]) < 90:
                        picked.append(near)
                        moves.append((near["center"][0] - c[0], near["center"][1] - c[1]))
                        newf[k] = near["center"]
                if moves:
                    mx, my = np.mean(moves, axis=0)
                    newf = [f if any(f is b["center"] for b in picked) else (f[0] + mx, f[1] + my) for f in newf]
                focus = newf
                if picked:
                    focus_seen = t
                for b in picked:
                    b["inside"] = True
                blobs = picked
                if t - focus_seen > 6 and aim is not None:          # lost them: ask again
                    aim, focus = make_aim(), None
                    said_look = False
                    det.lock.skip_centre = False
                    print(f"\n[{t:7.1f}s] Lost the picked items - please look at the middle item again")
                    blobs = []
                # no marker box around them after a few seconds: use a box around the three items
                if det.loop_found:
                    box_seen_t = t
                if args.area == "marker" and focus is not None and not det.loop_found \
                        and t - max(focus_t, box_seen_t) > 8 and len(picked) == 3 \
                        and not det.lock.locked:
                    pts = np.array([[b["box"][0], b["box"][1]] for b in picked] +
                                   [[b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]] for b in picked], np.float32)
                    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
                    q = cv2.boxPoints(((cx, cy), (w * 1.5 + 40, h * 1.5 + 40), ang)).astype(np.float32)
                    sq = q.sum(1); dq = np.diff(q, axis=1).ravel()
                    q = np.array([q[np.argmin(sq)], q[np.argmin(dq)], q[np.argmax(sq)], q[np.argmax(dq)]], np.float32)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    objm = np.zeros(gray.shape, np.uint8)
                    for b in picked:
                        cv2.drawContours(objm, [b["contour"]], -1, 255, -1)
                    if det.lock.force_lock(gray, q, objm):
                        print(f"\n[{t:7.1f}s] AREA: no marker box seen - using a box around the three items")
            # with head tracking, wait for the 3D lock before learning the items: until then the
            # sheet is only followed in the image, which drifts (wrong outline, false events)
            locked3d = det.world is not None and det.world.W is not None
            if area_locked(det) and not tr.ready and not locked3d and poses.t and det.world is not None:
                if lock2d_t is None:
                    lock2d_t = t
                    speaker.say("Now move your head slowly a little left and right.")
                wait3d = t - lock2d_t < WAIT_3D_S
                if not wait3d and not said_fallback:
                    said_fallback = True
                    print(f"\n[{t:7.1f}s] No 3D lock after {WAIT_3D_S:.0f} s - continuing with the image-based lock")
            else:
                wait3d = False
            # don't learn the items before the sheet is locked at all (then the 'move your head'
            # prompt and the 3D lock follow); start anyway after 30 s so the demo never hangs
            waitlock = False
            if not tr.ready and not area_locked(det) and not aiming:
                if prelock_t is None:
                    prelock_t = t
                waitlock = t - prelock_t < WAIT_LOCK_S
                if not waitlock and not said_nolock:
                    said_nolock = True
                    print(f"\n[{t:7.1f}s] Sheet not locked after {WAIT_LOCK_S:.0f} s - starting anyway")
            if aiming or wait3d or waitlock:
                assign = {}                   # don't learn the items until the wearer has picked them
            else:
                assign = tr.update(blobs, t, hand_pts=hand_arr, hsv=hsv)

            for _t, kind, text in tr.events[n_events:]:
                if kind in ("STACK COMPLETE", "SWAPPED"):
                    save_memory(tr)
                msg = speech_for(kind, text, tr)
                if msg:
                    speaker.say(msg)
                if kind == "OK":
                    good_txt, good_t = good_reason(text, tr), t
                elif kind in ("ERROR", "WARNING", "REMOVED", "RESET", "STACK COMPLETE", "SWAPPED"):
                    good_txt = None
            n_events = len(tr.events)

            what = {"sheet": "sheet", "frame": "frame"}.get(args.area, "box")
            cut = not area_locked(det) and getattr(det, "cut_off", False) and det.loop_found
            cut_t = (cut_t if cut_t is not None else t) if cut else None
            if cut and t - cut_t > 3.0 and not said_cut:
                said_cut = True
                print(f"\n[{t:7.1f}s] The frame runs off the view - step back so all four corners are visible")
                speaker.say("Please step back, so I can see all four corners of the frame.")
            if wait3d:
                status_extra = "  - move your head a little to fix it in 3D"
            elif cut:
                status_extra = "  - frame cut off: step back so all 4 corners are in view"
            else:
                status_extra = ""
            status = ((f"{what} LOCKED IN 3D" if (det.world is not None and det.world.W is not None and pose is not None)
                       else f"{what} LOCKED" if det.lock.locked else f"{what} found - not locked yet") if det.loop_found
                      else f"{what} not seen") + \
                     ("" if proj.ok else "   (no hand calibration)") + status_extra
            ms = (time.perf_counter() - t_proc) * 1000.0
            now = time.perf_counter()
            if last_wall is not None:
                fps = 0.9 * fps + 0.1 / max(1e-3, now - last_wall) if fps else 1.0 / max(1e-3, now - last_wall)
            last_wall = now
            ms_avg = 0.9 * ms_avg + 0.1 * ms if ms_avg else ms
            status += f"   {fps:4.1f} fps  {ms_avg:3.0f} ms/frame"
            if latest_img.dropped or latest_img.skipped:
                status += f"  dropped {latest_img.dropped + latest_img.skipped}"
            if video_lag_ms is not None and video_lag_ms > 150:
                status += f"  video {video_lag_ms / 1000:.1f} s behind"
            if pose is not None and abs(getattr(poses, "age_ms", 0.0)) > 60:
                status += f"  pose {poses.age_ms:+.0f} ms"
            draw(frame, det, tr, assign, blobs, hands2d, t, status,
                 good=good_txt if good_txt and t - good_t < GOOD_SHOW_S else None)
            if aim is not None and (not aim.done and not aim.gave_up or gaze_px is not None):
                GA.draw_aim(frame, aim, gaze_px if args.confirm == "point" else None)
            draw_gaze(frame, gaze_trail)
            if ann_w is not None:
                ann_w.write(frame)
            if not args.no_window:
                cv2.imshow("stacking assistant", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    tr.swap(t)
                if key == ord("r"):
                    det, tr, n_events = make_det(), ST.StackTracker(), 0
                    aim = make_aim()
                    focus, said_look = None, False
                    lock2d_t, said_fallback = None, False
                    prelock_t, said_nolock = None, False
                    load_memory(tr)
                    world_ready = False
                    print("\n--- restarted: put the items apart again ---")
    except KeyboardInterrupt:
        pass
    finally:
        # close the videos FIRST: if the output pipe is gone (Ctrl+C also stops `| tee`), any
        # print below fails, and unclosed .avi files cannot be played
        for w in (raw_w, ann_w):
            if w is not None:
                w.release()
        try:
            import signal
            signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        except Exception:
            pass

        def say_safe(msg):
            try:
                print(msg, flush=True)
            except Exception:
                pass
        say_safe("\nStopping...")
        if raw_w is not None:
            say_safe(f"Saved {base}_raw.avi and {base}_annotated.avi")
        if device is not None:
            try:
                device.stop_streaming()
            except Exception as e:
                say_safe(f"(stop_streaming: {e})")
            time.sleep(1)
            rx.stop_server()
        if not args.no_window:
            cv2.destroyAllWindows()
        say_safe("Events this session:")
        for et, kind, text in tr.events:
            say_safe(f"  {et:6.1f}s  {kind}: {text}")


if __name__ == "__main__":
    main()
