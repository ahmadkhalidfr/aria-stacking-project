"""Set up the work area by looking: the wearer looks at the middle item for a few seconds.

Eye gaze -> point in the RGB image -> the item under it. When the same item has been
looked at for DWELL_S seconds, it is the centre item; its two nearest items are the other
two, and the working box is the marker box drawn around those three.
"""
import numpy as np
import cv2

DWELL_S = 6.0          # look this long (5-7 s asked for)
GAP_S = 0.5            # blinks / short glances away up to this long are forgiven
HIT_PX = 25            # gaze may be this far outside the item's outline
NO_GAZE_S = 8.0        # no usable gaze for this long -> fall back to automatic set-up
GIVE_UP_S = 40.0       # gaze works but no item picked for this long -> automatic set-up


def _get(o, k, default=None):
    if isinstance(o, dict):
        return o.get(k, default)
    return getattr(o, k, default)


def gaze_point_device(g, T_device_cpf):
    """3D point the eyes look at, in the device frame (None if not valid)."""
    try:
        p = None
        if _get(g, "spatial_gaze_point_valid", False):
            p = np.asarray(_get(g, "spatial_gaze_point_in_cpf"), float)
            if not np.isfinite(p).all() or not 0.2 < np.linalg.norm(p) < 1.2:
                p = None                        # eye-convergence depth is unreliable far away
        if p is None:
            if not _get(g, "combined_gaze_valid", True):
                return None
            yaw, pitch = float(_get(g, "yaw", 0.0)), float(_get(g, "pitch", 0.0))
            if yaw == 0.0 and pitch == 0.0:
                return None
            depth = float(_get(g, "depth", 0.0) or 0.0)
            if not 0.2 < depth < 1.2:
                depth = 0.55                     # desk distance when the eyes give no depth
            d = np.array([np.tan(yaw), np.tan(pitch), 1.0])
            o = np.asarray(_get(g, "combined_gaze_origin_in_cpf", [0, 0, 0]), float)
            p = o + d / np.linalg.norm(d) * depth
        T = np.asarray(T_device_cpf, float)
        return T[:3, :3] @ p + T[:3, 3]
    except Exception:
        return None


class GazeAim:
    """Picks the middle item from a pointer that rests on it: eye gaze or a fingertip."""
    def __init__(self, dwell_s=DWELL_S, no_input_s=NO_GAZE_S, label="Look at"):
        self.dwell_s, self.no_input_s, self.label = dwell_s, no_input_s, label
        self.target = None          # (cx, cy, w) of the item being looked at
        self.dwell = 0.0
        self.last_t = None
        self.last_hit = None
        self.first_t = None
        self.last_gaze_t = None
        self.done = False
        self.chosen = None          # the three blobs, centre first
        self.gave_up = False
        self.scores = {}            # (cx, cy, w) of an item -> seconds looked at

    def progress(self):
        return min(1.0, self.dwell / self.dwell_s)

    def update(self, t, gaze_px, blobs):
        """Call every frame. Returns True once the three items are chosen."""
        if self.done or self.gave_up:
            return self.done
        if self.first_t is None:
            self.first_t = t
        if t - self.first_t > GIVE_UP_S:
            self.gave_up = True
            return False
        dt = 0.0 if self.last_t is None else min(0.5, t - self.last_t)
        self.last_t = t
        if gaze_px is None:
            if self.last_gaze_t is None and t - self.first_t > self.no_input_s:
                self.gave_up = True                 # eye tracking not working
            return False
        self.last_gaze_t = t
        hit = None
        for b in blobs:
            if cv2.pointPolygonTest(b["contour"], (float(gaze_px[0]), float(gaze_px[1])), True) >= -HIT_PX:
                hit = b
                break
        if hit is None:
            for k_ in self.scores:
                self.scores[k_] = max(0.0, self.scores[k_] - 0.3 * dt)
            return False
        # look time is collected per item; glancing away only lets it fade slowly
        cx, cy = hit["center"]
        w = hit["box"][2]
        key = None
        for k_ in list(self.scores):
            kx, ky, kw = k_
            if np.hypot(cx - kx, cy - ky) < 0.6 * max(w, kw):
                key = k_
                break
        if key is None:
            key = (cx, cy, w)
            self.scores[key] = 0.0
        val = self.scores.pop(key) + dt
        for k_ in self.scores:
            self.scores[k_] = max(0.0, self.scores[k_] - 0.3 * dt)
        self.scores[(cx, cy, w)] = val                  # follow the item as the head moves
        self.target = (cx, cy, w)
        self.dwell = val
        self.last_hit = t
        if self.dwell >= self.dwell_s:
            others = sorted((b for b in blobs if b is not hit),
                            key=lambda b: np.hypot(b["center"][0] - cx, b["center"][1] - cy))
            if len(others) >= 2:
                a, b = np.array(others[0]["center"]) - (cx, cy), np.array(others[1]["center"]) - (cx, cy)
                if a @ b < 0:                     # it really is between the other two
                    self.chosen = [hit, others[0], others[1]]
                    self.done = True
                else:
                    self.scores = {}              # not the middle one: start counting again
                    self.dwell = 0.0
        return self.done


def draw_aim(frame, aim, gaze_px):
    """Gaze dot and a progress ring on the item being looked at."""
    if gaze_px is not None:
        cv2.circle(frame, (int(gaze_px[0]), int(gaze_px[1])), 6, (0, 0, 255), -1)
    if aim.target is not None and not aim.done:
        cx, cy, w = aim.target
        r = int(max(18, w * 0.7))
        cv2.circle(frame, (int(cx), int(cy)), r, (80, 80, 80), 2)
        cv2.ellipse(frame, (int(cx), int(cy)), (r, r), -90, 0, int(360 * aim.progress()), (0, 255, 0), 4)
    if not aim.done and not aim.gave_up:
        cv2.putText(frame, f"{aim.label} the MIDDLE item  {aim.progress() * aim.dwell_s:.1f}/{aim.dwell_s:.0f} s",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def approx_T_device_cpf(calib_cams):
    """Stand-in for the glasses' 'central pupil frame' when the SDK calibration is not at hand
    (replaying an exported folder): between the eye cameras, facing like the RGB camera,
    x to the left and y up."""
    etl = np.array(calib_cams["camera-et-left"]["T_device_camera"], float)
    etr = np.array(calib_cams["camera-et-right"]["T_device_camera"], float)
    R_rgb = np.array(calib_cams["camera-rgb"]["T_device_camera"], float)[:3, :3]
    T = np.eye(4)
    T[:3, :3] = R_rgb @ np.diag([-1.0, -1.0, 1.0])
    T[:3, 3] = (etl[:3, 3] + etr[:3, 3]) / 2
    return T
