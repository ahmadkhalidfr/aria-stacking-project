#!/usr/bin/env python3
"""
stack_detect.py - colour-independent detection for the stacking task.

  * The table colour is learned automatically (it is the most common colour in view).
  * The working area is the region enclosed by the black marker box (or cable loop).
  * Objects are anything on the table, inside the working area, that is not table
    and not the thin cable. Their size (footprint in the image) is what matters.

Works with any three objects; colours are only used to recognise the same object
again from frame to frame, never to decide the stacking order.
"""
import cv2
import numpy as np

WORK_WIDTH = 640
MIN_OBJ_FRAC = 0.002       # smallest object blob, as a share of the frame
MAX_OBJ_FRAC = 0.30
CABLE_V = 70               # cable: darker than this (V channel)
LINE_MAX = 15              # boundary line is thinner than this (pixels at 640 width)
LINE_CONTRAST = 14         # and at least this much darker than the table next to it
TABLE_TOL = (9, 70, 90)    # how far (H, S, V) a pixel may be from the table colour


def wb_gains(frame):
    r = np.percentile(frame.reshape(-1, 3), 95, axis=0).astype(np.float32)
    return r.max() / np.maximum(r, 1)


def white_balance(frame, gains):
    return np.clip(frame.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def learn_table_colour(hsv):
    """Table = the most common saturated-ish colour in the lower 2/3 of the view."""
    H, W = hsv.shape[:2]
    h = hsv[int(H * 0.3):int(H * 0.85), int(W * 0.15):int(W * 0.85)]     # where the desk is when you look at it
    px = h.reshape(-1, 3)
    px = px[(px[:, 1] > 40) & (px[:, 2] > 60)]
    if len(px) < 100:
        return None
    hist = np.bincount(px[:, 0], minlength=180)
    hue = int(np.argmax(np.convolve(hist, np.ones(5), "same")))
    near = px[np.abs(px[:, 0].astype(int) - hue) <= 6]
    return np.median(near, axis=0)


def table_mask(hsv, table):
    lo = np.array([max(0, table[0] - TABLE_TOL[0]), max(0, table[1] - TABLE_TOL[1]), max(0, table[2] - TABLE_TOL[2])])
    hi = np.array([min(179, table[0] + TABLE_TOL[0]), 255, 255])
    m = cv2.inRange(hsv, lo, hi)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m


def table_region(tmask):
    """Filled outline of the table surface."""
    cs, _ = cv2.findContours(cv2.morphologyEx(tmask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)),
                             cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    reg = np.zeros_like(tmask)
    if cs:
        big = max(cs, key=cv2.contourArea)
        cv2.fillPoly(reg, [cv2.convexHull(big)], 255)
    return reg


def cable_mask(hsv, region):
    """Thin dark lines on the table: the marker-drawn boundary box (also works for a cable).
    A black-hat filter keeps marks that are darker than the table around them and thinner
    than LINE_MAX pixels, so the line is found even when it is brown-ish or faint."""
    v = hsv[:, :, 2]
    bh = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, np.ones((LINE_MAX, LINE_MAX), np.uint8))
    line = cv2.inRange(bh, LINE_CONTRAST, 255)
    line = cv2.bitwise_and(line, cv2.erode(region, np.ones((15, 15), np.uint8)))   # ignore desk edges
    line = cv2.morphologyEx(line, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, CABLE_V))
    return line, dark


def cable_segments(thin):
    """Long thin pieces = the boundary line (short bits are edges, text, wood grain)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thin)
    keep = np.zeros_like(thin)
    W = thin.shape[1]
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if max(w, h) >= 0.12 * W and a < 0.35 * w * h + 50:      # long and thin, not a filled blob
            keep[lab == i] = 255
    return keep


def working_area(line, region, shape, centers=(), objects=None):
    """Area inside the marker box, found by casting rays from the middle of the items:
    along each of 90 directions the first line hit is the box (the box surrounds the items;
    the desk edge, cables and shadows lie further out or are on the items, which are masked).
    Gaps in the line (faint corners, a hand on the line) are filled from neighbouring rays.
    Returns (area, found)."""
    H, W = shape
    area = np.zeros(shape, np.uint8)
    pts0 = cv2.findNonZero(region)
    if pts0 is None:
        return region.copy(), False
    if len(centers):
        cx, cy = np.mean(np.array(centers, float), axis=0)
    else:
        x, y, w, h = cv2.boundingRect(pts0)
        cx, cy = x + w / 2.0, y + h / 2.0
    ln = line.copy()
    if objects is not None:
        ln[cv2.dilate(objects, np.ones((31, 31), np.uint8)) > 0] = 0      # item edges and shadows
    N = 90
    r = np.full(N, np.nan)
    rmax = int(np.hypot(W, H))
    steps = np.arange(6, rmax, 2)
    for k in range(N):
        t = 2 * np.pi * k / N
        xs = (cx + steps * np.cos(t)).astype(int)
        ys = (cy + steps * np.sin(t)).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        xs, ys, st = xs[ok], ys[ok], steps[ok]
        hit = np.nonzero(ln[ys, xs])[0]
        if len(hit):
            r[k] = st[hit[0]]
    if np.isnan(r).mean() > 0.2:                 # too much of the box not seen: not sure
        return region.copy(), False
    # robust smoothing: replace gaps / outliers by the median of the neighbours
    rr = r.copy()
    for k in range(N):
        win = r[[(k + j) % N for j in range(-4, 5)]]
        med = np.nanmedian(win) if not np.all(np.isnan(win)) else np.nan
        if np.isnan(r[k]) or (not np.isnan(med) and abs(r[k] - med) > 0.25 * med):
            rr[k] = med
    if np.isnan(rr).any() or (rr != r).mean() > 0.3:
        return region.copy(), False
    ang = 2 * np.pi * np.arange(N) / N
    poly = np.stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(area, [cv2.convexHull(poly)], 255)
    if cv2.countNonZero(area) < 0.05 * H * W:
        return region.copy(), False
    return cv2.dilate(area, np.ones((11, 11), np.uint8)), True


N_BINS = 15
SAT_MIN = 60


def look_bins(hsv, table_v):
    """Per-pixel 'look' code that does not change much with exposure:
    0-11 = colour (hue) for coloured pixels, 12/13/14 = dark / mid / bright grey,
    with grey levels measured relative to the table brightness."""
    h, s_, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2].astype(np.float32)
    bins = (h.astype(np.int32) * 12 // 180).astype(np.uint8)
    grey = (s_ < SAT_MIN) | (v < 40)
    rel = v / max(1.0, float(table_v))
    g = np.where(rel < 0.45, 12, np.where(rel < 0.8, 13, 14)).astype(np.uint8)
    bins[grey] = g[grey]
    return bins


def look_hist(bins, mask):
    hist = np.bincount(bins[mask > 0], minlength=N_BINS).astype(np.float32)
    hist /= max(1.0, hist.sum())
    return hist.reshape(-1, 1)


BOX_CM = (76.2, 50.8)        # working box: 30 x 20 inches
LOCK_FRAMES = 3              # box seen steadily, items centred, this many frames -> lock it
LOST_FRAMES = 15             # tracking failed this many frames -> unlock and look for the box again


def quad_from_mask(area):
    """Four corners of the box outline (TL, TR, BR, BL), or None."""
    cs, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(c, True)
    for eps in np.linspace(0.01, 0.12, 23):
        q = cv2.approxPolyDP(c, eps * peri, True)
        if len(q) == 4:
            q = q.reshape(4, 2).astype(np.float32)
            s_ = q.sum(1); d_ = np.diff(q, axis=1).ravel()
            return np.array([q[np.argmin(s_)], q[np.argmin(d_)], q[np.argmax(s_)], q[np.argmax(d_)]], np.float32)
    return None


class BoxLock:
    """Remembers the working box once it has been seen well, then follows it as the head
    moves (feature matching on the desk + homography) instead of finding it every frame."""
    def __init__(self):
        self.locked = False
        self.run = 0
        self.prev = None
        self.lost = 0
        self.orb = cv2.ORB_create(800)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def force_lock(self, gray, quad, nonfeat, region=None):
        """Lock a given quad (e.g. a box around the three chosen items) and follow it.
        region: where features may come from (the desk plane around the area). Without it the
        whole view is used - monitors, the wearer's lap and hands then pull the box around."""
        self.region_scale = 0.2          # the sheet plus a 20% border of desk
        mask = cv2.bitwise_not(cv2.dilate(nonfeat, np.ones((25, 25), np.uint8)))
        if region is not None:
            mask = cv2.bitwise_and(mask, region)
        kp, des = self.features(gray, mask)
        if des is None or len(kp) < 30:
            return False
        self.ref_kp, self.ref_des, self.ref_quad = kp, des, np.float32(quad)
        self.quad, self.locked, self.lost = np.float32(quad), True, 0
        self.centre = self.quad.mean(0)
        self.virtual = True              # not the 30x20 in marker box: no cm sizes from it
        return True

    def centred(self, area, blobs):
        """True if the three items sit roughly in the middle: similar gaps on the left and right.
        (Not needed when the wearer picked the items by looking at them.)"""
        if getattr(self, "skip_centre", False):
            return True
        inside = [b for b in blobs if b["inside_raw"]]
        if len(inside) != 3:
            return False
        ys = int(np.mean([b["center"][1] for b in inside]))
        row = np.nonzero(area[min(max(ys, 0), area.shape[0] - 1)])[0]
        if len(row) < 2:
            return False
        xl, xr = row[0], row[-1]
        left = min(b["box"][0] for b in inside) - xl
        right = xr - max(b["box"][0] + b["box"][2] for b in inside)
        return left > 0 and right > 0 and abs(left - right) < 0.3 * (xr - xl)

    def features(self, gray, mask):
        return self.orb.detectAndCompute(gray, mask)

    def try_lock(self, gray, area, blobs, objm):
        quad = quad_from_mask(area)
        steady = (self.prev is not None and quad is not None and
                  np.abs(quad - self.prev).max() < 0.08 * area.shape[1])
        self.prev = quad
        good = quad is not None and self.centred(area, blobs) and (steady or self.run == 0)
        self.run = self.run + 1 if good else max(0, self.run - 1)     # a bad frame only sets it back a bit
        if self.run >= LOCK_FRAMES:
            mask = cv2.bitwise_not(cv2.dilate(objm, np.ones((25, 25), np.uint8)))
            kp, des = self.features(gray, mask)
            if des is not None and len(kp) >= 60:
                self.ref_kp, self.ref_des, self.ref_quad = kp, des, quad
                self.quad, self.locked, self.lost = quad, True, 0
                self.virtual = False
                self.centre = quad.mean(0)
                return True
        return False

    def desk_region(self, shape, quad=None, scale=None):
        """The area quad grown by `scale` of its size: the desk plane next to the area, where
        features move exactly like the area itself."""
        q = np.float32(self.quad if quad is None else quad)
        c = q.mean(0)
        g = c + (q - c) * (1.0 + (self.region_scale if scale is None else scale))
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [g.astype(np.int32)], 255)
        return m

    def track(self, gray, objm, region=None):
        """Move the locked box to the current view. Returns True if tracked this frame.
        objm: things that move by themselves (items, hands); region: where to look for features
        (default: the desk around the locked area)."""
        mask = cv2.bitwise_not(cv2.dilate(objm, np.ones((25, 25), np.uint8)))
        if region is None and getattr(self, "region_scale", None):
            region = self.desk_region(gray.shape)
        if region is not None:
            mask = cv2.bitwise_and(mask, region)
        kp, des = self.features(gray, mask)
        ok = False
        if des is not None and len(kp) >= 30:
            pairs = self.bf.knnMatch(self.ref_des, des, k=2)
            good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) >= 25:
                src = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
                dst = np.float32([kp[m.trainIdx].pt for m in good])
                Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if Hm is not None and inl.sum() >= 20:
                    q = cv2.perspectiveTransform(self.ref_quad.reshape(-1, 1, 2), Hm).reshape(4, 2)
                    if cv2.contourArea(q) > 0.03 * gray.shape[0] * gray.shape[1] and cv2.isContourConvex(q.astype(np.int32)):
                        self.quad, ok = q.astype(np.float32), True
        self.lost = 0 if ok else self.lost + 1
        if self.lost >= LOST_FRAMES and not getattr(self, "permanent", False):
            self.locked, self.run, self.prev = False, 0, None
        self.centre = self.quad.mean(0)
        return ok

    def mask(self, shape):
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [self.quad.astype(np.int32)], 255)
        return cv2.dilate(m, np.ones((11, 11), np.uint8))

    def to_cm(self):
        """Homography from the image to the table, in cm (box corners = 76.2 x 50.8 cm)."""
        q = self.quad
        w = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
        h = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
        W, H = BOX_CM if w >= h else BOX_CM[::-1]
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        return cv2.getPerspectiveTransform(q, dst)


class Detector:
    def __init__(self):
        self.lock = BoxLock()
        self.world = None                # WorldBox when head tracking is available
        self.pose = None
        self.n, self.bad_fit = 0, 0
        self.gains = None
        self.table = None

    def __call__(self, frame_bgr, adapt=True, hint_centers=None, pose=None):
        g = wb_gains(frame_bgr)
        self.gains = g if self.gains is None else (0.9 * self.gains + 0.1 * g if adapt else self.gains)
        wb = cv2.GaussianBlur(white_balance(frame_bgr, self.gains), (5, 5), 0)
        hsv = cv2.cvtColor(wb, cv2.COLOR_BGR2HSV)
        t = learn_table_colour(hsv)
        if t is not None:
            self.table = t if self.table is None else 0.9 * self.table + 0.1 * t
        if self.table is None:
            return [], None, None
        tm = table_mask(hsv, self.table)
        region = table_region(tm)
        sharp = cv2.cvtColor(cv2.GaussianBlur(white_balance(frame_bgr, self.gains), (3, 3), 0), cv2.COLOR_BGR2HSV)
        thin, dark = cable_mask(sharp, region)
        cable = cable_segments(thin)

        obj = cv2.bitwise_not(tm)
        obj = cv2.bitwise_and(obj, cv2.dilate(region, np.ones((25, 25), np.uint8)))   # whole table
        obj = cv2.bitwise_and(obj, cv2.bitwise_not(cv2.dilate(cable, np.ones((3, 3), np.uint8))))
        obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        H, W = obj.shape
        bins = look_bins(hsv, self.table[2])
        blobs = []
        # all outlines, nested ones too: an item can sit inside a ring formed by the desk edge
        cs, hier = cv2.findContours(obj, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for ci, c in enumerate(cs):
            a = cv2.contourArea(c)
            if hier is not None and hier[0][ci][3] >= 0:
                continue                               # inner edge of a ring, not a shape
            if hier is not None and hier[0][ci][2] >= 0 and a > 0.05 * H * W:
                continue                               # a big ring (desk edge + line) around the items
            if not (MIN_OBJ_FRAC * H * W <= a <= MAX_OBJ_FRAC * H * W):
                continue
            x, y, w, h = cv2.boundingRect(c)
            if a / float(w * h) < 0.5 or not (0.25 <= w / float(h) <= 4):
                continue
            m = np.zeros_like(obj)
            cv2.drawContours(m, [c], -1, 255, -1)
            # dark parts joined to the cable (power adapter, plugs) are part of the boundary
            touch = cv2.countNonZero(cv2.bitwise_and(cv2.dilate(m, np.ones((9, 9), np.uint8)), cable))
            dark_frac = cv2.countNonZero(cv2.bitwise_and(m, dark)) / max(1.0, a)
            if touch > 15 and dark_frac > 0.5:
                continue
            hist = look_hist(bins, m)
            blobs.append({"box": (x, y, w, h), "area": a, "contour": c, "hist": hist, "mask": m, "center": (x + w / 2.0, y + h / 2.0)})
        objm = np.zeros_like(obj)
        for b in blobs:
            objm = cv2.bitwise_or(objm, b["mask"])
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # features for following the box: only on the flat desk, not on items, monitors or cables
        nonfeat = cv2.bitwise_or(objm, cv2.bitwise_not(cv2.dilate(region, np.ones((31, 31), np.uint8))))
        self.n += 1
        if self.lock.locked and self.n % 5 == 0:     # check now and then that it still fits the line
            det_area, det_ok = working_area(cable, region, tm.shape,
                                            hint_centers if hint_centers else [b["center"] for b in blobs], objm)
            if det_ok:
                lm = self.lock.mask(tm.shape)
                iou = cv2.countNonZero(cv2.bitwise_and(lm, det_area)) / max(1, cv2.countNonZero(cv2.bitwise_or(lm, det_area)))
                self.bad_fit = self.bad_fit + 1 if iou < 0.6 else 0
                if self.bad_fit >= 3:
                    self.lock.locked, self.lock.run, self.lock.prev, self.bad_fit = False, 0, None, 0
        if self.world is not None and pose is not None and self.world.W is not None:
            # box fixed in 3D with the head tracking: just project it, nothing to detect
            area = self.world.mask(pose, tm.shape)
            loop = True
            for b in blobs:
                b["inside"] = cv2.countNonZero(cv2.bitwise_and(b.pop("mask"), area)) >= 0.5 * b["area"]
                try:
                    b["cm2"] = self.world.contour_cm2(b["contour"], pose)
                except Exception:
                    b["cm2"] = None
            self.area_mask, self.loop_found, self.pose = area, True, pose
            return blobs, area, bins
        self.pose = pose
        if self.lock.locked:                    # box already known: follow it, don't re-detect
            tracked = self.lock.track(gray, nonfeat)
            if self.lock.locked:
                area = self.lock.mask(tm.shape)
                loop = tracked or self.lock.lost < 5
                for b in blobs:
                    b["inside"] = (not loop) or cv2.countNonZero(cv2.bitwise_and(b.pop("mask"), area)) >= 0.5 * b["area"]
                self._add_cm(blobs)
                self.area_mask, self.loop_found = area, loop
                return blobs, area, bins
        area, loop = working_area(cable, region, tm.shape,
                                  hint_centers if hint_centers else [b["center"] for b in blobs], objm)
        if loop:
            for b in blobs:
                b["inside_raw"] = cv2.countNonZero(cv2.bitwise_and(b["mask"], area)) >= 0.8 * b["area"]
            if self.world is not None and pose is not None:
                # head tracking available: fix the box in 3D from several good views
                quad = quad_from_mask(cv2.erode(area, np.ones((11, 11), np.uint8)))   # on the line itself
                if quad is not None and self.lock.centred(area, blobs):
                    self.world.add_view(quad, pose)
            else:
                self.lock.try_lock(gray, area, blobs, nonfeat)
        if loop:
            self.last_area, self.last_area_age = area, 0
        elif getattr(self, "last_area_age", 99) < 3:   # box hidden for a moment (hand): keep the last one
            self.last_area_age += 1
            area, loop = self.last_area, True
        for b in blobs:
            b["inside"] = (not loop) or cv2.countNonZero(cv2.bitwise_and(b.pop("mask"), area)) >= 0.5 * b["area"]
        for b in blobs:
            b.pop("inside_raw", None)
        self._add_cm(blobs)
        self.area_mask, self.loop_found = area, loop
        return blobs, area, bins

    def _add_cm(self, blobs):
        """Footprint in cm^2 on the table (only when the box is locked)."""
        Hc = self.lock.to_cm() if (self.lock.locked and not getattr(self.lock, "virtual", False)) else None
        for b in blobs:
            if Hc is not None:
                p = cv2.perspectiveTransform(b["contour"].reshape(-1, 1, 2).astype(np.float32), Hc)
                b["cm2"] = float(cv2.contourArea(p))
            else:
                b["cm2"] = None
