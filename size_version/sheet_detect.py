"""Working area = a dark sheet (cloth) on the desk. Items = the bright shapes on it.

Same interface as stack_detect.Detector, so stack_assistant / stack_tracker work unchanged:
    blobs, area_mask, look_codes = det(frame, hint_centers=None, pose=None)

Locking: the sheet is found each frame until it is LOCKED. After that it is never searched
for again (looking around does not move it):
  * with head tracking (VIO): the sheet corners are fixed in 3D. The desk height comes from
    seeing the corners from two head positions a few cm apart (triangulation).
  * without head tracking: the sheet is followed in the image by matching desk texture.
Locking happens when the wearer has confirmed the centre item by looking at it
(stack_assistant asks for that), or - if eye gaze is not available - when the sheet and three
items have been seen steadily for a moment.
"""
import numpy as np
import cv2

import stack_detect as SD

WORK_WIDTH = SD.WORK_WIDTH
SHEET_V = 95            # sheet pixels are darker than this (after white balance)
SHEET_S = 140           # ... and not strongly coloured
MIN_SHEET_FRAC = 0.08   # the sheet covers at least this share of the view
ITEM_DV = 45            # items are at least this much brighter than the sheet
ITEM_DS = 50            # ... or this much more saturated (and a little brighter)
STEADY_FRAMES = 5
LOCK_QUALITY = 0.87     # lock only on a clean view: 87% of the outline is sheet or item
LOCK_QUALITY_3D = 0.78  # views for the 3D lock (the rectangle check and 3-of-6 agreement guard it)
MIN_BASELINE_M = 0.06   # head must move this much between two views to get the desk height
DESK_MIN_M, DESK_MAX_M = 0.25, 0.9   # plausible desk distance below the eyes when seated
SHEET_M = (0.584, 0.406)             # the black sheet: 23 x 16 in (None = unknown size)
SIZE_TOL = 0.12                      # summed relative error of the two sides for a size match
RECT_MIN_M, RECT_MAX_M = 0.15, 1.5   # sheet side lengths
RECT_SIDE_TOL = 0.3                  # opposite sides may differ by this share
RECT_ANGLE_TOL = 20                  # corners within 90 +- this many degrees
WB_EVERY = 10           # update the white balance every this many frames
LENS_EVERY = 30         # re-measure the fisheye border every this many frames
OUT_MARGIN = 0.25       # items put down this far (share of view width) around the sheet are reported


def order_quad(q):
    q = np.asarray(q, np.float32).reshape(-1, 2)
    s = q.sum(1)
    d = np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def lens_mask(v):
    """Usable image: everything except the black corners of the fisheye picture."""
    H, W = v.shape
    blk = (v < 14).astype(np.uint8)
    ff = blk.copy()
    m = np.zeros((H + 2, W + 2), np.uint8)
    for x, y in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        if ff[y, x]:
            cv2.floodFill(ff, m, (x, y), 2)
    return ((ff != 2) * 255).astype(np.uint8)


def bright_items(hsv, valid):
    """Bright, compact shapes - the items on the dark sheet (and other bright things)."""
    v = hsv[:, :, 2]
    # brighter than the darkest surroundings within ~1/6 of the view (top-hat), so big white
    # items are found as well as small ones
    H0, W0 = v.shape
    small = cv2.resize(v, (W0 // 4, H0 // 4), interpolation=cv2.INTER_AREA)
    back = cv2.morphologyEx(small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (51, 51)))
    back = cv2.resize(cv2.blur(back, (9, 9)), (W0, H0))
    sat = hsv[:, :, 1]
    m = (((v.astype(int) - back.astype(int)) > 35) & (v > 55) & (valid > 0)).astype(np.uint8) * 255
    # split shapes that only touch through a thin bright bridge (desk edge, hands)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    H, W = v.shape
    out = []
    # every OUTER boundary, also those nested inside a bright surround: a light desk can form a
    # closed ring around the sheet, and with RETR_EXTERNAL the items inside it were lost
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c, hh in zip(cs, hier[0] if hier is not None else []):
        if hh[3] != -1:                  # a hole, not a shape
            continue
        a = cv2.contourArea(c)
        if not (0.002 * H * W <= a <= 0.15 * H * W):
            continue
        x, y, w, h = cv2.boundingRect(c)
        if a / float(w * h) < 0.55 or not (0.2 <= w / float(h) <= 5):
            continue
        out.append(c)
    return out


def _seed_item(hsv, x, y, W, H, half=60):
    """Shape of the item at (x, y): the bright region containing it, kept within a window around
    it (so a bright desk joined to it is cut off). Falls back to a small circle."""
    x0, y0, x1, y1 = max(0, x - half), max(0, y - half), min(W, x + half), min(H, y + half)
    v = hsv[y0:y1, x0:x1, 2].astype(int)
    edge = np.concatenate([v[0], v[-1], v[:, 0], v[:, -1]])
    dark = np.percentile(edge, 25)                      # the sheet around it (mostly)
    m = ((v > dark + 40) | (hsv[y0:y1, x0:x1, 1].astype(int) > np.percentile(
        np.concatenate([hsv[y0, x0:x1, 1], hsv[y1 - 1, x0:x1, 1]]), 50) + 60)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    k = lab_[y - y0, x - x0]
    if k > 0 and st[k, cv2.CC_STAT_AREA] >= 200:
        comp = (lab_ == k).astype(np.uint8) * 255
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        return cv2.convexHull(c) + np.array([[x0, y0]], np.int32)
    return cv2.ellipse2Poly((x, y), (14, 14), 0, 0, 360, 30).reshape(-1, 1, 2).astype(np.int32)


def find_sheet(hsv, prefer=None, lab=None, valid=None):
    """Mask (filled, items included) and 4 corners of the sheet, or (None, None).

    Found from the items outwards: the sheet is whatever surrounds the bright items and has
    the same colour as the band just around them - so it works whether the sheet looks black
    or grey, and clutter elsewhere on the desk does not matter."""
    H, W = hsv.shape[:2]
    if valid is None:
        valid = lens_mask(hsv[:, :, 2])
    items = bright_items(hsv, valid)
    # the picked items (from pointing) that the bright-shape search missed - e.g. an item whose
    # bright area touches a bright desk next to the sheet - are added as small seeds, so the
    # sheet grows around all of them (bright room, 2 Dec)
    if prefer is not None and len(prefer) >= 2:
        for c in prefer:
            if not any(cv2.pointPolygonTest(it, (float(c[0]), float(c[1])), True) > -15 for it in items):
                x, y = int(round(c[0])), int(round(c[1]))
                if 0 <= x < W and 0 <= y < H and valid[y, x] > 0:
                    items.append(_seed_item(hsv, x, y, W, H))
    if len(items) < 2:
        return None, None
    if lab is None:
        return None, None
    import itertools
    centres = [np.mean(c.reshape(-1, 2), 0) for c in items]
    # colour of the band just around each bright shape: items on the sheet share a dark band
    rings = []
    for c in items:
        m1 = np.zeros((H, W), np.uint8)
        cv2.drawContours(m1, [c], -1, 255, -1)
        r = cv2.subtract(cv2.dilate(m1, np.ones((21, 21), np.uint8)), cv2.dilate(m1, np.ones((7, 7), np.uint8)))
        r = cv2.bitwise_and(r, valid)
        px = lab[r > 0]
        rings.append(np.median(px, 0).astype(float) if len(px) > 20 else np.array([255.0, 128, 128]))
    ref = np.mean(prefer, 0) if prefer is not None and len(prefer) else None
    best_g, best_cost = None, None
    k = min(3, len(items))
    for g in itertools.combinations(range(len(items)), k):
        diff = sum(np.linalg.norm(rings[a] - rings[b]) for a, b in itertools.combinations(g, 2))
        dark = sum(rings[i][0] for i in g) / k                       # darker surroundings = sheet
        spread = sum(np.hypot(*(centres[a] - centres[b])) for a, b in itertools.combinations(g, 2)) / W
        cost = diff + 0.5 * dark + 40 * spread
        if ref is not None:
            cost += 60 * np.hypot(*(np.mean([centres[i] for i in g], 0) - ref)) / W
        if best_cost is None or cost < best_cost:
            best_g, best_cost = g, cost
    group = [items[i] for i in best_g]
    find_sheet.centres = sorted([tuple(centres[i]) for i in best_g])      # left to right
    im = np.zeros((H, W), np.uint8)
    cv2.drawContours(im, group, -1, 255, -1)
    ring = cv2.subtract(cv2.dilate(im, np.ones((21, 21), np.uint8)), cv2.dilate(im, np.ones((7, 7), np.uint8)))
    ring = cv2.bitwise_and(ring, valid)
    px = lab[ring > 0].astype(np.float32)
    if len(px) < 50:
        return None, None
    med = np.median(px, 0)
    dist = np.linalg.norm(lab.astype(np.float32) - med, axis=2)
    spread = np.median(np.linalg.norm(px - med, axis=1))
    T = float(np.clip(3.0 * spread, 10, 28))
    if med[0] > 150:                                  # surroundings are bright: not a dark sheet
        return None, None
    same = ((dist < T) & (valid > 0)).astype(np.uint8) * 255
    # the sheet's edge stops the growth: cut along strong edges (sheet against desk, monitor ...)
    L = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(L, 25, 60), np.ones((3, 3), np.uint8))
    same = cv2.bitwise_and(same, cv2.bitwise_not(edges))
    same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # and it cannot be much bigger than the group of items
    gx, gy, gw, gh = cv2.boundingRect(cv2.findNonZero(im))
    reach = np.zeros((H, W), np.uint8)
    cv2.ellipse(reach, (int(gx + gw / 2), int(gy + gh / 2)), (int(gw * 1.1 + 40), int(gh * 2.2 + 50)), 0, 0, 360, 255, -1)
    same = cv2.bitwise_and(same, reach)
    same = cv2.bitwise_or(same, cv2.dilate(im, np.ones((9, 9), np.uint8)))    # items belong to it
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(same)
    ids = set(np.unique(lab_cc[(im > 0)])) - {0}
    if not ids:
        return None, None
    k = max(ids, key=lambda i: st[i, cv2.CC_STAT_AREA])
    comp = (lab_cc == k).astype(np.uint8) * 255
    if cv2.countNonZero(comp) < MIN_SHEET_FRAC * H * W:
        return None, None
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    best = cv2.convexHull(cv2.findNonZero(comp))
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [best], 255)
    mask = cv2.bitwise_and(mask, valid)
    # quality: inside the outline, (almost) everything is sheet-coloured or an item
    inside = cv2.countNonZero(mask)
    good = cv2.countNonZero(cv2.bitwise_and(mask, cv2.bitwise_or(((dist < T) * 255).astype(np.uint8),
                                                                  cv2.dilate(im, np.ones((9, 9), np.uint8)))))
    find_sheet.quality = good / max(1.0, inside)
    if find_sheet.quality < 0.7 or cv2.countNonZero(cv2.bitwise_and(mask, valid)) < 0.9 * inside:
        return None, None
    # 4 corners: try a few ways and keep the quad that covers the sheet outline best
    cands = []
    peri = cv2.arcLength(best, True)
    for eps in np.linspace(0.01, 0.1, 19):
        q = cv2.approxPolyDP(best, eps * peri, True)
        if len(q) == 4:
            cands.append(order_quad(q))
            break
    pts = [p for p in best.reshape(-1, 2).astype(np.float64)]
    while len(pts) > 4:
        nn = len(pts)
        areas = []
        for i in range(nn):
            a_, b_ = pts[i] - pts[i - 1], pts[(i + 1) % nn] - pts[i - 1]
            areas.append(abs(a_[0] * b_[1] - a_[1] * b_[0]))
        pts.pop(int(np.argmin(areas)))
    cands.append(order_quad(np.array(pts, np.float32)))
    cands.append(order_quad(cv2.boxPoints(cv2.minAreaRect(best))))
    quad, best_iou = None, -1
    for q in cands:
        qm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(qm, [q.astype(np.int32)], 255)
        iou = cv2.countNonZero(cv2.bitwise_and(qm, mask)) / max(1, cv2.countNonZero(cv2.bitwise_or(qm, mask)))
        if iou > best_iou:
            quad, best_iou = q, iou
    return mask, quad


def rect_check(W):
    """The sheet is a rectangle: its 4 corners on the desk (metres, TL TR BR BL) must look like one."""
    P = np.asarray(W, float)[:, :2]
    sides = [np.linalg.norm(P[(k + 1) % 4] - P[k]) for k in range(4)]
    if min(sides) < RECT_MIN_M or max(sides) > RECT_MAX_M:
        return False, "size %.2f-%.2f m" % (min(sides), max(sides))
    for a, b in ((0, 2), (1, 3)):
        if abs(sides[a] - sides[b]) > RECT_SIDE_TOL * max(sides[a], sides[b]):
            return False, "opposite sides %.2f / %.2f m" % (sides[a], sides[b])
    for k in range(4):
        u, v = P[k - 1] - P[k], P[(k + 1) % 4] - P[k]
        ang = np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))
        if abs(ang - 90) > RECT_ANGLE_TOL:
            return False, "corner angle %.0f deg" % ang
    return True, ""


class SheetWorld:
    """Sheet corners fixed in 3D (uses world_box.WorldBox for the camera maths)."""
    def __init__(self, wb):
        self.wb = wb
        self.views = []          # (quad, T) before locking

    def add(self, quad, T, centres=None):
        self.views.append((np.float32(quad), np.asarray(T), centres))
        self.views = self.views[-400:]

    def try_size_fix(self, quad, T, sheet_m):
        """One view is enough when the sheet's real size is known: find the desk height at which
        the 4 corners measure sheet_m (long, short side in metres). Accepted when 3 of the last 6
        views agree within 2 cm. A cut-off or overgrown outline has the wrong size: rejected."""
        if sheet_m is None or quad is None:
            return False
        Hc, Wc = self.wb.cam.size[1], self.wb.cam.size[0]
        q = np.float32(quad)
        if not all(2 <= p[0] < Wc - 2 and 2 <= p[1] < Hc - 2 for p in q):
            return False                                # all four corners must be in view
        rays = [self.wb._ray(p, T) for p in q]
        if any(not np.isfinite(r).all() or r[2] >= -1e-3 for _o, r in rays):
            return False
        L, S = max(sheet_m), min(sheet_m)
        best = None
        for z in np.linspace(T[2, 3] - DESK_MAX_M, T[2, 3] - DESK_MIN_M, 260):
            Wc_ = np.array([self.wb._hit(o, r, z) for o, r in rays])
            sides = [np.linalg.norm(Wc_[(k + 1) % 4] - Wc_[k]) for k in range(4)]
            a, b = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            lo, sh = max(a, b), min(a, b)
            err = abs(lo - L) / L + abs(sh - S) / S
            if best is None or err < best[0]:
                best = (err, z, Wc_)
        err, z, W = best
        ok, why = rect_check(W)
        if err > SIZE_TOL or not ok:
            return False                                # not the sheet's size/shape from this view
        self.size_est = (getattr(self, "size_est", []) + [float(z)])[-6:]
        e = sorted(self.size_est)
        trip = min((e[i:i + 3] for i in range(len(e) - 2)), key=lambda w: w[2] - w[0], default=None)
        if trip is None or trip[2] - trip[0] > 0.02:
            return False
        zf = float(np.median(trip))
        self.wb.W = np.array([self.wb._hit(o, r, zf) for o, r in rays])
        self.wb.z = zf
        self.by_size = True
        return True

    def try_fix(self):
        """Triangulate the corners from the two views furthest apart. True when fixed."""
        if len(self.views) < 2:
            return False
        last_q, last_T, _c = self.views[-1]
        best = max(self.views[:-1], key=lambda v: np.linalg.norm(v[1][:3, 3] - last_T[:3, 3]))
        if np.linalg.norm(best[1][:3, 3] - last_T[:3, 3]) < MIN_BASELINE_M:
            return False
        # desk height from the ITEMS (real, well-matched points; the sheet's corners are often
        # cut off by the edge of the view): triangulate each item centre from the two views.
        # Two items are enough (a dark item is often not found as a bright shape).
        c1s, c2s = best[2], self.views[-1][2]
        if c1s is None or c2s is None or len(c1s) != len(c2s) or len(c1s) < 2:
            return False
        P = []
        for c1, c2 in zip(c1s, c2s):
            o1, r1 = self.wb._ray(c1, best[1])
            o2, r2 = self.wb._ray(c2, last_T)
            if not (np.isfinite(r1).all() and np.isfinite(r2).all()):
                return False
            w0 = o1 - o2
            a, b, c = r1 @ r1, r1 @ r2, r2 @ r2
            d, e = r1 @ w0, r2 @ w0
            den = a * c - b * b
            if den < 1e-9:
                return False
            s_, u = (b * e - c * d) / den, (a * e - b * d) / den
            if s_ <= 0 or u <= 0:
                return False
            P.append((o1 + s_ * r1 + o2 + u * r2) / 2)
        zs = np.sort(np.array(P)[:, 2])
        # at least two items must agree on the height (the third may be a mismatch)
        pairs = [(zs[i + 1] - zs[i], (zs[i] + zs[i + 1]) / 2) for i in range(len(zs) - 1)]
        gap, zpair = min(pairs)
        if gap > 0.03:
            return False
        z = float(zpair) - 0.02                       # item tops are ~2 cm above the sheet
        below = float(last_T[2, 3] - z)
        if not (DESK_MIN_M <= below <= DESK_MAX_M):   # e.g. 0.02 m or 0.17 m: a mismatch, not the desk
            return False
        # one measurement can still be wrong: fix only when several agree
        self.z_est = (getattr(self, "z_est", []) + [below])[-6:]
        e = sorted(self.z_est)
        trip = min((e[i:i + 3] for i in range(len(e) - 2)), key=lambda w: w[2] - w[0], default=None)
        if trip is None or trip[2] - trip[0] > 0.03:   # any three of the last six must agree
            return False
        z = float(last_T[2, 3] - np.median(trip))
        # final corners: rays of the latest view meeting the desk plane
        W = []
        Hc, Wc = self.wb.cam.size[1], self.wb.cam.size[0]
        if not all(0 <= q[0] < Wc and 0 <= q[1] < Hc for q in last_q):
            return False                            # need a view with all four corners in sight
        for k in range(4):
            o, r = self.wb._ray(last_q[k], last_T)
            if r[2] >= -1e-3:
                return False
            W.append(self.wb._hit(o, r, z))
        W = np.array(W)
        ok, why = rect_check(W)
        if not ok:                                  # e.g. a wedge from an outline that ran off the sheet
            if why != getattr(self, "last_reject", None):
                print(f"\n(3D lock rejected: the sheet outline is not a rectangle - {why}; still looking)")
                self.last_reject = why
            return False
        self.wb.W, self.wb.z = W, z
        return True


class SheetDetector:
    def __init__(self):
        self.gains = None
        self.lock = SD.BoxLock()          # 2D follow (no head tracking)
        self.world = None                 # world_box.WorldBox when head tracking is available
        self.sheet_world = None
        self.pose = None
        self.area_mask = None
        self.loop_found = False
        self.candidate = None             # (mask, quad) of the sheet seen now, before locking
        self.steady = 0
        self.prev_quad = None
        self.confirmed = False            # wearer confirmed by looking at the centre item
        self.auto_lock = False            # no gaze: lock when steady
        self.n = 0
        self.quality = 0.0
        self.candidates = []
        self.valid = None                 # usable part of the fisheye image (cached)
        self.want_cm2 = True              # measure item sizes in cm (only needed while learning)
        self.look_outside = False         # also report items put down next to the sheet
        self.hands = []
        self.sheet_m = SHEET_M            # real sheet size (long, short) in metres, or None

    @property
    def locked(self):
        return (self.world is not None and self.world.W is not None) or self.lock.locked

    def confirm(self):
        self.confirmed = True

    def reset(self):
        self.lock.locked = False
        if self.world is not None:
            self.world.W = None
        self.sheet_world = None
        self.confirmed = False
        self.steady = 0

    FRAME = False
    LOCK_Q, LOCK_Q3D = LOCK_QUALITY, LOCK_QUALITY_3D

    def _find(self, hsv, frame_bgr, hints):
        """(mask, quad, quality, item centres) of the sheet seen now; mask None if not found."""
        lab = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
        find_sheet.quality = 0.0
        sheet, quad = find_sheet(hsv, hints, lab, self.valid)
        return sheet, quad, find_sheet.quality, getattr(find_sheet, "centres", None)

    def _moving_mask(self, shape):
        """Things that move by themselves - the items (last frame) and the hands - so the 2D lock
        does not follow them."""
        m = np.zeros(shape, np.uint8)
        for b in getattr(self, "last_blobs", []):
            cv2.drawContours(m, [b["contour"]], -1, 255, -1)
        for pts in getattr(self, "hands", []):          # one point list per hand
            if len(pts) >= 3:
                hull = cv2.convexHull(np.asarray(pts, np.float32).reshape(-1, 1, 2).astype(np.int32))
                cv2.fillPoly(m, [hull], 255)
        return cv2.dilate(m, np.ones((31, 31), np.uint8))

    def _outside_items(self, hsv, bins, area, inside_blobs):
        """Bright shapes lying just OFF the sheet (on the desk around it). They are marked
        inside=False; the tracker only accepts one if it looks and measures like a missing item,
        so desk clutter that looks different is ignored."""
        H, W = area.shape
        pts = cv2.findNonZero(area)
        if pts is None:
            return []
        ax, ay, aw, ah = cv2.boundingRect(pts)
        mg = OUT_MARGIN * W
        # brighter than the desk's local MEDIUM (not its darkest spots, as on the sheet: wood
        # grain would make the whole desk "bright" and swallow the item)
        v = hsv[:, :, 2]
        small = cv2.resize(v, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        back = cv2.resize(cv2.medianBlur(small, 41), (W, H))
        near = np.zeros((H, W), np.uint8)
        cv2.rectangle(near, (int(ax - mg), int(ay - mg)), (int(ax + aw + mg), int(ay + ah + mg)), 255, -1)
        m = (((v.astype(int) - back.astype(int)) > 35) & (self.valid > 0) & (near > 0) &
             (area == 0)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a_ = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if not (SD.MIN_OBJ_FRAC * H * W <= a_ <= 0.1 * H * W) or a_ / float(w * h) < 0.5:
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            if area[min(int(cy), H - 1), min(int(cx), W - 1)] > 0:
                continue                                  # on the sheet: found by _items already
            if not (ax - mg <= cx <= ax + aw + mg and ay - mg <= cy <= ay + ah + mg):
                continue                                  # far from the sheet: other desk things
            if any(abs(cx - b["center"][0]) < (w + b["box"][2]) / 2 and
                   abs(cy - b["center"][1]) < (h + b["box"][3]) / 2 for b in inside_blobs):
                continue                                  # partly on the sheet: already an item
            m = np.zeros((H, W), np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            out.append({"box": (x, y, w, h), "area": cv2.contourArea(c), "contour": c,
                        "hist": SD.look_hist(bins, m), "center": (cx, cy), "inside": False, "cm2": None})
        return out

    def _items(self, hsv, bins, sheet_mask):
        H, W = sheet_mask.shape
        inner = cv2.erode(sheet_mask, np.ones((9, 9), np.uint8))
        v = hsv[:, :, 2]
        dark = (inner > 0) & (v < SHEET_V)
        sv = np.median(v[dark]) if np.any(dark) else 50
        ss = np.median(hsv[:, :, 1][dark]) if np.any(dark) else 60
        # an item is clearly brighter than the sheet OR clearly more colourful (a teal or blue box
        # is only a little brighter than a black sheet, but far more saturated)
        vi, si = v.astype(int), hsv[:, :, 1].astype(int)
        obj = (((vi > sv + ITEM_DV) | ((si > ss + ITEM_DS) & (vi > sv + 20))) & (inner > 0)).astype(np.uint8) * 255
        obj = cv2.bitwise_and(obj, self.valid)
        obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        blobs = []
        cs, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            if not (SD.MIN_OBJ_FRAC * H * W <= a <= SD.MAX_OBJ_FRAC * H * W):
                continue
            x, y, w, h = cv2.boundingRect(c)
            if a / float(w * h) < 0.5 or not (0.2 <= w / float(h) <= 5):
                continue
            m = np.zeros_like(obj)
            cv2.drawContours(m, [c], -1, 255, -1)
            blobs.append({"box": (x, y, w, h), "area": a, "contour": c, "hist": SD.look_hist(bins, m),
                          "mask": m, "center": (x + w / 2.0, y + h / 2.0)})
        return blobs

    def __call__(self, frame_bgr, adapt=True, hint_centers=None, pose=None):
        self.n += 1
        self.pose = pose
        if self.gains is None or (adapt and self.n % WB_EVERY == 0):     # light changes slowly
            g = SD.wb_gains(frame_bgr)
            self.gains = g if self.gains is None else 0.6 * self.gains + 0.4 * g
        hsv = cv2.cvtColor(cv2.GaussianBlur(SD.white_balance(frame_bgr, self.gains), (5, 5), 0), cv2.COLOR_BGR2HSV)
        if self.valid is None or self.valid.shape != hsv.shape[:2] or self.n % LENS_EVERY == 0:
            self.valid = lens_mask(hsv[:, :, 2])                    # the fisheye border does not move
        bins = SD.look_bins(hsv, 170)                     # grey levels for items on a dark sheet
        H, W = hsv.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.locked:
            if self.world is not None and self.world.W is not None and pose is not None:
                area = self.world.mask(pose, (H, W))
            elif self.lock.locked:
                sheet_now = self.area_mask if self.area_mask is not None else np.zeros((H, W), np.uint8)
                self.lock.track(gray, self._moving_mask((H, W)))
                area = self.lock.mask((H, W)) if self.lock.locked else sheet_now
                # head tracking available: keep collecting clean views of the sheet and switch
                # to the 3D lock as soon as the head has moved enough to measure the desk height
                if pose is not None and self.world is not None and self.n % 3 == 0:
                    hints = (hint_centers if hint_centers is not None and len(hint_centers) >= 2
                             else [tuple(self.lock.centre)])   # the items' positions seed the sheet
                    sh2, q2, qual2, cen2 = self._find(hsv, frame_bgr, hints)
                    if sh2 is not None and qual2 >= self.LOCK_Q3D:
                        if self.sheet_world is None:
                            self.sheet_world = SheetWorld(self.world)
                        self.sheet_world.add(q2, pose, cen2)
                        if self.sheet_world.try_size_fix(q2, pose, self.sheet_m) or self.sheet_world.try_fix():
                            print("\nSheet LOCKED in 3D (desk at %.2f m below the eyes%s)" % (pose[2, 3] - self.world.z,
                                  ", from the sheet's size" if getattr(self.sheet_world, "by_size", False) else ""))
                            area = self.world.mask(pose, (H, W))
            else:
                area = self.area_mask
            sheet = cv2.erode(area, np.ones((11, 11), np.uint8))
            self.loop_found = True
        else:
            sheet, quad, self.quality, cen = self._find(hsv, frame_bgr, hint_centers)
            self.loop_found = sheet is not None
            if sheet is None:
                self.area_mask = None
                # still offer the bright shapes, so the wearer can pick the items by looking
                self.candidates = []
                if self.FRAME:
                    return [], None, bins
                for c in bright_items(hsv, self.valid):
                    x, y, w, h = cv2.boundingRect(c)
                    m = np.zeros((H, W), np.uint8)
                    cv2.drawContours(m, [c], -1, 255, -1)
                    ring = cv2.subtract(cv2.dilate(m, np.ones((21, 21), np.uint8)), cv2.dilate(m, np.ones((7, 7), np.uint8)))
                    rv = hsv[:, :, 2][ring > 0]
                    if len(rv) == 0 or np.median(rv) > 80:
                        continue                  # not lying on the dark sheet (phone in hand, desk ...)
                    self.candidates.append({"box": (x, y, w, h), "area": cv2.contourArea(c), "contour": c,
                                            "center": (x + w / 2.0, y + h / 2.0), "inside": True,
                                            "hist": SD.look_hist(bins, m)})
                return [], None, bins
            steady = self.prev_quad is not None and np.abs(quad - self.prev_quad).max() < 0.06 * W
            self.prev_quad = quad
            self.steady = self.steady + 1 if steady else 0
            self.candidate = (sheet, quad)
            area = sheet
            if pose is not None and self.world is not None:
                if self.sheet_world is None:
                    self.sheet_world = SheetWorld(self.world)
                self.sheet_world.add(quad, pose, cen)

        blobs = self._items(hsv, bins, sheet)
        for b in blobs:
            b["inside"] = True                            # items are found on the sheet only
            b.pop("mask", None)
            b["cm2"] = None
            b["desk"] = None                              # centre on the desk (metres), with the 3D lock
            if self.world is not None and self.world.W is not None and pose is not None:
                try:
                    o_, r_ = self.world._ray(b["center"], pose)
                    if np.isfinite(r_).all() and r_[2] < -1e-3:
                        P = self.world._hit(o_, r_, self.world.z)
                        b["desk"] = (float(P[0]), float(P[1]))
                    x, y, w, h = b["box"]                 # the shape's extent on the desk
                    Q = []
                    for c in ((x, y), (x + w, y), (x + w, y + h), (x, y + h)):
                        o_, r_ = self.world._ray(c, pose)
                        if np.isfinite(r_).all() and r_[2] < -1e-3:
                            Q.append(self.world._hit(o_, r_, self.world.z)[:2])
                    if len(Q) == 4:
                        Q = np.array(Q)
                        b["desk_box"] = (float(Q[:, 0].min()), float(Q[:, 1].min()),
                                         float(Q[:, 0].max()), float(Q[:, 1].max()))
                except Exception:
                    pass
            if self.want_cm2 and self.locked and self.world is not None and self.world.W is not None and pose is not None:
                try:
                    b["cm2"] = self.world.contour_cm2(b["contour"], pose)
                except Exception:
                    pass

        if self.locked and self.look_outside and area is not None:
            blobs += self._outside_items(hsv, bins, area, blobs)

        if not self.locked and self.quality >= self.LOCK_Q and \
                (self.confirmed or (self.auto_lock and self.steady >= STEADY_FRAMES)):
            self._do_lock(gray, blobs)
        self.area_mask = area
        self.last_blobs = blobs
        return blobs, area, bins

    def _do_lock(self, gray, blobs):
        sheet, quad = self.candidate
        fixed = False
        if self.sheet_world is not None:
            if self.pose is not None:
                fixed = self.sheet_world.try_size_fix(quad, self.pose, self.sheet_m)
            fixed = fixed or self.sheet_world.try_fix()
        if fixed:
            print("\nSheet LOCKED in 3D (desk at %.2f m below the eyes%s)" % (self.pose[2, 3] - self.world.z,
                  ", from the sheet's size" if getattr(self.sheet_world, "by_size", False) else ""))
            return
        if self.world is not None and self.pose is not None and not getattr(self, "said_follow", False):
            print("\n(Sheet followed in the image until the head has moved ~6 cm; then it is fixed in 3D)")
            self.said_follow = True
        self.last_blobs = blobs
        objm = self._moving_mask(gray.shape)
        ok = self.lock.force_lock(gray, quad, objm, region=self.lock.desk_region(gray.shape, quad, 0.2))
        if not ok:
            # too few features on the dark sheet and its border (dim light): use the whole view,
            # as before - a slightly less steady 2D lock is better than none (final6)
            ok = self.lock.force_lock(gray, quad, objm)
            if ok:
                self.lock.region_scale = None
                print("\n(few features around the sheet - following it with the whole view)")
        if ok:
            self.lock.virtual = True
            self.lock.permanent = True        # never unlock: keep the last known place
            print("\nSheet LOCKED (followed in the image)")


# ---------------------------------------------------------------------------------------------
# Tape frame on the table (Dec 2026): a black band (tape / bin-bag strip) round a rectangle of
# bare table. The frame's OUTER corners give the size lock (23 x 14 in by default); items are
# whatever differs from both the black band and the table colour inside it.

FRAME_M = (0.584, 0.356)     # outer size of the tape frame: 23 x 14 in
TAPE_BLUE_H = (101, 132)     # blue tape: OpenCV hue range (0-180), after white balance
TAPE_BLUE_S = 90             # ... and at least this saturated
FRAME_MIN_BAND = 0.004       # the band's area is at least this share of the view
TABLE_DIST = 24              # an item differs from the table colour by at least this (Lab)
DARK_KNEE = 35               # darker than the table by more than this (~2.4x) is not a shadow


def tape_mask(hsv, valid, colour="blue", smin=None):
    """Pixels of the tape band. Blue tape: blue hue, well saturated. Black tape: dark, grey
    pixels, with a darkness limit that adapts to the light (a dim room makes the table dark
    too). Small gaps (shiny spots, crumpled plastic) are filled in."""
    H, W = hsv.shape[:2]
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    if colour == "blue":
        h = hsv[:, :, 0]
        if smin is None:
            smin = getattr(tape_mask, "blue_s", TAPE_BLUE_S)      # the level the frame was found at
        dark = ((h >= TAPE_BLUE_H[0]) & (h <= TAPE_BLUE_H[1]) & (s >= smin) & (v > 30) &
                (valid > 0)).astype(np.uint8) * 255
    else:
        px = v[valid > 0]
        thr = SHEET_V
        if len(px) > 1000:
            otsu, _ = cv2.threshold(px[::5].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = float(np.clip(otsu, 30, SHEET_V))
        dark = ((v < thr) & (s < SHEET_S) & (valid > 0)).astype(np.uint8) * 255
    if W >= 400:                       # (at half size a thin far tape is only ~2 px wide)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(5, W // 45) | 1
    return cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def find_frame(hsv, valid, colour="blue"):
    """(mask, quad) of the tape frame (outer outline, filled), or (None, None).
    The frame is a dark shape much smaller than its own outline (a ring), with a light inside."""
    H, W = hsv.shape[:2]
    # blue tape through the glasses' camera is often dull (glare on the far side): try strict
    # colour limits first, then looser ones, until the tape forms a clean ring
    # searched at half size (fast); the outline is then scaled back
    hs = cv2.resize(hsv, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    vs = cv2.resize(valid, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    best, best_tw, best_s, best_a = None, 1.0, None, 0
    for smin in ((TAPE_BLUE_S, 65, 50, 40) if colour == "blue" else (None,)):
        dark = tape_mask(hs, vs, colour, smin)
        hull, tw = _frame_ring(dark, H // 2, W // 2, vs)
        if hull is not None and cv2.contourArea(hull) > best_a * 1.02:   # the fullest ring wins
            best, best_tw, best_s, best_a = hull, tw, smin, cv2.contourArea(hull)
    if best is None:
        return None, None
    if colour == "blue":
        tape_mask.blue_s = best_s
    best = (best.astype(np.float32) * 2).astype(np.int32)
    best_tw *= 2
    dark = tape_mask(hsv, valid, colour, best_s)
    return _frame_quad(best, best_tw, dark, valid, H, W)


def _ring_check(m, dark, H, W, inview=None):
    """A tape ring in mask m (a subset of dark)? (hull, hull area, band width) or None."""
    pts = cv2.findNonZero(m)
    a = 0 if pts is None else len(pts)                      # pixels of the band itself
    if a < FRAME_MIN_BAND * H * W:
        return None
    hull = cv2.convexHull(pts)
    ha = cv2.contourArea(hull)
    if ha < MIN_SHEET_FRAC * H * W or ha < 1.8 * a:          # solid dark things are not the frame
        return None
    hm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(hm, [hull], 255)
    core = cv2.erode(hm, np.ones((W // 25 | 1,) * 2, np.uint8))
    if cv2.countNonZero(core) == 0:
        return None
    lit = cv2.countNonZero(cv2.bitwise_and(core, cv2.bitwise_not(dark))) / cv2.countNonZero(core)
    if lit < 0.6:                                           # the inside must be mostly table
        return None
    tw = a / max(1.0, cv2.arcLength(hull, True))            # the band's width in pixels
    # a ring runs (nearly) all along its own outline (window glare, cables, screens do not)
    r = max(2, int(0.6 * tw))
    strip = cv2.subtract(hm, cv2.erode(hm, np.ones((2 * r + 1,) * 2, np.uint8)))
    if inview is not None:            # where the frame runs off the view there is no tape to see
        strip = cv2.bitwise_and(strip, inview)
    if cv2.countNonZero(cv2.bitwise_and(strip, m)) < 0.6 * max(1, cv2.countNonZero(strip)):
        return None
    return hull, ha, tw


def _frame_ring(dark, H, W, valid=None):
    """The largest tape ring in the mask: (hull, band width) or (None, 1). Glare or a tape
    joint can break the ring into pieces: thin pieces are joined while they still make a ring."""
    best = None
    inview = None
    if valid is not None:
        inview = cv2.erode(valid, np.ones((5, 5), np.uint8))
        inview[:3, :] = 0; inview[-3:, :] = 0; inview[:, :3] = 0; inview[:, -3:] = 0
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(dark)
    pieces = []
    for k in range(1, n):
        a = st[k, cv2.CC_STAT_AREA]
        if a < 0.25 * FRAME_MIN_BAND * H * W:
            continue
        m = (lab_cc == k).astype(np.uint8) * 255
        r = _ring_check(m, dark, H, W, inview)
        if r is not None and (best is None or r[1] > best[1]):
            best = r
        x, y, w, h = st[k, :4]
        diag = max(1.0, float(np.hypot(w, h)))
        if a / diag < max(4.0, W / 12.0) and diag / np.sqrt(a) > 3.0:   # long and thin: tape
            pieces.append((a, m))
    if len(pieces) >= 2:
        pieces = sorted(pieces, key=lambda p: -p[0])[:8]
        for seed in range(min(3, len(pieces))):          # grow from each of the largest pieces
            union, got = pieces[seed][1].copy(), None
            for i_, (_a, m) in enumerate(pieces):
                if i_ == seed:
                    continue
                test = cv2.bitwise_or(union, m)
                r = _ring_check(test, dark, H, W, inview)
                if r is not None and (got is None or r[1] > got[1]):
                    union, got = test, r
            if got is not None and (best is None or got[1] > best[1]):
                best = got
    if best is None:
        return None, 1.0
    return best[0], best[2]


def _frame_quad(best, best_tw, dark, valid, H, W):
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [best], 255)
    mask = cv2.bitwise_and(mask, valid)
    cands = []
    peri = cv2.arcLength(best, True)
    for eps in np.linspace(0.01, 0.1, 19):
        q = cv2.approxPolyDP(best, eps * peri, True)
        if len(q) == 4:
            cands.append(order_quad(q))
            break
    pts = [p for p in best.reshape(-1, 2).astype(np.float64)]
    while len(pts) > 4:
        nn = len(pts)
        areas = []
        for i in range(nn):
            a_, b_ = pts[i] - pts[i - 1], pts[(i + 1) % nn] - pts[i - 1]
            areas.append(abs(a_[0] * b_[1] - a_[1] * b_[0]))
        pts.pop(int(np.argmin(areas)))
    cands.append(order_quad(np.array(pts, np.float32)))
    quad, best_iou = None, -1
    for q in cands:
        qm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(qm, [q.astype(np.int32)], 255)
        iou = cv2.countNonZero(cv2.bitwise_and(qm, mask)) / max(1, cv2.countNonZero(cv2.bitwise_or(qm, mask)))
        if iou > best_iou:
            quad, best_iou = q, iou
    # quality: a strip a little in from the outline is tape all the way round (measured along
    # the outline itself: the fisheye lens bends the straight sides)
    qm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(qm, [best], 255)
    r0 = max(2, int(0.2 * best_tw))
    r1 = max(r0 + 2, int(0.75 * best_tw))
    edge = cv2.subtract(cv2.erode(qm, np.ones((2 * r0 + 1,) * 2, np.uint8)),
                        cv2.erode(qm, np.ones((2 * r1 + 1,) * 2, np.uint8)))
    edge = cv2.bitwise_and(edge, valid)
    find_frame.quality = cv2.countNonZero(cv2.bitwise_and(edge, dark)) / max(1, cv2.countNonZero(edge))
    find_frame.quality = min(find_frame.quality, best_iou)
    # frame running off the view (image edge or fisheye border): its corners there are guesses,
    # so never lock on it - ask the wearer to step back instead
    inview = cv2.erode(valid, np.ones((9, 9), np.uint8))
    inview[:4, :] = 0; inview[-4:, :] = 0; inview[:, :4] = 0; inview[:, -4:] = 0
    find_frame.cut = any(inview[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))] == 0
                         for x, y in best.reshape(-1, 2))
    if find_frame.cut:
        find_frame.quality = min(find_frame.quality, 0.5)
    return mask, quad


class FrameDetector(SheetDetector):
    """SheetDetector for a tape frame on the table: same locking (2D, then 3D from the frame's
    known size or from two views), but the frame is found as a dark ring and the items are
    found against the table colour."""

    def __init__(self, tape="blue"):
        super().__init__()
        self.tape = tape
        self.sheet_m = FRAME_M
        self.table = None                 # table colour inside the frame (Lab), learnt as it goes

    FRAME = True
    # a tape frame was already checked to be a ring all along its outline; small gaps (glare,
    # tape joints) are normal, so the share of the outline that is tape may be lower
    LOCK_Q, LOCK_Q3D = 0.65, 0.6

    def _find(self, hsv, frame_bgr, hints):
        find_frame.quality = 0.0
        find_frame.cut = False
        mask, quad = find_frame(hsv, self.valid, self.tape)
        self.cut_off = bool(getattr(find_frame, "cut", False))
        if mask is None:
            return None, None, 0.0, None
        blobs = self._items(hsv, SD.look_bins(hsv, 170), mask)
        big = sorted(blobs, key=lambda b: -b["area"])[:3]
        centres = sorted([b["center"] for b in big]) if len(big) >= 2 else None    # left to right
        return mask, quad, find_frame.quality, centres

    def _items(self, hsv, bins, sheet_mask):
        # found once per frame (the frame search already needed them)
        c_ = getattr(self, "_items_cache", None)
        if c_ is not None and c_[0] == self.n and c_[1] is sheet_mask:
            return c_[2]
        out = self._items_now(hsv, bins, sheet_mask)
        self._items_cache = (self.n, sheet_mask, out)
        return out

    @staticmethod
    def _on_tape(m, tape, border):
        """True if a blob lies in the tape band: mostly near the border, with tape around much
        of it (an item may touch the tape on one side; a shiny spot on the tape has tape on
        two or three sides)."""
        blob = m > 0
        n = np.count_nonzero(blob)
        if n == 0 or np.count_nonzero(blob & border) < 0.6 * n:
            return False
        ring = (cv2.dilate(m, np.ones((11, 11), np.uint8)) > 0) & ~blob
        nr = np.count_nonzero(ring)
        return nr > 0 and np.count_nonzero(ring & tape) > 0.33 * nr

    def _items_now(self, hsv, bins, sheet_mask):
        H, W = sheet_mask.shape
        pts = cv2.findNonZero(sheet_mask)
        if pts is None:
            return []
        # work only on the area's box (fast)
        bx, by, bw, bh = cv2.boundingRect(pts)
        x0, y0, x1, y1 = max(0, bx - 8), max(0, by - 8), min(W, bx + bw + 8), min(H, by + bh + 8)
        hsv_c, area_c, valid_c = hsv[y0:y1, x0:x1], sheet_mask[y0:y1, x0:x1], self.valid[y0:y1, x0:x1]
        h_, w_ = area_c.shape
        inner = cv2.erode(area_c, np.ones((9, 9), np.uint8))
        # colour as log ratios (red/green, blue/green), which do not change when the light gets
        # brighter or dimmer, plus log brightness; scaled so ~24 is a clear difference
        bgr = cv2.cvtColor(hsv_c, cv2.COLOR_HSV2BGR).astype(np.float32) + 8
        lab = np.dstack([40 * np.log(bgr.max(2)), 80 * np.log(bgr[:, :, 2] / bgr[:, :, 1]),
                         80 * np.log(bgr[:, :, 0] / bgr[:, :, 1])]).astype(np.float32)
        tape = tape_mask(hsv_c, valid_c, self.tape) > 0
        dt = cv2.distanceTransform((area_c > 0).astype(np.uint8), cv2.DIST_L2, 5)
        border = dt < 0.3 * max(1.0, float(dt.max()))
        if self.tape == "blue":
            # only near the area's border: a blue or teal ITEM inside must not count as tape
            tape &= border
            # (faint tape too, for telling a shiny spot on the tape from an item)
            tape_weak = (tape_mask(hsv_c, valid_c, "blue", smin=25) > 0) & border
        else:
            tape_weak = tape
        # table colour: the light part of the area, minus last frame's items
        bg = (inner > 0) & ~tape
        prev = np.zeros((H, W), np.uint8)
        for b in getattr(self, "last_blobs", []):
            cv2.drawContours(prev, [b["contour"]], -1, 255, -1)
        prev = prev[y0:y1, x0:x1]
        bg2 = bg & (cv2.dilate(prev, np.ones((15, 15), np.uint8)) == 0)
        px = lab[bg2] if np.count_nonzero(bg2) > 500 else lab[bg]
        if len(px) > 200:
            med = np.median(px[::7], 0)
            self.table = med if self.table is None else 0.8 * self.table + 0.2 * med
        if self.table is None:
            return []
        # the table's colour HERE: light and shadow change its brightness (and a little its
        # colour) across the area, so compare each pixel with the table pixels around it
        # (table = light pixels close to the table's overall colour; items are left out)
        d0 = lab - self.table
        # (brightness counts too, else a white item on a pale table is taken as table and
        # pulls the local table colour towards itself)
        d0L = np.where(d0[:, :, 0] > 0, 1.0, 0.3) * d0[:, :, 0]
        near = (bg & (np.sqrt(d0L ** 2 + d0[:, :, 1] ** 2 + d0[:, :, 2] ** 2) < TABLE_DIST * 1.1)).astype(np.float32)
        sm = (max(1, w_ // 4), max(1, h_ // 4))
        k = (max(3, W // 20) | 1,) * 2
        wsum = cv2.blur(cv2.resize(near, sm, interpolation=cv2.INTER_AREA), k)
        ref = np.zeros_like(lab)
        for ch in range(3):
            num = cv2.blur(cv2.resize(lab[:, :, ch] * near, sm, interpolation=cv2.INTER_AREA), k)
            loc = np.where(wsum > 0.05, num / np.maximum(wsum, 1e-6), self.table[ch])
            ref[:, :, ch] = cv2.resize(loc.astype(np.float32), (w_, h_))
        d = lab - ref
        dL = d[:, :, 0]
        # colour counts most; brightness only a little (lighter more than darker: shadows).
        # Much darker than any shadow (a black phone on a pale table) counts in full beyond that.
        dLw = np.where(dL > 0, 1.3 * dL,
                       np.where(dL > -DARK_KNEE, 0.3 * dL, -0.3 * DARK_KNEE + (dL + DARK_KNEE)))
        dist = np.sqrt(dLw ** 2 + d[:, :, 1] ** 2 + d[:, :, 2] ** 2)
        obj_c = ((dist > TABLE_DIST) & ~tape & (inner > 0)).astype(np.uint8) * 255
        obj = np.zeros((H, W), np.uint8)
        obj[y0:y1, x0:x1] = obj_c
        obj = cv2.bitwise_and(obj, self.valid)
        obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        blobs = []
        for c in cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a = cv2.contourArea(c)
            if not (SD.MIN_OBJ_FRAC * H * W <= a <= SD.MAX_OBJ_FRAC * H * W):
                continue
            c = cv2.convexHull(c)                 # printing / dark labels on a box stay inside it
            x, y, w, h = cv2.boundingRect(c)
            if cv2.contourArea(c) / float(w * h) < 0.5 or not (0.25 <= w / float(h) <= 4):
                continue                          # (a thin strip: a gap or glare in the tape)
            m = np.zeros_like(obj)
            cv2.drawContours(m, [c], -1, 255, -1)
            if self._on_tape(m[y0:y1, x0:x1], tape_weak, border):
                continue                          # a shiny or pale spot ON the tape, not an item
            blobs.append({"box": (x, y, w, h), "area": cv2.contourArea(c), "contour": c,
                          "hist": SD.look_hist(bins, m), "mask": m, "center": (x + w / 2.0, y + h / 2.0)})
        return blobs
