#!/usr/bin/env python3
"""
stack_tracker.py - size-based stacking logic.

At the start, the three objects lie apart inside the working area. They are ranked
by footprint (area seen by the camera): LARGE, MEDIUM, SMALL. Colour is only used to
recognise each object again later, never for the order.

Rule: an item may only be placed on an item with a bigger footprint. Any building
order is fine (e.g. small on medium first, then that pair on large), as long as the
final stack is LARGE (bottom) > MEDIUM > SMALL (top).
"""
import cv2
import numpy as np

NAMES = ["large", "medium", "small"]
HUES = ["red", "orange", "yellow", "yellow-green", "green", "green", "teal", "teal", "blue", "blue", "purple", "pink"]


def colour_name(hist):
    """Plain colour word for a learned look (bins 0-11 hue, 12/13/14 dark/grey/bright)."""
    h = hist.ravel()
    if h[12] + h[13] + h[14] > 0.6:
        return ["black", "grey", "white"][int(np.argmax(h[12:15]))]
    return HUES[int(np.argmax(h[:12]))]

INIT_FRAMES = 10        # 3 objects seen apart this many frames in a row -> learn them
MATCH_MAX = 0.55        # Bhattacharyya distance below this = same object
SIZE_TOL = (0.55, 1.8)  # blob area vs expected object area for a "lone object" match
PLACE_FRAMES = 8        # frames in a row before a placement counts
REMOVE_FRAMES = 5       # frames in a row before a removal counts
OUTSIDE_FRAMES = 12     # frames in a row outside the area before an error
HOVER_FRAMES = 6 
WAIT_LOCK_S = 8.0       # at the start, wait up to this long for the box to lock (sizes in cm)
APART_FRAMES = 3        # all three seen apart this many frames -> nothing is stacked
COMPLETE_FRAMES = 5     # finished stack must be confirmed this many frames
MOVE_TOL = 0.12         # a reference item may move this much (share of frame width) for "camera still"
ALIKE_MAX = 0.3         # looks closer than this cannot be told apart (e.g. all-white items)
OUT_MARGIN = 0.25       # off-sheet items are looked for this far around the sheet (share of width)


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(max(1, min(aw * ah, bw * bh)))


def hist_dist(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)


class Obj:
    def __init__(self, rank, blob):
        self.rank = rank                 # 0 = large, 1 = medium, 2 = small
        self.name = NAMES[rank]
        self.hist = blob["hist"].copy()
        self.area0 = blob["area"]        # footprint at the start
        self.box = blob["box"]
        self.on = None                   # object it sits on (None = table)
        self.seen = True                 # seen on its own this frame
        self.inside = True
        self.last_alone = 0.0            # last time it was seen on its own
        self.was_seen, self.back_t, self.gap = True, -99.0, 0.0
        self.track = []
        self.ref = {}                    # other items' boxes the last time this one was seen


class StackTracker:
    def __init__(self):
        self.ready = False
        self.init_run = 0
        self.objs = []
        self.zoom = 1.0                  # current size / start size (head distance changes)
        self.runs = {}                   # debounce counters
        self.events = []                 # (t, kind, text)
        self.errors = {}                 # active errors shown on screen: key -> text
        self.done = False
        self.prev_areas = None
        self.init_hist = []
        self.memory = {}                 # colour -> rank confirmed in earlier sessions
        self.t_first = None
        self.meet = {}                   # pair of units -> first guess of which one is on top
        self.order = {}                  # pair of units -> (upper, lower), fixed when they meet
        self.use_area = True             # outside-area check (off if items did not start inside the loop)
        self.width = 640

    # ------------------------------------------------------------------ helpers
    def emit(self, t, kind, text):
        self.events.append((t, kind, text))
        print(f"\n[{t:6.1f}s] {kind}: {text}")

    def count(self, key, cond, need):
        self.runs[key] = self.runs.get(key, 0) + 1 if cond else 0
        return self.runs[key] >= need

    def top_of(self, o):
        """Object at the top of the stack that o belongs to."""
        top = o
        changed = True
        while changed:
            changed = False
            for x in self.objs:
                if x.on is top:
                    top, changed = x, True
        return top

    def unit_of(self, o):
        """o and everything stacked on top of it (they move together)."""
        out = []
        for x in self.objs:
            cur = x
            while cur is not None:
                if cur is o:
                    out.append(x)
                    break
                cur = cur.on
        return out

    def bottom_of(self, o):
        while o.on is not None:
            o = o.on
        return o

    def stack_text(self):
        bases = [o for o in self.objs if o.on is None]
        parts = []
        for b in sorted(bases, key=lambda o: o.rank):
            chain, cur = [b.name], b
            while True:
                nxt = [x for x in self.objs if x.on is cur]
                if not nxt:
                    break
                cur = nxt[0]
                chain.append(cur.name)
            parts.append(" > ".join(chain))
        return " | ".join(parts)

    # ------------------------------------------------------------------ main
    def update(self, blobs, t, hand_pts=None, hsv=None):
        """blobs and hsv from stack_detect.Detector; hand_pts = projected hand points (N x 2) or None."""
        self.hsv = hsv
        if hsv is not None:
            self.width = hsv.shape[1]
        # (hand blobs are not dropped: a slightly wrong hand projection could hide a real item;
        #  hands rarely match an item's look and size anyway)

        if self.t_first is None:
            self.t_first = t
        if not self.ready:
            inside = [b for b in blobs if b["inside"]]
            if len(inside) == 3:                       # remember recent views to average the sizes
                self.init_hist.append([(b["center"], b.get("cm2"), b["area"]) for b in inside])
                self.init_hist = self.init_hist[-15:]
            areas = sorted(b["area"] for b in inside)
            steady = (len(inside) == 3 and self.prev_areas is not None and
                      all(abs(a - p) < 0.2 * p for a, p in zip(areas, self.prev_areas)))
            if len(inside) == 3:
                if self.prev_areas is None:
                    steady = False
                self.prev_areas = areas
            # same 3 items with the same sizes; a frame that misses one only sets it back a little
            self.init_run = self.init_run + 1 if steady else max(0, self.init_run - (2 if len(inside) == 3 else 1))
            if self.init_run >= INIT_FRAMES:
                self.use_area = all(b["inside"] for b in inside)
                if not self.use_area:
                    print("\nNote: the items are not all inside the marker box - outside-area check is off")
                metric = all(b.get("cm2") for b in inside)
                if not metric and t - self.t_first < WAIT_LOCK_S:
                    self.init_run = 0                      # give the box a moment to lock (real sizes)
                    return {}
                def avg_size(b):
                    """Median size of this item over the recent views (nearest centre in each)."""
                    vals = []
                    for view in self.init_hist:
                        c, cm2, px = min(view, key=lambda v: np.hypot(v[0][0] - b["center"][0], v[0][1] - b["center"][1]))
                        if np.hypot(c[0] - b["center"][0], c[1] - b["center"][1]) < 25:
                            vals.append(cm2 if metric else px)
                    vals = [v for v in vals if v]
                    return float(np.median(vals)) if vals else (b["cm2"] if metric else b["area"])
                for b in inside:
                    b["size_avg"] = avg_size(b)
                ranked = sorted(inside, key=lambda b: -b["size_avg"])
                self.objs = [Obj(i, b) for i, b in enumerate(ranked)]
                self.ready = True
                for o in self.objs:
                    o.colour = colour_name(o.hist)
                sizes = ", ".join((f"{o.name} {o.colour} {b['size_avg']:.0f} cm2" if metric else
                                   f"{o.name} {o.colour} {int(o.area0)} px") for o, b in zip(self.objs, ranked))
                a = [b["size_avg"] for b in ranked]
                self.close_call = min(a[0] / a[1], a[1] / a[2]) < 1.15        # two sizes within 15%
                self.used_memory = False
                if self.close_call and self.memory and len(set(o.colour for o in self.objs)) == 3:
                    # sizes too close to call: use the order confirmed in an earlier session (by colour)
                    i = 1 if a[1] / a[2] < a[0] / a[1] else 0
                    x, y = self.objs[i], self.objs[i + 1]
                    if x.colour in self.memory and y.colour in self.memory and \
                            self.memory[x.colour] > self.memory[y.colour]:
                        x.hist, y.hist = y.hist, x.hist
                        x.area0, y.area0 = y.area0, x.area0
                        x.box, y.box = y.box, x.box
                        x.colour, y.colour = y.colour, x.colour
                        self.used_memory = True
                    if x.colour in self.memory and y.colour in self.memory:
                        self.close_call = False                # settled by memory
                sizes = ", ".join(f"{o.name} {o.colour}" for o in self.objs) + "  (" + sizes + ")"
                self.emit(t, "START", f"footprints: {sizes}")
            return {}

        self.t = t
        self.hand_pts = hand_pts
        if hand_pts is not None:
            self.hand_hist = [(tt, p) for tt, p in getattr(self, "hand_hist", []) if t - tt < 15.0]
            if len(hand_pts):
                self.hand_data = True                   # hands are really being tracked
                self.hand_hist.append((t, np.asarray(hand_pts)))
        assign = self._match(blobs)
        self._update_relations(blobs, assign, t)
        if hand_pts is not None:
            self._hover_warning(hand_pts, t)
        self._check_done(t)
        return assign

    # ------------------------------------------------------------------ matching
    def _under_hand(self, b, pts):
        x, y, w, h = b["box"]
        inside = ((pts[:, 0] >= x) & (pts[:, 0] <= x + w) & (pts[:, 1] >= y) & (pts[:, 1] <= y + h)).sum()
        return inside >= 6               # most of a hand lies on this blob: it is the hand/arm

    def _match(self, blobs):
        """Give each object the blob that is clearly that object on its own."""
        # every plausible (blob, item) pair gets a cost: look + size + distance from where the
        # item was last seen; then the best combination is chosen (not greedily) - this matters
        # when the items look alike (e.g. all white)
        import itertools
        cost = {}
        W = float(self.width)
        hp = getattr(self, "hand_pts", None)
        hand_box_hits = {}
        if hp is not None and len(hp):
            for bi, b in enumerate(blobs):
                x, y, w, h = b["box"]
                hand_box_hits[bi] = int(((hp[:, 0] >= x) & (hp[:, 0] <= x + w) &
                                         (hp[:, 1] >= y) & (hp[:, 1] <= y + h)).sum())
        for bi, b in enumerate(blobs):
            for o in self.objs:
                d = hist_dist(b["hist"], o.hist)
                r = b["area"] / (o.area0 * self.zoom)
                if not b.get("inside", True) and not (d < 0.4 and 0.7 <= r <= 1.4):
                    continue                     # off the sheet: only a close match to an item counts
                if hand_box_hits.get(bi, 0) >= 6 and not (d < 0.3 and 0.75 <= r <= 1.35):
                    continue                     # mostly hand (skin + whatever it covers): close matches only
                if d < MATCH_MAX and SIZE_TOL[0] <= r <= SIZE_TOL[1]:
                    ox, oy = o.box[0] + o.box[2] / 2.0, o.box[1] + o.box[3] / 2.0
                    move = np.hypot(b["center"][0] - ox, b["center"][1] - oy) / W
                    cost[(bi, o.name)] = d + 1.5 * abs(np.log(r)) + 0.8 * min(move, 0.5)
        names = [o.name for o in self.objs]
        best, best_c = {}, None
        for k in range(min(len(blobs), 3), -1, -1):
            for objs_k in itertools.combinations(names, k):
                for blobs_k in itertools.permutations(range(len(blobs)), k):
                    if all((bi, n) in cost for bi, n in zip(blobs_k, objs_k)):
                        c = sum(cost[(bi, n)] for bi, n in zip(blobs_k, objs_k)) - 1.0 * k   # reward matches
                        if best_c is None or c < best_c:
                            best_c, best = c, dict(zip(objs_k, blobs_k))
        assign = dict(best)
        used = set(assign.values())
        # re-find a lost loose item: one unseen loose item + one leftover item-sized blob inside
        lost = [o for o in self.objs if o.name not in assign and o.on is None
                and not any(x.on is o for x in self.objs)]
        left = [bi for bi, b in enumerate(blobs) if bi not in used and b.get("inside", True)
                and hand_box_hits.get(bi, 0) < 6]
        if len(lost) == 1 and len(left) == 1:
            o, bi = lost[0], left[0]
            r = blobs[bi]["area"] / (o.area0 * self.zoom)
            if SIZE_TOL[0] <= r <= SIZE_TOL[1] and hist_dist(blobs[bi]["hist"], o.hist) < 0.8 \
                    and all(not (blobs[bi]["area"] / (x.area0 * self.zoom) > SIZE_TOL[0] * 0.9 and x.rank < o.rank)
                            for x in self.objs if x.name not in assign and x is not o):
                assign[o.name] = bi
                used.add(bi)
        for o in self.objs:
            o.seen = o.name in assign
            if o.seen and o.on is None and not any(x.on is o for x in self.objs):
                b = blobs[assign[o.name]]
                if hist_dist(b["hist"], o.hist) < 0.4:          # slowly follow lighting changes
                    o.hist = (0.9 * o.hist + 0.1 * b["hist"]).astype(np.float32)
            if o.seen:
                b = blobs[assign[o.name]]
                o.box, o.inside = b["box"], b["inside"] or not self.use_area
                o.desk = b.get("desk")
        for o in self.objs:
            if o.seen:
                o.ref = {x.name: x.box for x in self.objs if x.seen and x is not o}
        # follow head distance: compare lone objects with their start size
        ratios = [blobs[assign[o.name]]["area"] / o.area0 for o in self.objs
                  if o.seen and o.on is None and not any(x.on is o for x in self.objs)]
        if ratios:
            self.zoom = 0.8 * self.zoom + 0.2 * float(np.median(ratios))
        self.unassigned = [b for i, b in enumerate(blobs) if i not in used]
        return assign

    # ------------------------------------------------------------------ events
    def _update_relations(self, blobs, assign, t):
        # 0) all three clearly seen on their own and apart: nothing is stacked
        seen = [o for o in self.objs if o.seen]
        apart = len(seen) == 3 and all(overlap(a.box, b.box) < 0.15
                                       for i, a in enumerate(seen) for b in seen[i + 1:])
        if self.count("apart", apart, APART_FRAMES) and any(o.on is not None for o in self.objs):
            self.runs.clear()
            for o in self.objs:
                o.on = None
            for k in [k for k in self.errors if k[0] == "wrong"]:
                self.errors.pop(k)
            self.emit(t, "RESET", "all three items are apart")
        # look inside every blob for items stacked on each other
        for o in self.objs:                          # recent positions, to see an item being carried
            if o.seen:
                o.track.append((t, o.box[0] + o.box[2] / 2.0, o.box[1] + o.box[3] / 2.0, o.box[2]))
                o.desk_track = getattr(o, "desk_track", []) + [(t, getattr(o, "desk", None))]
            o.track = [p for p in o.track if t - p[0] < 5.0]
            o.desk_track = [p for p in getattr(o, "desk_track", []) if t - p[0] < 8.0]
        for o in self.objs:                          # note when an item comes back after being away
            if o.seen and not o.was_seen:
                o.back_t, o.gap = t, t - o.last_alone
            o.was_seen = o.seen
        stacks = self._analyse(blobs, assign)       # list of (top_unit_bottom, bottom_unit_top)
        for o in self.objs:
            if o.seen:
                o.last_alone = t
        present = self.present | {x.name for _a, _b, mem in stacks for x in mem}

        for pair in list(self.order):
            a_, b_ = [self.objs[[o.name for o in self.objs].index(k)] for k in pair]
            if a_.seen and b_.seen and overlap(a_.box, b_.box) < 0.2:
                del self.order[pair]                 # they are apart again
        for pair in list(self.meet):
            a_, b_ = [self.objs[[o.name for o in self.objs].index(k)] for k in pair]
            if a_.seen and b_.seen and overlap(a_.box, b_.box) < 0.2:
                del self.meet[pair]

        # 1) taken off: an item that sat on something is seen alone away from it,
        #    or it is gone and the item below shows nothing on top for a while
        for o in self.objs:
            if o.on is not None:
                below = o.on
                # apart from the item below - judged against a box that is current: the item below
                # if seen, else the bottom of its stack (look-alike items merge into it). When a
                # pair is carried together the hand hides both, so no stale box is used.
                ref = below if below.seen else self.bottom_of(below)
                alone = o.seen and ref.seen and ref is not o and overlap(o.box, ref.box) < 0.2
                # a hand on both items is picking up the pair (fingers can make them look apart):
                # decide only once the hand has let go (final7: false 'taken off' at the pick-up)
                hand_on_pair = getattr(self, "hand_data", False) and (
                    self._hand_over(o.box, pad=15) or self._hand_over(below.box, pad=15))
                if hand_on_pair and self._hand_over(ref.box, pad=15):
                    alone = False
                with_below = self.where.get(o.name, set()) & self.where.get(below.name, set())
                # "gone from the stack" needs the two looks to be told apart; with look-alike
                # items (e.g. all white) the top item never shows separately - rely on "alone"
                lifted = (not o.seen and not with_below and below.name in self.where
                          and not self._alike(o, below)
                          and not any(x.on is below and x is not o for x in self.objs))
                lifted = lifted and not hand_on_pair   # hidden under the hand is not 'lifted' (final8)
                if self.count(("off", o.name), alone or lifted, REMOVE_FRAMES):
                    self.runs.clear()
                    o.on = None
                    self.errors.pop(("wrong", o.name), None)
                    self.emit(t, "REMOVED", f"{o.name} item taken off the {below.name} item")

        # 2a) placed: one blob shows two stacks; the one that is fully visible is on top
        for mover, target, _m in stacks:
            if mover.on is target:
                continue
            if not self._hand_carried(mover, target):
                continue                                         # no hand took it there
            if getattr(self, "hand_data", False) and self._hand_over(mover.box, pad=5):
                continue                     # hand still on the mover's last spot: wait until it leaves
            if mover.on is not None and mover.on is not target and getattr(self, "hand_data", False) and \
                    not self._hand_at(self.bottom_of(target).box, getattr(mover, "placed_t", -99) + 0.3, self.t):
                continue                     # moved to another stack only if the hand went there since
            key = ("place", mover.name, target.name)
            self.runs[key] = self.runs.get(key, 0) + 2           # evidence counts up fast...
            if self.runs[key] >= 2 * PLACE_FRAMES:
                self._place(mover, target, t, why="stack seen in one shape")
        live = {("place", m.name, tg.name) for m, tg, _ in stacks}
        for k in [k for k in self.runs if k[0] == "place" and k not in live]:
            self.runs[k] = max(0, self.runs[k] - 1)              # ...and fades slowly (flicker-proof)

        # 2b) placed and covering: a loose object now lies where a hidden object was
        for o in self.objs:
            if not o.seen or o.on is not None:
                continue
            for h in self.objs:
                if h is o or h.seen or h.on is not None or self.bottom_of(h) is o:
                    continue
                just_put_down = (self.t - o.back_t < 3.0 and o.gap > 1.0) or self._just_moved(o)
                cover = overlap(o.box, h.box) >= 0.5 and (self._camera_still(o, h) or just_put_down) \
                    and (not getattr(self, "hand_data", False) or self._hand_at(o.box, self.t - 4.0, self.t))
                k = ("cover", o.name, h.name)
                self.runs[k] = self.runs.get(k, 0) + 2 if cover else max(0, self.runs.get(k, 0) - 1)
                if self.runs[k] >= 2 * PLACE_FRAMES:
                    self._place(o, self.top_of(h), t, why="put down over a hidden item")

        # 2c) placed and merged (look-alike items): an item that was carried and then vanished
        #     where another, resting item is now seen, sits on top of that item's stack.
        #     (The bigger item's shape now contains it, so it never shows on its own.)
        for o in self.objs:
            if o.seen or o.on is not None or any(x.on is o for x in self.objs):
                continue
            if not self._carried(o) or self.t - o.last_alone < 0.5:
                continue
            if getattr(self, "hand_data", False) and not self._hand_at(o.box, o.last_alone - 2.0, o.last_alone + 1.0):
                continue                     # with hand tracking: no hand took it there, no carry
            lx, ly = o.box[0] + o.box[2] / 2.0, o.box[1] + o.box[3] / 2.0        # where o was last seen
            reach = 0.6 * max(o.box[2], o.box[3])
            best, best_d = None, None
            for y in self.objs:
                if y is o or not y.seen or not y.inside or self.bottom_of(y) is o:
                    continue
                if not self._alike(o, self.top_of(y)) or self._carried(y, recent=True):
                    continue
                gx, gy, gw, gh = y.box
                dist = np.hypot(max(gx - lx, 0, lx - gx - gw), max(gy - ly, 0, ly - gy - gh))
                if dist <= reach and (best_d is None or dist < best_d):
                    best, best_d = y, dist
            if best is not None and getattr(self, "hand_data", False) and \
                    not self._hand_at(best.box, o.last_alone, self.t):
                best = None                  # the hand never went over the target: not put there
            for y in self.objs:
                k = ("merge", o.name, y.name)
                if y is best and not self._hand_over(y.box):                      # hand has let go
                    self.runs[k] = self.runs.get(k, 0) + 2
                elif k in self.runs:
                    self.runs[k] = max(0, self.runs[k] - 1)
            if best is not None and self.runs.get(("merge", o.name, best.name), 0) >= 2 * PLACE_FRAMES:
                self._place(o, self.top_of(best), t, why="carried and merged (look-alike)")

        # 2d) settled on top, colours unclear (demo6, 2 Dec: white-and-teal pair on a red box with
        #     white edges): a loose unit has been out of sight for a while, its looks show inside
        #     another unit's shape, the hand took it there and has let go, and it is smaller than
        #     that unit's top - so it lies on top (a smaller item cannot hide UNDER a bigger one).
        for o in self.objs:
            if o.on is not None or o.seen or self.t - o.last_alone < 1.5:
                continue
            unit = self.unit_of(o)
            if any(x.seen for x in unit):
                continue
            for y in self.objs:
                if y in unit or y.on is not None:
                    continue
                top = self.top_of(y)
                if not o.area0 < top.area0:
                    continue
                # the shape holding both: y's own shape, or (colours too mixed to match y) a shape
                # where y's looks show as well, about y's size and at y's place
                inside = [bi for bi in self.where.get(o.name, set())
                          if (y.seen and (blobs[bi]["box"] == y.box or overlap(blobs[bi]["box"], y.box) > 0.8))
                          or (not y.seen and bi in self.where.get(y.name, set())
                              and overlap(blobs[bi]["box"], y.box) > 0.5
                              and 0.7 <= blobs[bi]["area"] / max(1.0, y.area0 * self.zoom) <= 1.4)]
                ok = bool(inside) and self._hand_carried(o, y) and \
                    not (getattr(self, "hand_data", False) and self._hand_over(y.box))
                k = ("settled", o.name, y.name)
                self.runs[k] = self.runs.get(k, 0) + 1 if ok else 0
                if self.runs[k] >= 2 * PLACE_FRAMES:
                    self._place(o, top, t, why="settled on top (colours unclear)")
                    break

        # 3) outside the working area
        #    (only once it rests there: not while the hand is still on it)
        for o in self.objs:
            stacked = o.on is not None or any(x.on is o for x in self.objs)
            out = o.seen and not o.inside and not stacked and not self._hand_over(o.box, pad=15)
            if self.count(("out", o.name), out, OUTSIDE_FRAMES) and ("out", o.name) not in self.errors:
                self.errors[("out", o.name)] = f"{o.name} item is outside the working area"
                self.emit(t, "ERROR", self.errors[("out", o.name)])
            if (o.seen and o.inside) or o.on is not None or any(x.on is o for x in self.objs):
                self.errors.pop(("out", o.name), None)

    def _just_moved(self, o):
        """Carried across (moved more than its width in the last 5 s) and now resting."""
        if len(o.track) < 4:
            return False
        t_now, x, y, w = o.track[-1]
        far = max(np.hypot(p[1] - x, p[2] - y) for p in o.track)
        recent = [p for p in o.track if t_now - p[0] < 0.8]
        still = len(recent) >= 2 and max(np.hypot(p[1] - x, p[2] - y) for p in recent) < 0.25 * w
        return far > 0.8 * w and still

    def _alike(self, a, b):
        """The two items cannot be told apart by look (e.g. both white)."""
        return hist_dist(a.hist, b.hist) < ALIKE_MAX

    def _away_from(self, unit, b):
        """How far outside this shape's box the unit's bottom item was last seen on its own
        (0 = inside it), in units of the item's width; None if unknown. An item carried here
        hidden in the hand was last seen elsewhere; the item below was already inside."""
        o = self.bottom_of(unit[0])
        db = b.get("desk_box")
        dt = [p for p in getattr(o, "desk_track", []) if p[1] is not None and self.t - p[0] > 0.3]
        if db is not None and dt:                    # on the desk (3D lock): head movement does not count
            x, y = dt[-1][1]
            dx = max(db[0] - x, 0.0, x - db[2])
            dy = max(db[1] - y, 0.0, y - db[3])
            return float(np.hypot(dx, dy) / 0.06)    # in ~item widths (6 cm)
        tr = [p for p in o.track if self.t - p[0] > 0.3]
        if not tr:
            return None
        _t, x, y, w = tr[-1]
        bx, by, bw, bh = b["box"]
        dx = max(bx - x, 0.0, x - (bx + bw))
        dy = max(by - y, 0.0, y - (by + bh))
        return float(np.hypot(dx, dy) / max(w, 1.0))

    def _travel(self, o, window):
        """How far o moved in the last `window` s: on the desk in ~8 cm units with the 3D lock,
        else in the image in units of its own width (head movement then counts too)."""
        dt = [p[1] for p in getattr(o, "desk_track", []) if p[1] is not None and self.t - p[0] < window]
        if len(dt) >= 2:
            x, y = dt[-1]
            return max(np.hypot(p[0] - x, p[1] - y) for p in dt) / 0.08
        tr = [p for p in o.track if self.t - p[0] < window]
        if len(tr) < 2:
            return 0.0
        x, y, w = tr[-1][1], tr[-1][2], max(tr[-1][3], 1.0)
        return max(np.hypot(p[1] - x, p[2] - y) for p in tr) / w

    def _carried(self, o, recent=False):
        """o moved more than half its width in the last 5 s (or, with recent, in the last 1.5 s).
        Items often merge with their target while still short of it, so the travel seen is short."""
        tr = [p for p in o.track if not recent or self.t - p[0] < 1.5]
        if len(tr) < 3:
            return False
        x, y = tr[-1][1], tr[-1][2]
        size = min(o.box[2], o.box[3])
        return max(np.hypot(p[1] - x, p[2] - y) for p in tr) > 0.5 * size

    def _hand_carried(self, mover, target):
        """With hand tracking: a hand was at the mover when it disappeared and later over the
        target. Without hand tracking: always True (cannot tell)."""
        if not getattr(self, "hand_data", False):
            return True
        # the hand went to the TARGET after the mover was last seen on its own (a resting hand
        # that never reached the target does not place anything - final3). The mover's own old
        # spot is not checked: for a carried pair it is out of date (final8).
        tl = mover.last_alone
        return self._hand_at(self.bottom_of(target).box, tl - 1.0, self.t)

    def _hand_at(self, box, t_from, t_to, pad=25):
        """Some hand point was on/near this box between t_from and t_to (hand history)."""
        x, y, w, h = box
        for tt, pts in getattr(self, "hand_hist", []):
            if t_from <= tt <= t_to and ((pts[:, 0] >= x - pad) & (pts[:, 0] <= x + w + pad) &
                                         (pts[:, 1] >= y - pad) & (pts[:, 1] <= y + h + pad)).any():
                return True
        return False

    def _hand_over(self, box, pad=10):
        pts = getattr(self, "hand_pts", None)
        if pts is None or not len(pts):
            return False
        x, y, w, h = box
        return bool(((pts[:, 0] >= x - pad) & (pts[:, 0] <= x + w + pad) &
                     (pts[:, 1] >= y - pad) & (pts[:, 1] <= y + h + pad)).any())

    def _camera_still(self, *movers):
        """True if some other item is visible close to where it was last at rest,
        so remembered positions are still valid (the head has not moved much)."""
        hidden = movers[-1]
        for r in self.objs:
            if r in movers or not r.seen or r.name not in hidden.ref:
                continue
            old = hidden.ref[r.name]
            dx = abs(r.box[0] - old[0]) + abs(r.box[1] - old[1])
            if dx < MOVE_TOL * self.width:
                return True
        return False

    def _ratio(self, cond, m, area0):
        """Largest connected patch where cond holds inside mask m, as a share of area0."""
        like = (cond & (m > 0)).astype(np.uint8) * 255
        like = cv2.morphologyEx(like, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        like = cv2.morphologyEx(like, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(like)
        a = st[1:, cv2.CC_STAT_AREA].max() if n > 1 else 0
        return a / (area0 * self.zoom)

    def _analyse(self, blobs, assign):
        """Find blobs that hold two stacks (units) of items. For each such blob return
        (bottom item of the upper unit, top item of the lower unit, items in the blob).
        The upper unit is the one whose look is (almost) completely visible; the lower
        unit is partly covered."""
        out = []
        self.present = set()
        self.where = {}                  # item -> blobs it shows in
        if self.hsv is None:
            return out
        owner = {bi: name for name, bi in assign.items()}
        seen_alone = {o.name for o in self.objs if o.seen}
        for bi, b in enumerate(blobs):
            own = next((x for x in self.objs if x.name == owner.get(bi)), None)
            if not b.get("inside", True):            # off the sheet: no stacking there
                if own is not None:
                    self.present.add(own.name)
                    self.where.setdefault(own.name, set()).add(bi)
                continue
            cands = [o for o in self.objs if o.name not in seen_alone or o is own]
            m = np.zeros(self.hsv.shape[:2], np.uint8)
            cv2.drawContours(m, [b["contour"]], -1, 255, -1)
            # which items show in this blob (each item against all others)
            if len(cands) >= 2:
                pr = {o.name: (o.hist.ravel() * 255)[self.hsv] for o in cands}
                for o in cands:
                    other = np.max([p for k, p in pr.items() if k != o.name], axis=0)
                    if self._ratio(pr[o.name] > 1.5 * other + 2, m, o.area0) >= 0.12:
                        self.present.add(o.name)
                        self.where.setdefault(o.name, set()).add(bi)
            elif own is not None:
                self.present.add(own.name)
            if own is not None:
                self.where.setdefault(own.name, set()).add(bi)
            units = {}
            for o in cands:
                if all((x in cands) for x in self.unit_of(self.bottom_of(o))):
                    units.setdefault(self.bottom_of(o).name, []).append(o)
                elif o.on is not None and not any(x.on is o for x in self.objs):
                    # the top item of another stack, which is still seen there: it may have been
                    # moved straight onto this item (final9: small from large onto medium)
                    units[o.name] = [o]
            if len(units) < 2:
                continue
            probs = {k: np.max([(x.hist.ravel() * 255)[self.hsv] for x in v], axis=0)
                     for k, v in units.items()}
            ratio = {}
            for k, v in units.items():
                other = np.max([p for kk, p in probs.items() if kk != k], axis=0)
                ratio[k] = self._ratio(probs[k] > 1.5 * other + 2, m, sum(x.area0 for x in v))
            ks = sorted(ratio, key=lambda k: -ratio[k])[:2]
            # Which unit is on top? Compare what is visible with the two possibilities:
            # "A on B" means A fully visible and B covered by about A's size, and vice versa.
            size = {k: sum(x.area0 for x in units[k]) for k in ks}
            a_, b_ = ks
            exp_ab = (1.0, max(0.0, 1 - size[a_] / size[b_]))      # a on b: (ratio a, ratio b)
            exp_ba = (max(0.0, 1 - size[b_] / size[a_]), 1.0)      # b on a
            got = (min(ratio[a_], 1.0), min(ratio[b_], 1.0))
            err_ab = abs(got[0] - exp_ab[0]) + abs(got[1] - exp_ab[1])
            err_ba = abs(got[0] - exp_ba[0]) + abs(got[1] - exp_ba[1])
            # the unit that went missing first was picked up and put down: it is on top
            # (if both vanished together, e.g. looking away, use the picture)
            last = {k: max(x.last_alone for x in units[k]) for k in ks}
            pair = frozenset(ks)
            # strongest evidence: exactly one of the two was carried (moved across the sheet) -
            # it is the one put on top. (The picture can mislead: a white label on the big item
            # looks like a white small item.)
            # strongest evidence: which unit ARRIVED here. Its last known position (before it
            # vanished into this shape) is away from the shape; the unit below was already here.
            # Measured on the desk with the 3D lock (head movement does not count), else in the image.
            far = {k: self._away_from(units[k], b) or 0.0 for k in ks}
            trav = {k: self._travel(self.bottom_of(units[k][0]), 2.5) for k in ks}
            # the unit that was ALREADY HERE (last seen inside this shape, not moving) is the
            # bottom one; if exactly one of the two was here, the other one came and is on top
            on_desk = b.get("desk_box") is not None
            if on_desk:
                here = {k: far[k] < 0.3 and trav[k] < 0.3 for k in ks}
                by_carry = here[a_] != here[b_]
                car = {k: not here[k] for k in ks}
            else:                                    # no 3D lock: earlier image rule (moved = carried)
                car = {k: any(self._carried(x) for x in units[k]) for k in ks}
                by_carry = car[a_] != car[b_]
            self.meet_t = getattr(self, "meet_t", {})
            if on_desk:
                for p_ in [p_ for p_, tt in self.meet_t.items() if self.t - tt > 1.0]:
                    self.meet.pop(p_, None)         # not in contact for a while: judge afresh
                    self.meet_t.pop(p_, None)
            self.meet_t[frozenset(ks)] = self.t
            if pair in self.order:                   # decided when they first came together
                top, bot = self.order[pair]
            else:
                if pair not in self.meet or (on_desk and self.meet[pair] is None):
                                                     # judged when the two come together; an undecided
                                                     # first contact is re-checked on later frames
                    if by_carry:
                        self.meet[pair] = [a_, b_] if car[a_] else [b_, a_]
                    else:
                        self.meet[pair] = (sorted(ks, key=lambda k: last[k])
                                           if abs(last[a_] - last[b_]) > 1.0 else None)
                    self.meet_carry = getattr(self, "meet_carry", {})
                    self.meet_carry[pair] = by_carry
                guess = self.meet[pair]
                if guess is not None:                # one was clearly in the hand: it is on top
                    top, bot = guess
                elif abs(err_ab - err_ba) < 0.3:     # picture unclear: smaller on bigger is usual
                    top, bot = sorted(ks, key=lambda k: size[k])
                else:
                    top, bot = (a_, b_) if err_ab <= err_ba else (b_, a_)
            # side by side (touching) instead of stacked: both fully visible, blob as big as both
            err_side = abs(got[0] - 1) + abs(got[1] - 1)                 # touching, both fully visible
            side_by_side = err_side < min(err_ab, err_ba) and min(got) >= 0.75
            carried_top = getattr(self, "meet_carry", {}).get(pair, False) and pair not in self.order
            if size[top] > size[bot] and carried_top:
                # the big item was carried onto the smaller one and may hide it completely - the
                # shape is then about the big item's size (not two items side by side)
                plausible = ratio[top] >= 0.5 and b["area"] <= 1.35 * size[top] * self.zoom
            elif size[top] > size[bot]:    # bigger on smaller: the smaller one must stick out
                plausible = b["area"] >= 1.1 * size[top] * self.zoom and ratio[bot] >= 0.15 and ratio[top] >= 0.5
            else:                          # smaller on bigger: top fully visible, bottom clearly visible
                plausible = ratio[top] >= 0.4 and ratio[bot] >= max(0.08, 0.5 * (1 - size[top] / size[bot]))
            if on_desk and far[bot] > 0.5:
                plausible = False            # the lower item was never here (e.g. hidden by the hand elsewhere)
            if not side_by_side and plausible:
                upper = self.objs[[o.name for o in self.objs].index(top)]
                lower = self.objs[[o.name for o in self.objs].index(bot)]
                if own is not None:                      # this blob is a stack, not the item alone
                    own.seen = False
                if getattr(self, "debug", False):
                    print(f"DBG t={self.t:.1f} pair {ks} top={top} far={ {k: round(far[k],2) for k in ks} } "
                          f"trav={ {k: round(trav[k],2) for k in ks} } by_carry={by_carry} meet={self.meet.get(pair)} "
                          f"ratio={ {k: round(ratio[k],2) for k in ks} } own={own.name if own else None}")
                out.append((upper, self.top_of(lower), units[top] + units[bot]))
        return out

    def _hidden_object_at(self, b):
        """Object that is not seen alone and whose last position is under this blob."""
        best, best_ov = None, 0.3
        for o in self.objs:
            if o.seen:
                continue
            ov = overlap(o.box, b["box"])
            if ov > best_ov and o.on is None:
                best, best_ov = o, ov
        return best

    def _best_hidden_match(self, b, exclude):
        best, best_d = None, MATCH_MAX
        for o in self.objs:
            if o.seen or self.bottom_of(o) is exclude:
                continue
            d = hist_dist(b["hist"], o.hist)
            if d < best_d:
                best, best_d = o, d
        return best

    def _place(self, mover, target, t, why=""):
        self.last_why = why
        if why:
            print(f"\n[{t:6.1f}s] (placement rule: {why})")
        self.runs.clear()
        if mover.on is not None and mover.on is not target and self.bottom_of(target) is not mover:
            old = mover.on                       # moved straight from one item onto another
            mover.on = None
            self.errors.pop(("wrong", mover.name), None)
            self.emit(t, "REMOVED", f"{mover.name} item taken off the {old.name} item")
        self.order[frozenset((self.bottom_of(mover).name, self.bottom_of(target).name))] = \
            (self.bottom_of(mover).name, self.bottom_of(target).name)
        mover.on = target
        mover.placed_t = t
        for x in self.objs:                     # items now under the mover share its place
            if not x.seen and self.bottom_of(x) is self.bottom_of(target) and x is not mover:
                x.box = mover.box
        if mover.rank == target.rank + 1:        # only directly on the next bigger item
            self.errors.pop(("wrong", mover.name), None)
            self.emit(t, "OK", f"{mover.name} item placed on the {target.name} item")
        else:
            if mover.rank < target.rank:
                msg = f"{mover.name} item is bigger than the {target.name} item - take it off"
            else:
                need = NAMES[mover.rank - 1]
                msg = f"{mover.name} item must go on the {need} item, not the {target.name} item - take it off"
            self.errors[("wrong", mover.name)] = msg
            self.emit(t, "ERROR", msg)

    def _hover_warning(self, hand_pts, t):
        """An item is in the hand and the hand is over a smaller item: warn before it lands."""
        held = [o for o in self.objs if not o.seen and o.on is None
                and not any(x.on is o for x in self.objs) and t - o.last_alone > 1.0]
        if len(held) != 1 or not len(hand_pts):          # exactly one item clearly in the hand
            return
        palm = hand_pts.mean(axis=0)
        mover = max(held, key=lambda o: o.area0)      # biggest unseen loose item is the one in hand
        for o in self.objs:
            if o is mover or not o.seen:
                continue
            target = self.top_of(o)
            x, y, w, h = o.box
            over = x - w * 0.3 <= palm[0] <= x + w * 1.3 and y - h <= palm[1] <= y + h * 1.2
            key = ("hover", mover.name, target.name)
            if self.count(key, over and mover.rank != target.rank + 1, HOVER_FRAMES):
                if key not in self.errors:
                    self.errors[key] = (f"stop - the {mover.name} item is bigger than the {target.name} item"
                                        if mover.rank < target.rank else
                                        f"stop - the {mover.name} item goes on the {NAMES[mover.rank - 1]} item")
                    self.emit(t, "WARNING", self.errors[key])
            elif not over:
                self.errors.pop(key, None)

    def swap(self, t):
        """User says two items are ranked the wrong way: swap the two closest in size."""
        if not self.ready:
            return
        L, M, S = self.objs
        i = 1 if (M.area0 / S.area0) < (L.area0 / M.area0) else 0     # medium/small or large/medium
        a, b = self.objs[i], self.objs[i + 1]
        a.hist, b.hist = b.hist, a.hist
        a.area0, b.area0 = b.area0, a.area0
        a.box, b.box = b.box, a.box
        a.colour, b.colour = b.colour, a.colour
        for o in self.objs:
            o.on = None
        self.errors.clear()
        self.runs.clear()
        self.memory = {o.colour: o.rank for o in self.objs}         # the user confirmed this order
        self.emit(t, "SWAPPED", f"now {a.name} = {a.colour} item, {b.name} = {b.colour} item")

    def _check_done(self, t):
        L, M, S = self.objs
        ok = M.on is L and S.on is M and L.on is None
        confirmed = self.count("complete", ok and not M.seen and not S.seen, COMPLETE_FRAMES)
        if confirmed and not self.done:
            self.done = True
            self.memory = {o.colour: o.rank for o in self.objs}     # this order is confirmed
            self.emit(t, "STACK COMPLETE", "large > medium > small")
        elif not ok and self.done:
            self.done = False
