#!/usr/bin/env python3
"""
task_tracker.py - step 2: follow the stacking task in an Aria Gen 2 recording.

Uses the detector in detect_objects.py (keep both files in the same folder) and adds
memory, so the task can be followed when objects are hidden by a hand or by the stack.
Prints timed events and saves an annotated video.

Correct order:  green notebook (bottom) -> white carton -> teal small box (top)

Events:
  WRONG BLOCK PICKED UP   a block that is not next in the order is lifted
  WRONG BLOCK PLACED      a block lands on the stack out of order
  REMOVED                 a block is taken back off the stack
  OK                      the right block lands on the stack
  STACK COMPLETE          all three stacked in the right order
  STACK WRONG ORDER       all three stacked, but not in the right order

Usage:
  python task_tracker.py <recording.vrs> [-o out.mp4] [--show]
  python task_tracker.py <video.mp4>      (a plain exported video also works)
"""
import argparse
import os

import cv2
import numpy as np

import detect_objects as D

BASE, MID, TOP = "green notebook", "white carton", "teal small box"
ORDER = [BASE, MID, TOP]
SHORT = {BASE: "notebook", MID: "carton", TOP: "small box"}

INIT_FRAMES = 5         # all 3 seen this many frames in a row -> learn the layout
SIZE_OK = (0.5, 2.0)    # a detection must be within this factor of the object's usual size
LIFT_DIST = 1.0         # moved this far relative to another object (in that object's sizes)
LIFT_FRAMES = 4         # frames in a row before a lift counts
PLACE_OVERLAP = 0.5     # share of the smaller box overlapping the top of the stack
PLACE_FRAMES = 8        # frames in a row on the stack before a placement counts
REMOVE_FRAMES = 10      # frames in a row off the stack before a removal counts
STACK_MEMORY = 3.0      # seconds a hidden stack top is still trusted for its position
BANNER_SECONDS = 3.0


def center(b):
    x, y, w, h = b[:4]
    return np.array([x + w / 2.0, y + h / 2.0])


def overlap_frac(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(max(1, min(aw * ah, bw * bh)))


class Tracker:
    def __init__(self):
        self.ready = False
        self.init_run = 0
        self.size = {}            # smoothed area of each object
        self.last = {}            # last accepted box of each object
        self.last_t = {}          # time it was last seen
        self.stack = [BASE]
        self.wrong = []           # blocks placed out of order (still on the stack)
        self.refs = {}            # (n, m) -> offset of n from m and m's size, from the last snapshot
        self.need_snapshot = True
        self.lifted = {MID: False, TOP: False}
        self.lift_run = {MID: 0, TOP: 0}
        self.still_run = {MID: 0, TOP: 0}
        self.place_run = {MID: 0, TOP: 0}
        self.off_run = {MID: 0, TOP: 0}
        self.warned = {MID: False, TOP: False}
        self.events = []
        self.done = False
        self.raw_base = None
        self.base_aspect = 0.75

    # ---------------------------------------------------------------- helpers
    def expected(self):
        n = len(self.stack) - len(self.wrong)
        return ORDER[n] if n < 3 and not self.wrong else None

    def emit(self, t, kind, text):
        self.events.append((t, kind, text))
        print(f"\n[{t:6.1f}s] {kind}: {text}")

    def accept(self, found, t):
        """Keep detections whose size fits the object's history (drops a white sleeve etc.)."""
        out = {}
        for n, box in found.items():
            if n == BASE and self.stack != [BASE]:
                continue                     # notebook is covered: its detections are scraps
            ratio = box[4] / self.size[n]
            if SIZE_OK[0] <= ratio <= SIZE_OK[1]:
                out[n] = box
                self.size[n] = 0.85 * self.size[n] + 0.15 * box[4]
                self.last[n], self.last_t[n] = box, t
        return out

    def fixed_objects(self):
        """Objects that should not be moving right now: the stack top and blocks not lifted."""
        objs = [self.stack[-1]]
        objs += [n for n in (MID, TOP) if n not in self.stack and not self.lifted[n]]
        return objs

    def snapshot(self, seen):
        """Remember where the visible objects are relative to each other (head motion cancels out)."""
        objs = [n for n in seen if not self.lifted.get(n)]
        if len(objs) < 2:
            return False
        self.refs = {}
        for n in objs:
            for m in objs:
                if m != n:
                    self.refs[(n, m)] = (center(seen[n]) - center(seen[m]), np.sqrt(seen[m][4]),
                                         seen[n][2:4])
        return True

    def predict(self, n, seen):
        """Where hidden object n should be now, from a visible object that has not moved."""
        for (a, m), (off0, s0, wh0) in self.refs.items():
            if a != n or m not in seen or self.lifted.get(m):
                continue
            k = np.sqrt(seen[m][4]) / s0
            c = center(seen[m]) + off0 * k
            w, h = wh0[0] * k, wh0[1] * k
            return (int(c[0] - w / 2), int(c[1] - h / 2), int(w), int(h), w * h)
        return None

    def moved(self, n, seen):
        """How far n moved relative to the fixed objects seen now (in their sizes)."""
        best = None
        for (a, m), (off0, s0, _wh) in self.refs.items():
            if a != n or m not in seen or self.lifted.get(m):
                continue
            s = np.sqrt(seen[m][4])
            off = (center(seen[n]) - center(seen[m])) * (s0 / s)     # undo zoom
            d = np.linalg.norm(off - off0) / s0
            best = d if best is None else min(best, d)
        return best

    def stack_box(self, seen, t):
        """Best guess of where the top of the stack is in this frame."""
        top = self.stack[-1]
        if top in seen:
            return seen[top]
        if self.raw_base is not None and len(self.stack) == 1:
            return self.raw_base[:4] + (self.raw_base[4],)   # notebook alone, partly covered by a hand
        if self.raw_base is not None:
            # Whatever is stacked sits on the notebook. Its visible part is only a strip,
            # so stretch it to the notebook's full height (up or down) to cover the stack.
            x, y, w, h, _ = self.raw_base
            full_h = int(w * self.base_aspect)
            y0, y1 = min(y, y + h - full_h), max(y + h, y + full_h)
            return (x, y0, w, y1 - y0, w * (y1 - y0))
        stacked = set(self.stack)
        for (a, m), _ in self.refs.items():
            if a == top and m in stacked and m in seen:
                return self.predict(top, {m: seen[m]})
        if top in self.last_t and t - self.last_t[top] <= STACK_MEMORY:
            return self.last[top]
        return None

    # ----------------------------------------------------------------- update
    def update(self, found, t):
        if not self.ready:
            self.init_run = self.init_run + 1 if len(found) == 3 else 0
            for n, b in found.items():
                self.size[n] = b[4] if n not in self.size else 0.7 * self.size[n] + 0.3 * b[4]
                self.last[n], self.last_t[n] = b, t
            if self.init_run >= INIT_FRAMES:
                self.ready = True
                self.base_aspect = found[BASE][3] / float(found[BASE][2])
                self.snapshot(found)
                self.need_snapshot = False
                self.emit(t, "START", f"layout learned - put the {SHORT[MID]} on the {SHORT[BASE]} first")
            return found

        self.raw_base = found.get(BASE) if found.get(BASE) and found[BASE][4] >= 0.15 * self.size[BASE] else None
        seen = self.accept(found, t)
        if self.done:
            return seen
        if self.need_snapshot and self.snapshot(seen):
            self.need_snapshot = False

        top_box = self.stack_box(seen, t)

        # --- blocks not on the stack: lifted? placed? ---------------------------
        for n in (MID, TOP):
            if n in self.stack:
                continue
            if n not in seen:
                self.lift_run[n] = self.place_run[n] = 0
                continue
            box = seen[n]

            d = self.moved(n, seen)
            if d is not None and d > LIFT_DIST:
                self.lift_run[n] += 1
                self.still_run[n] = 0
            elif d is not None:
                self.lift_run[n] = 0
                self.still_run[n] += 1
                if self.lifted[n] and self.still_run[n] >= 20:       # put back where it was
                    self.lifted[n] = self.warned[n] = False
            if self.lift_run[n] >= LIFT_FRAMES and not self.lifted[n]:
                self.lifted[n] = True
                exp = self.expected()
                if exp is not None and n != exp and not self.warned[n]:
                    self.warned[n] = True
                    self.emit(t, "WRONG BLOCK PICKED UP",
                              f"{SHORT[n]} picked up - the {SHORT[exp]} goes next")

            on = top_box is not None and overlap_frac(box, top_box) >= PLACE_OVERLAP
            self.place_run[n] = self.place_run[n] + 1 if on else 0
            if self.place_run[n] >= PLACE_FRAMES:
                self.place(n, t)
                top_box = self.stack_box(seen, t)

        # --- blocks on the stack: taken back off? ----------------------------------
        if len(self.stack) > 1:
            n = self.stack[-1]
            below = self.stack[-2]
            below_box = seen.get(below) or (self.last.get(below) if t - self.last_t.get(below, -99) <= STACK_MEMORY else None)
            if n in seen and below_box is not None and overlap_frac(seen[n], below_box) < 0.2:
                self.off_run[n] += 1
            else:
                self.off_run[n] = 0
            if self.off_run[n] >= REMOVE_FRAMES:
                self.stack.pop()
                if n in self.wrong:
                    self.wrong.remove(n)
                self.lifted[n] = True
                self.off_run[n] = 0
                self.need_snapshot = True
                self.emit(t, "REMOVED", f"{SHORT[n]} taken off the stack")
        return seen

    def place(self, n, t):
        exp = self.expected()
        on = SHORT[self.stack[-1]]
        self.stack.append(n)
        self.lifted[n] = False
        self.place_run[n] = 0
        self.need_snapshot = True
        if n == exp:
            self.emit(t, "OK", f"{SHORT[n]} placed on the {on}")
        else:
            self.wrong.append(n)
            if exp:
                msg = f"{SHORT[n]} placed on the {on} - should be the {SHORT[exp]}"
            else:
                msg = f"{SHORT[n]} placed on the {on} - the stack was already in the wrong order"
            self.emit(t, "WRONG BLOCK PLACED", msg)
        if len(self.stack) == 3:
            self.done = True
            if not self.wrong:
                self.emit(t, "STACK COMPLETE", "notebook > carton > small box")
            else:
                self.emit(t, "STACK WRONG ORDER", "stacked as " + " > ".join(SHORT[x] for x in self.stack))


COLOURS = {"WRONG BLOCK PICKED UP": (0, 140, 255), "WRONG BLOCK PLACED": (0, 0, 255),
           "STACK WRONG ORDER": (0, 0, 255), "REMOVED": (0, 200, 255), "OK": (0, 200, 0),
           "STACK COMPLETE": (0, 255, 0)}


def draw(frame, tr, seen, t):
    for name, label, _lo, _hi, col in D.OBJECTS:
        if name in seen:
            x, y, w, h, _ = seen[name]
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
            tag = label + (" (lifted)" if tr.lifted.get(name) else "")
            cv2.putText(frame, tag, (x, max(y - 6, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    nxt = tr.expected()
    info = f"t={t:5.1f}s  stack: " + " > ".join(SHORT[s] for s in tr.stack)
    if tr.ready and nxt:
        info += f"   next: {SHORT[nxt]}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, info, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    recent = [e for e in tr.events if t - e[0] <= BANNER_SECONDS and e[1] != "START"]
    if recent:
        _, kind, text = recent[-1]
        y0 = frame.shape[0] - 50
        cv2.rectangle(frame, (0, y0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame, kind, (10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOURS.get(kind, (255, 255, 255)), 2)
        cv2.putText(frame, text, (10, y0 + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def frames(path):
    """Yield (frame_bgr at WORK_WIDTH, t_sec) from a .vrs recording or a video file."""
    if path.lower().endswith(".vrs"):
        from projectaria_tools.core import data_provider
        p = data_provider.create_vrs_data_provider(path)
        sid, _ = D.find_rgb_stream(p)
        t0 = None
        for i in range(p.get_num_data(sid)):
            img, rec = p.get_image_data_by_index(sid, i)
            t0 = rec.capture_timestamp_ns if t0 is None else t0
            f = D.to_bgr(img.to_numpy_array())
            s = D.WORK_WIDTH / f.shape[1]
            yield cv2.resize(f, (D.WORK_WIDTH, int(f.shape[0] * s))), (rec.capture_timestamp_ns - t0) / 1e9
    else:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or D.OUT_FPS
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            s = D.WORK_WIDTH / f.shape[1]
            yield cv2.resize(f, (D.WORK_WIDTH, int(f.shape[0] * s))), i / fps
            i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("-o", "--output")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    out_path = args.output or os.path.splitext(args.recording)[0] + "_tracked.mp4"

    tr, gains, writer = Tracker(), None, None
    for frame, t in frames(args.recording):
        if gains is None:
            gains = D.wb_gains(frame)
        found, _ = D.detect(frame, gains)
        seen = tr.update(found, t)
        draw(frame, tr, seen, t)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), D.OUT_FPS, (w, h))
        writer.write(frame)
        if args.show:
            cv2.imshow("task", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nSaved {out_path}\n\nSummary:")
    for t, kind, text in tr.events:
        print(f"  {t:6.1f}s  {kind}: {text}")
    if not tr.done:
        print("  (stack not finished by the end of the recording)")


if __name__ == "__main__":
    main()
