"""Working box fixed in the world, using the glasses' head tracking (VIO).

Found once in the RGB image, the box corners are placed on the desk in 3D
(the desk height is chosen so the box measures 76.2 x 50.8 cm). After that the
box is drawn by projecting those 3D corners with the current head pose, so it
stays on the marker line however the head moves - no re-detection, no drift.
"""
import numpy as np
import cv2

BOX_M = (0.762, 0.508)


class WorldBox:
    def __init__(self, rgb_cam):
        self.cam = rgb_cam              # aria_geom.FisheyeCam scaled to the working image size
        self.W = None                   # 4x3 world corners
        self.z = None                   # desk height (world)

    # ---- pixel <-> ray
    def _build_lut(self):
        """Ray direction for every pixel, computed once (vectorised Newton steps)."""
        c = self.cam
        W, H = c.size
        uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        px = np.stack([uu.ravel(), vv.ravel()], 1)
        d = np.stack([(px[:, 0] - c.cx) / c.f, (px[:, 1] - c.cy) / c.f, np.ones(len(px))], 1)
        for _ in range(12):
            p = c.project(d)
            e = px - p
            J = np.zeros((len(px), 2, 2))
            for k in range(2):
                dd = d.copy()
                dd[:, k] += 1e-4
                J[:, :, k] = (c.project(dd) - p) / 1e-4
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            ok = np.isfinite(det) & (np.abs(det) > 1e-9) & np.isfinite(e).all(1)
            inv = np.zeros_like(J)
            inv[ok, 0, 0], inv[ok, 1, 1] = J[ok, 1, 1] / det[ok], J[ok, 0, 0] / det[ok]
            inv[ok, 0, 1], inv[ok, 1, 0] = -J[ok, 0, 1] / det[ok], -J[ok, 1, 0] / det[ok]
            step = np.einsum("nij,nj->ni", inv, np.nan_to_num(e))
            d[:, :2] += np.clip(step, -0.5, 0.5)
        bad = ~(np.abs(c.project(d) - px) < 0.5).all(1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[bad] = np.nan                                   # outside the lens' usable circle
        self.lut = d.reshape(H, W, 3)

    def _unproject(self, px):
        if getattr(self, "lut", None) is None:
            self._build_lut()
        H, W = self.lut.shape[:2]
        x = int(min(max(round(px[0]), 0), W - 1))
        y = int(min(max(round(px[1]), 0), H - 1))
        return self.lut[y, x]

    def _ray(self, px, T):
        dc = self._unproject(px)
        o = T[:3, :3] @ self.cam.t + T[:3, 3]
        return o, T[:3, :3] @ (self.cam.R @ dc)

    @staticmethod
    def _hit(o, r, z):
        return o + (z - o[2]) / r[2] * r

    # ---- lock
    def lock(self, quad_px, T):
        """quad_px: TL,TR,BR,BL pixels of the box in this frame; T: T_world_device."""
        rays = [self._ray(q, T) for q in quad_px]
        if any(not np.isfinite(r).all() for o, r in rays):
            return False
        best = None
        for z in np.linspace(T[2, 3] - 1.2, T[2, 3] - 0.1, 600):
            if any((z - o[2]) / r[2] <= 0 for o, r in rays):
                continue
            Wc = [self._hit(o, r, z) for o, r in rays]
            w = (np.linalg.norm(Wc[1] - Wc[0]) + np.linalg.norm(Wc[2] - Wc[3])) / 2
            h = (np.linalg.norm(Wc[3] - Wc[0]) + np.linalg.norm(Wc[2] - Wc[1])) / 2
            a, b = (w, h) if w >= h else (h, w)
            err = abs(a - BOX_M[0]) + abs(b - BOX_M[1])
            if best is None or err < best[0]:
                best = (err, z, np.array(Wc))
        if best is None or best[0] > 0.12:          # does not look like a 30x20 in box: refuse
            return False
        self.z, self.W = best[1], best[2]
        return True

    def add_view(self, quad_px, T, need=8):
        """Collect the box from several views; fix it in 3D from the median of them."""
        if not hasattr(self, "views"):
            self.views = []
        keep_z, keep_W = self.z, self.W
        if self.lock(quad_px, T):
            self.views.append((self.z, self.W.copy()))
        self.z, self.W = keep_z, keep_W
        if len(self.views) < need:
            return False
        zs = np.array([v[0] for v in self.views])
        Ws = np.array([v[1] for v in self.views])
        med = np.median(Ws, axis=0)
        err = np.abs(Ws - med).max(axis=(1, 2))
        good = err < max(0.03, np.median(err) * 2)          # drop the odd bad view
        self.W = np.median(Ws[good], axis=0)
        self.z = float(np.median(zs[good]))
        self.views = []
        return True

    # ---- use
    def _to_px(self, Pw, T):
        Ti = np.linalg.inv(T)
        Pd = Pw @ Ti[:3, :3].T + Ti[:3, 3]
        return self.cam.project(self.cam.dev_to_cam(Pd))

    def outline(self, T, n=30):
        pts = []
        for k in range(4):
            seg = np.linspace(self.W[k], self.W[(k + 1) % 4], n, endpoint=False)
            pts.append(self._to_px(seg, T))
        return np.concatenate(pts)

    def mask(self, T, shape):
        m = np.zeros(shape, np.uint8)
        p = self.outline(T)
        p = p[np.isfinite(p).all(1)]
        if len(p) >= 3:
            cv2.fillPoly(m, [p.astype(np.int32)], 255)
            m = cv2.dilate(m, np.ones((11, 11), np.uint8))
        return m

    def centre_px(self, T):
        return self._to_px(self.W.mean(0)[None], T)[0]

    def contour_cm2(self, contour, T, step=4):
        """Footprint of an image contour, measured on the desk, in cm^2."""
        pts = contour.reshape(-1, 2)[::max(1, len(contour) // 60)]
        Wp = []
        for p in pts:
            o, r = self._ray(p, T)
            if np.isfinite(r).all() and r[2] < -1e-3:       # ray must point down to the desk
                Wp.append(self._hit(o, r, self.z))
        if len(Wp) < 3:
            return None
        Wp = np.array(Wp)
        x, y = Wp[:, 0], Wp[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) * 1e4
