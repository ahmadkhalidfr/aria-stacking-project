"""Aria camera models and stereo geometry (no projectaria_tools needed)."""
import json
import numpy as np
import cv2


class FisheyeCam:
    """Aria FisheyeRadTanThinPrism (Fisheye624, single focal): [f,cx,cy,k0..k5,p0,p1,s0..s3]."""
    def __init__(self, d, scale=1.0):
        p = np.array(d["params"], float)
        self.f, self.cx, self.cy = p[0] * scale, p[1] * scale, p[2] * scale
        self.k, self.p, self.s = p[3:9], p[9:11], p[11:15]
        self.size = (int(d["image_size"][0] * scale), int(d["image_size"][1] * scale))
        T = np.array(d["T_device_camera"], float)
        self.R, self.t = T[:3, :3], T[:3, 3]           # p_device = R p_cam + t
        self.label = d.get("label", "")

    def project(self, P):
        """P: Nx3 points in camera frame -> Nx2 pixels (nan if behind)."""
        P = np.asarray(P, float)
        z = P[:, 2]
        a, b = P[:, 0] / z, P[:, 1] / z
        r = np.sqrt(a * a + b * b)
        th = np.arctan2(r, 1.0)
        th2 = th * th
        poly = 1 + th2 * (self.k[0] + th2 * (self.k[1] + th2 * (self.k[2] + th2 * (self.k[3] + th2 * (self.k[4] + th2 * self.k[5])))))
        thd = th * poly
        sc = np.where(r > 1e-9, thd / np.maximum(r, 1e-9), 1.0)
        ux, uy = sc * a, sc * b
        rd2 = ux * ux + uy * uy
        u = ux + 2 * self.p[0] * ux * uy + self.p[1] * (rd2 + 2 * ux * ux) + self.s[0] * rd2 + self.s[1] * rd2 * rd2
        v = uy + 2 * self.p[1] * ux * uy + self.p[0] * (rd2 + 2 * uy * uy) + self.s[2] * rd2 + self.s[3] * rd2 * rd2
        out = np.stack([self.f * u + self.cx, self.f * v + self.cy], 1)
        out[z <= 1e-6] = np.nan
        return out

    def dev_to_cam(self, Pd):
        return (Pd - self.t) @ self.R          # R^T (p - t), row-vector form

    def cam_to_dev(self, Pc):
        return Pc @ self.R.T + self.t


def load_calib(path):
    d = json.load(open(path))["cameras"]
    return d


class StereoRectifier:
    """Rectify two fisheye cameras into a virtual pinhole stereo pair (horizontal epipolar lines)."""
    def __init__(self, camL, camR, size=(512, 384), f=220.0):
        self.camL, self.camR = camL, camR
        W, H = size
        self.size, self.f = size, f
        self.K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]])
        base = camR.t - camL.t
        self.B = float(np.linalg.norm(base))
        x = base / self.B
        zL, zR = camL.R[:, 2], camR.R[:, 2]
        z = zL + zR
        z = z - x * (z @ x)
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        self.Rrect = np.stack([x, y, z], 0)                  # rows: rect axes in device frame
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        rays = np.stack([(uu - W / 2.0) / f, (vv - H / 2.0) / f, np.ones_like(uu, float)], -1).reshape(-1, 3)
        rays_dev = rays @ self.Rrect                          # Rrect^T * ray
        self.maps = []
        for cam in (camL, camR):
            pc = rays_dev @ cam.R                             # direction in camera frame
            px = cam.project(pc).astype(np.float32).reshape(H, W, 2)
            self.maps.append((px[..., 0].copy(), px[..., 1].copy()))
        self.originL = camL.t

    def rectify(self, imL, imR):
        rl = cv2.remap(imL, *self.maps[0], cv2.INTER_LINEAR, borderValue=0)
        rr = cv2.remap(imR, *self.maps[1], cv2.INTER_LINEAR, borderValue=0)
        return rl, rr

    def points_device(self, disp):
        """disparity (pixels, rect left) -> HxWx3 device-frame points (nan where invalid)."""
        H, W = disp.shape
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        Z = np.where(disp > 0.5, self.f * self.B / np.maximum(disp, 1e-6), np.nan)
        X = (uu - W / 2.0) * Z / self.f
        Y = (vv - H / 2.0) * Z / self.f
        P = np.stack([X, Y, Z], -1).reshape(-1, 3)
        Pd = P @ self.Rrect + self.originL
        return Pd.reshape(H, W, 3)
