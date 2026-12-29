"""The phone as a camera over a flat mat: x to the right and y down the mat in mm, heights count as minus z."""

import cv2
import numpy as np

LK = dict(winSize=(21, 21), criteria=(3, 30, 0.01))


def rot(r):
    return cv2.Rodrigues(np.asarray(r, float))[0]


def project(p, f, k1, c, X):
    """p = turn and shift of the phone; X (n,3) in mm"""
    q = X @ rot(p[:3]).T + p[3:6]
    u = q[:, :2] / q[:, 2:3]
    return u * (1 + k1 * (u**2).sum(1, keepdims=True)) * f + c


class View:
    def __init__(self, Q, f, k1, c):
        self.R = [rot(q[:3]) for q in Q]
        self.t = [np.asarray(q[3:6], float) for q in Q]
        self.f, self.k1, self.c = f, k1, np.asarray(c, float)

    def ground(self, i, x, h=0.0):
        """a point in frame i -> its place on the level h mm above the mat"""
        u0 = (np.asarray(x, float).reshape(-1, 2) - self.c) / self.f
        u = u0.copy()
        for _ in range(6):
            u = u0 / (1 + self.k1 * (u**2).sum(1, keepdims=True))
        d = np.c_[u, np.ones(len(u))] @ self.R[i]
        o = -self.R[i].T @ self.t[i]
        return (o + d * ((-h - o[2]) / d[:, 2:3]))[:, :2]

    def film(self, i, X):
        q = np.asarray(X, float) @ self.R[i].T + self.t[i]
        u = q[:, :2] / q[:, 2:3]
        return u * (1 + self.k1 * (u**2).sum(1, keepdims=True)) * self.f + self.c


def norm(g):
    """evens out lamps, shade and print, so that a file and a photo of the same mat look alike"""
    g = g.astype(np.float32)
    b = cv2.blur(g, (41, 41))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (41, 41)) - b * b, 0))
    return np.clip(128 + 45 * (g - b) / (sd + 8), 0, 255).astype(np.uint8)


def root(d):
    return np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32)


def box_of(m):
    y, x = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return (0, 0, 0, 0) if not len(y) else (x[0], y[0], x[-1] + 1, y[-1] + 1)


def corners(g, k, gap, mask=None):
    """real corners only: points on a plain edge would slide along it"""
    x0, y0, x1, y1 = (0, 0, g.shape[1], g.shape[0]) if mask is None else box_of(mask)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return np.zeros((0, 1, 2), np.float32)
    s = g[y0:y1, x0:x1]
    e = cv2.cornerEigenValsAndVecs(s, 7, 3)
    hi, lo = np.maximum(e[..., 0], e[..., 1]), np.minimum(e[..., 0], e[..., 1])
    m = ((lo > 0.12 * hi) & (lo > 2e-4)).astype(np.uint8) * 255
    if mask is not None:
        m &= mask[y0:y1, x0:x1]
    p = cv2.goodFeaturesToTrack(s, k, 0.01, gap, mask=m, blockSize=7)
    return np.zeros((0, 1, 2), np.float32) if p is None else (p + [[[x0, y0]]]).astype(np.float32)


def lk(a, b, p, q0=None, levels=3):
    """follows points there and back again; only those that return home count"""
    if len(p) == 0:
        return np.zeros((0, 1, 2), np.float32), np.zeros(0, bool)
    kw = dict(LK, maxLevel=levels)
    if q0 is not None:
        kw["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
    q, o, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None if q0 is None else q0.copy(), **kw)
    r, o2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None if q0 is None else p.copy(), **kw)
    back = np.linalg.norm((p - r).reshape(-1, 2), axis=1) < 0.8
    return q, (o.ravel() > 0) & (o2.ravel() > 0) & back
