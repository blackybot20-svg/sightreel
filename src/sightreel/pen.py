"""Where a hidden pen tip went, worked out from two spots that show on the pen."""

import math

import numpy as np

from .motion import gray, ncc


def soft(g):
    """a light blur (sigma 1), so that the noise of single pixels doesn't pull the match about"""
    k = np.exp(-0.5 * np.arange(-3, 4) ** 2)
    k = (k / k.sum()).astype(np.float32)
    p = np.pad(g, ((3, 3), (0, 0)), "reflect")
    g = sum(w * p[i : i + g.shape[0]] for i, w in enumerate(k))
    p = np.pad(g, ((0, 0), (3, 3)), "reflect")
    return sum(w * p[:, i : i + g.shape[1]] for i, w in enumerate(k))


def peak(m):
    """the highest point of a match map, finer than a pixel"""
    y, x = np.unravel_index(m.argmax(), m.shape)

    def sub(l, c, r):
        z = l - 2 * c + r
        return 0.5 * (l - r) / z if z else 0.0

    dx = sub(*m[y, x - 1 : x + 2]) if 0 < x < m.shape[1] - 1 else 0.0
    dy = sub(*m[y - 1 : y + 2, x]) if 0 < y < m.shape[0] - 1 else 0.0
    return x + dx, y + dy, float(m[y, x])


def cut(g, x, y, w, h):
    """a w x h piece whose corner may lie between pixels"""
    H, W = g.shape
    xs, ys = np.clip(x + np.arange(w), 0, W - 1.001), np.clip(y + np.arange(h), 0, H - 1.001)
    i, j = ys.astype(int), xs.astype(int)
    fy, fx = (ys - i)[:, None].astype(np.float32), (xs - j)[None].astype(np.float32)
    a, b = g[np.ix_(i, j)], g[np.ix_(i, j + 1)]
    c, d = g[np.ix_(i + 1, j)], g[np.ix_(i + 1, j + 1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


class Spot:
    """one small patch, followed from frame to frame"""

    def __init__(self, g, box, learn):
        self.x, self.y, self.w, self.h = map(int, box)
        self.first = g[self.y : self.y + self.h, self.x : self.x + self.w].copy()
        self.look, self.learn = self.first.copy(), learn
        self.at, self.speed = np.array([self.x, self.y], float), np.zeros(2)
        self.low, self.low_i, self.i, self.edge = 1.0, 0, 0, False

    def step(self, g):
        """the middle of the patch in this frame"""
        H, W = g.shape
        q, r = self.at + self.speed, int(max(20, 2.5 * math.hypot(*self.speed) + 16))
        x0, y0 = (int(np.clip(v - r, 0, max(0, m))) for v, m in zip(q, (W - self.w - 1, H - self.h - 1)))
        win = g[y0 : int(min(H, q[1] + self.h + r)), x0 : int(min(W, q[0] + self.w + r))]
        if win.shape[0] <= self.h or win.shape[1] <= self.w:
            win, x0, y0 = g, 0, 0
        px, py, m = peak(ncc(win, self.look))
        new = np.array([x0 + px, y0 + py])
        self.speed = 0.5 * (new - self.at) + 0.5 * self.speed
        self.at = new
        if m < self.low:
            self.low, self.low_i = m, self.i
        self.i += 1
        self.edge |= bool((new < 1).any() or new[0] > W - self.w - 1 or new[1] > H - self.h - 1)
        self.look = (
            (0.97 - self.learn) * self.look + self.learn * cut(g, *new, self.w, self.h) + 0.03 * self.first
        )
        return new + [self.w / 2, self.h / 2]


def follow(frames, top, low, still):
    """frames are rgb arrays. gives the raw places of every spot, and the spots: the pen's two first, then the still ones"""
    spots, raw = None, []
    for f in frames:
        g = soft(gray(f))
        if spots is None:
            spots = [Spot(g, top, 0.12), Spot(g, low, 0.12)] + [Spot(g, b, 0.05) for b in still]
        raw.append([s.step(g) for s in spots])
    return np.array(raw), spots


def steady(raw, good):
    """the pen's two spots with the camera taken out: a slide from one still spot; slide, zoom and turn from two or more"""
    pen = raw[:, :2]
    if not good:
        return pen.copy()
    z = raw @ np.array([1, 1j])
    now, then = z[:, good], z[0, good]
    a, b = now.mean(1, keepdims=True), then.mean()
    turn = 1.0
    if len(good) > 1:
        d = np.conj(now - a)
        turn = ((d * (then - b)).sum(1) / (d * (now - a)).sum(1))[:, None]
    q = (z[:, :2] - a) * turn + b
    return np.stack([q.real, q.imag], 2)


def level(p):
    """how far to turn a path, in degrees, so that it runs flat from left to right"""
    q = p[len(p) // 7 :]  # the pen often settles first
    if np.ptp(q[:, 0]) < 1e-6:
        return 0.0
    return -math.degrees(math.atan(np.polyfit(q[:, 0], q[:, 1], 1)[0]))


def turned(p, deg):
    a = math.radians(deg)
    return p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def smooth(p, k=(0.2, 0.6, 0.2)):
    return np.stack([np.convolve(np.pad(c, 1, "edge"), k, "valid") for c in p.T], 1)


def curve(p, n=6):
    """a round line through the points (Catmull-Rom), n pieces between neighbours"""
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    u = (np.arange(n) / n)[None, :, None]
    a, b, c, d = (q[i : len(q) - 3 + i, None] for i in range(4))
    out = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)
    return np.vstack([out.reshape(-1, 2), p[-1:]])
