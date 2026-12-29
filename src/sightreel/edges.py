"""Where one action begins and ends: how much moves on its own at every moment, and in which part of the picture."""

import numpy as np

from .align import warp
from .motion import camera, flow, gray

BLK = 8


def own_motion(a, b):
    """grey picture b against a, per block of 8 px: how much changed that the camera's move doesn't explain"""
    vec, ok, _, _ = flow(a, b, BLK, 7)
    M, share, _ = camera(vec, ok, BLK)
    h, w = a.shape[0] // BLK * BLK, a.shape[1] // BLK * BLK
    if share >= 0.35 and np.abs(M - [[1, 0, 0], [0, 1, 0]]).max() > 0.004:
        b, seen = warp(b, np.vstack([M, [0, 0, 1]]), a.shape[1], a.shape[0])
    else:
        seen = np.ones(a.shape, bool)
    p = np.pad(b, 1, mode="edge")
    near = np.stack([p[y : y + a.shape[0], x : x + a.shape[1]] for y in range(3) for x in range(3)])
    out = np.maximum(a - near.max(0), near.min(0) - a)  # a pixel's own surroundings explain small slips
    out = np.where(seen, np.clip(out - 6, 0, 40), 0)[:h, :w]
    return out.reshape(h // BLK, BLK, w // BLK, BLK).mean((1, 3))


def pace(v, i0, i1, box=None, per_second=10, long=240):
    """looks at a steady pace between two frames: times in the middle of each pair, and own motion per block"""
    x, y, w, h = box or (0, 0, v.W, v.H)
    s = min(1.0, long / max(w, h))
    w, h = max(32, int(w * s)), max(32, int(h * s))
    step = max(1, round(1 / per_second / v.dt))
    looks = [(i, gray(f)) for i, f in v.stream(i0, i1 + 1, w, h, box, step)]
    if len(looks) < 3:
        return np.zeros(0), np.zeros((0, h // BLK, w // BLK))
    t = np.array([(v.pts[a[0]] + v.pts[b[0]]) / 2 for a, b in zip(looks, looks[1:])])
    return t, np.stack([own_motion(a[1], b[1]) for a, b in zip(looks, looks[1:])])


def busy_box(E, W, H, keep=0.94, pad=0.1, least=0.3):
    """the part of the picture that holds nearly all own motion, in source pixels; None when that is most of the picture"""
    m = E.sum(0)
    if m.sum() <= 0:
        return None
    lim = []
    for ax in (1, 0):
        c = np.cumsum(m.sum(1 - ax)) / m.sum()
        n = len(c)
        a, b = np.searchsorted(c, (1 - keep) / 2) / n, (np.searchsorted(c, (1 + keep) / 2) + 1) / n
        a, b = a - pad, min(b, 1) + pad
        if b - a < least:
            a, b = (a + b - least) / 2, (a + b + least) / 2
        lim.append((max(0, a), min(1, b)))
    (x0, x1), (y0, y1) = lim
    if (x1 - x0) * (y1 - y0) > 0.75:
        return None
    return int(x0 * W), int(y0 * H), int((x1 - x0) * W), int((y1 - y0) * H)
