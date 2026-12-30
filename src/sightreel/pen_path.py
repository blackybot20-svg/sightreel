"""The path of a pen's tip: evenly spaced in time, smoothed, and turned level whatever the angle of the camera."""

import math

import numpy as np

RATE = 40  # samples a second


def calm(x, seconds):
    """smoothed over about that many seconds, with no delay"""
    n = max(1, int(seconds * RATE)) | 1
    if n <= 1:
        return x
    k = np.hanning(n + 2)[1:-1]
    k /= k.sum()
    if x.ndim == 1:
        return np.convolve(np.pad(x, n // 2, "edge"), k, "valid")
    return np.stack([np.convolve(np.pad(c, n // 2, "edge"), k, "valid") for c in x.T], 1)


def upright(path):
    """the 2 x 2 matrix that takes turn, tilt and slant out of a tip's path, so that it reads as writing on a level line.

    Fast strokes go about as much up as across, and writing moves on in one direction: that fixes the matrix,
    whatever the angle of the camera.
    """
    v = np.gradient(path - calm(path, 1.0), axis=0)
    q = (v**2).sum(1)
    w = np.minimum(1, np.percentile(q, 90) / (q + 1e-12))[:, None]  # jumps count for less
    c = (v * w).T @ v / w.sum() + 1e-9 * np.trace(v.T @ v) / len(path) * np.eye(2)
    size, axes = np.linalg.eigh(c)
    size = np.maximum(size, size[1] * 0.02)
    a = (axes / np.sqrt(size)) @ axes.T
    p = calm(path @ a.T, 0.6)
    g = ((p - p.mean(0)) * np.linspace(-1, 1, len(path))[:, None]).mean(0)
    th = math.atan2(g[1], g[0])
    return np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]) @ a


def even(t, x):
    """the same samples at RATE a second, whatever the video's frame rate was"""
    g = np.arange(t[0], t[-1] + 1e-6, 1 / RATE)
    x = np.asarray(x, float)
    return np.interp(g, t, x) if x.ndim == 1 else np.stack([np.interp(g, t, c) for c in x.T], 1)


def on_a_line(path, t, ink=None):
    """sheared so that the line of writing doesn't climb or fall. only the ink counts, or the slow parts most"""
    v = np.hypot(*np.gradient(path, t, axis=0).T)
    w = 1 / (1 + (v / (np.median(v) + 1e-9)) ** 2) if ink is None else np.asarray(ink) + 1e-9
    x, y = path.T
    x = x - w @ x / w.sum()
    climb = (w * x) @ (y - w @ y / w.sum()) / ((w * x) @ x + 1e-9)
    return np.c_[path[:, 0], y - float(np.clip(climb, -1, 1)) * x]


def reach_seen(t, end, low, points):
    """[(reach, pixels beside the pen's line)] for places (time, x, y) where the tip showed"""
    out = []
    for at, x, y in points:
        k = int(np.abs(t - at).argmin())
        d = low[k] - end[k]
        q = np.array([x, y], float) - end[k]
        out.append((float(q @ d / (d @ d)), float(abs(q[0] * d[1] - q[1] * d[0]) / np.hypot(*d))))
    return out
