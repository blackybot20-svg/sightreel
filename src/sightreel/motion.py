"""Block matching, camera fitting and template search."""

import math

import numpy as np

from .util import compass


def gray(x):
    return x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def flow(a, b, blk=16, R=14):
    """block matching between two grey images. returns centres, vectors (scan px), confidence mask"""
    h, w = a.shape[0] // blk * blk, a.shape[1] // blk * blk
    A = a[:h, :w].astype(np.float32)
    P = np.pad(b[:h, :w].astype(np.float32), R, mode="edge")
    gh, gw = h // blk, w // blk
    best = np.full((gh, gw), 1e9, np.float32)
    vec = np.zeros((gh, gw, 2), np.float32)
    tot = np.zeros((gh, gw), np.float32)
    zero, D = None, np.empty_like(A)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            np.abs(np.subtract(A, P[R + dy : R + dy + h, R + dx : R + dx + w], out=D), out=D)
            s = D.reshape(gh, blk, gw, blk).mean((1, 3))
            tot += s
            if dx == dy == 0:
                zero = s
            c = s + 0.02 * math.hypot(dx, dy)  # ties go to the smaller move
            m = c < best
            best[m] = c[m]
            vec[m] = (dx, dy)
    mean = tot / (2 * R + 1) ** 2
    ok = (mean > 4) & (best < 0.55 * mean)  # textured, and one place clearly fits best
    edge = np.abs(vec).max(2) >= R
    return vec, ok & ~edge, ok & edge, zero


def camera(vec, ok, blk=16):
    """pan + zoom + turn that best explains the block moves (RANSAC). returns 2x3 matrix a->b, share explained, residual field"""
    ys, xs = np.nonzero(ok)
    gh, gw = ok.shape
    P = np.stack([xs * blk + blk / 2, ys * blk + blk / 2], 1).astype(np.float64)
    Q = P + vec[ok]
    I = np.array([[1, 0, 0], [0, 1, 0.0]])
    gy, gx = np.mgrid[:gh, :gw]
    G = np.stack([gx * blk + blk / 2, gy * blk + blk / 2, np.ones_like(gx, float)], -1)
    if len(P) < 8:
        return I, 0.0, vec.copy()

    def fit(p, q):
        z, w = p[:, 0] + 1j * p[:, 1], q[:, 0] + 1j * q[:, 1]
        zm, wm = z.mean(), w.mean()
        den = (np.abs(z - zm) ** 2).sum()
        a = (np.conj(z - zm) * (w - wm)).sum() / den if den > 1 else 1 + 0j
        b = wm - a * zm
        return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]])

    rs = np.random.default_rng(0)
    hom = np.c_[P, np.ones(len(P))]
    best = None
    for _ in range(150):
        k = rs.choice(len(P), 2, False)
        if np.hypot(*(P[k[0]] - P[k[1]])) < 3 * blk:
            continue
        M = fit(P[k], Q[k])
        r = np.hypot(*(hom @ M.T - Q).T)
        c = (r < 1.3).sum()
        if best is None or c > best[0]:
            best = (c, r < 1.3)
    if best is None or best[0] < 6:
        return I, 0.0, vec.copy()
    m = best[1]
    for _ in range(3):
        M = fit(P[m], Q[m])
        m = np.hypot(*(hom @ M.T - Q).T) < 1.3
    return M, float(m.mean()), vec - (G @ M.T - G[..., :2])


def describe(M, w, h, k, tt):
    """camera matrix in words, source px per second"""
    c = np.array([w / 2, h / 2, 1])
    d = (M @ c - c[:2]) * k / tt
    sc = math.hypot(M[0, 0], M[1, 0]) ** (1 / tt)
    an = math.degrees(math.atan2(M[1, 0], M[0, 0])) / tt
    p = []
    if math.hypot(*d) > 0.5 * k / tt:
        p.append(f"{compass(*d)} {math.hypot(*d):.0f}")
    if abs(sc - 1) > 0.03 / max(tt, 0.05) * 0.1 + 0.02:
        p.append(f"{'growing' if sc > 1 else 'shrinking'} {abs(sc - 1) * 100:.0f}%/s")
    if abs(an) > 1.2:
        p.append(f"turning {'clockwise' if an > 0 else 'counterclockwise'} {abs(an):.0f} deg/s")
    return ", ".join(p) or "still"


def ncc(img, tpl):
    """normalised cross-correlation map (valid area) via FFT"""
    th, tw = tpl.shape
    t = tpl - tpl.mean()
    tn = math.sqrt((t * t).sum()) + 1e-6
    H, W = img.shape
    F = np.fft.irfft2(np.fft.rfft2(img) * np.conj(np.fft.rfft2(t, (H, W))), (H, W))[
        : H - th + 1, : W - tw + 1
    ]

    def box(x):
        c = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return c[th:, tw:] - c[:-th, tw:] - c[th:, :-tw] + c[:-th, :-tw]

    s, s2 = box(img), box(img * img)
    var = np.maximum(s2 - s * s / (th * tw), 0)
    return np.where(var > 0.03 * tn * tn, np.clip(F / (np.sqrt(var + 1e-3) * tn), -1, 1), 0)
