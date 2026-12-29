"""Laying one view of a scene over another, so that what is left is what really changed."""

import numpy as np

from .motion import ncc


def homography(p, q):
    """plane-to-plane map from 4 or more point pairs"""
    cp, cq = p.mean(0), q.mean(0)
    sp, sq = np.abs(p - cp).mean() + 1e-9, np.abs(q - cq).mean() + 1e-9
    a, b = (p - cp) / sp, (q - cq) / sq
    z, o = np.zeros(len(a)), np.ones(len(a))
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    A = np.r_[
        np.c_[x, y, o, z, z, z, -u * x, -u * y, -u],
        np.c_[z, z, z, x, y, o, -v * x, -v * y, -v],
    ]
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.array([[sq, 0, cq[0]], [0, sq, cq[1]], [0, 0, 1]]) @ H
    H = H @ np.array([[1 / sp, 0, -cp[0] / sp], [0, 1 / sp, -cp[1] / sp], [0, 0, 1]])
    return H / H[2, 2]


def go(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def warp(img, H, w, h):
    """img seen through H (output place to place in img), bilinear; and where it has a picture"""
    y, x = np.mgrid[:h, :w]
    p = go(H, np.c_[x.ravel(), y.ravel()].astype(np.float64)).reshape(h, w, 2)
    X, Y = p[..., 0], p[..., 1]
    ok = (X >= 0) & (Y >= 0) & (X <= img.shape[1] - 1.001) & (Y <= img.shape[0] - 1.001)
    X, Y = np.clip(X, 0, img.shape[1] - 1.001), np.clip(Y, 0, img.shape[0] - 1.001)
    x0, y0 = X.astype(int), Y.astype(int)
    fx, fy = (X - x0)[..., None], (Y - y0)[..., None]
    f = img.reshape(*img.shape[:2], -1).astype(np.float32)
    out = (f[y0, x0] * (1 - fx) + f[y0, x0 + 1] * fx) * (1 - fy)
    out += (f[y0 + 1, x0] * (1 - fx) + f[y0 + 1, x0 + 1] * fx) * fy
    return out.reshape(h, w, *img.shape[2:]), ok


def _pairs(a, b, H, blk, reach):
    """textured blocks of a, and where each fits best in b near the place H says"""
    h, w = a.shape
    P, Q, S = [], [], []
    step = max(blk * 3 // 4, int((h * w / 420) ** 0.5))
    for y in range(4, h - blk - 4, step):
        for x in range(4, w - blk - 4, step):
            t = a[y : y + blk, x : x + blk]
            if t.std() < 9:
                continue
            c = go(H, np.array([[x + blk / 2, y + blk / 2]]))[0] - blk / 2
            x0, y0 = int(c[0] - reach), int(c[1] - reach)
            x1, y1 = max(0, x0), max(0, y0)
            win = b[y1 : y0 + 2 * reach + blk, x1 : x0 + 2 * reach + blk]
            if win.shape[0] < blk + 2 or win.shape[1] < blk + 2:
                continue
            m = ncc(win, t)
            k = np.unravel_index(m.argmax(), m.shape)
            if m[k] < 0.72:
                continue
            P.append((x + blk / 2, y + blk / 2))
            Q.append((x1 + k[1] + blk / 2, y1 + k[0] + blk / 2))
            S.append(m[k])
    return np.array(P, float).reshape(-1, 2), np.array(Q, float).reshape(-1, 2), np.array(S)


def _shrink(x, k):
    h, w = x.shape[0] // k * k, x.shape[1] // k * k
    return x[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def line_up(a, b):
    """map from places in grey picture a to places in b, for two views of the same scene, and how many blocks agree.
    None when they don't match"""
    k = max(1, round(max(a.shape) / 110))
    sa, sb = _shrink(a, k), _shrink(b, k)
    # rough: slide the middle of a over b, a little turned and scaled
    h, w = sa.shape
    best = (0, None)
    pad = np.pad(sb, ((h // 3, h // 3), (w // 3, w // 3)), mode="reflect")
    for turn in (0, -8, 8, -16, 16):
        for zoom in (1, 0.88, 1.14):
            r = np.deg2rad(turn)
            c, s = np.cos(r) / zoom, np.sin(r) / zoom
            M = np.array(
                [[c, -s, w / 2 - c * w / 2 + s * h / 2], [s, c, h / 2 - s * w / 2 - c * h / 2], [0, 0, 1]]
            )
            t, _ = warp(sa, M, w, h)
            y0, x0 = h // 5, w // 5
            m = ncc(pad, t[y0 : h - y0, x0 : w - x0])
            y, x = np.unravel_index(m.argmax(), m.shape)
            if m[y, x] > best[0]:
                D = np.array([[1, 0, x - w // 3 - x0], [0, 1, y - h // 3 - y0], [0, 0, 1.0]])
                best = (m[y, x], D @ np.linalg.inv(M))
    tries = [np.eye(3)]
    if best[1] is not None:
        S = np.diag([k, k, 1.0])
        tries.insert(0, S @ best[1] @ np.linalg.inv(S))
    out = None
    for n, H in enumerate(tries):
        fit = None
        for reach, loose in (
            (max(a.shape) // (14 if n < len(tries) - 1 else 6), True),
            (16, False),
            (8, False),
        ):
            P, Q, _ = _pairs(a, b, H, 26, reach)
            m = _agree(P, Q, loose)
            if m is None:
                break
            for tol in (5, 3, 2.5):  # a flat thing seen from two places: refine from the pairs that agree
                G = homography(P[m], Q[m])
                keep = np.hypot(*(go(G, P) - Q).T) < tol
                if keep.sum() < 10:
                    break
                m = keep
            H = homography(P[m], Q[m])
            fit = (H, int(m.sum()), len(P))
        if fit and (out is None or fit[1] > out[1]):
            out = fit
        if out and out[1] > 0.5 * out[2]:
            break
    return out


def _agree(P, Q, loose):
    """pairs that fit one slide, turn and zoom, with some slack for perspective"""
    if len(P) < 10:
        return None
    z, w = P @ [1, 1j], Q @ [1, 1j]
    rs = np.random.default_rng(0)
    best = None
    tol = 12 if loose else 9
    for _ in range(500):
        i, j = rs.choice(len(P), 2, False)
        if abs(z[i] - z[j]) < 60:
            continue
        s = (w[i] - w[j]) / (z[i] - z[j])
        if not 0.5 < abs(s) < 2:
            continue
        m = np.abs(z * s + (w[i] - s * z[i]) - w) < tol
        if best is None or m.sum() > best.sum():
            best = m
    return best if best is not None and best.sum() >= max(10, 0.15 * len(P)) else None


def differences(a, b, H):
    """a map of what changed from colour picture a to b laid over it, 0 = the same; and where both can be seen"""
    h, w = a.shape[:2]
    B, ok = warp(b, H, w, h)
    A = a.astype(np.float32)
    # one gain and offset per colour takes the change of exposure out
    for c in range(3):
        x, y = B[..., c][ok], A[..., c][ok]
        lo = np.percentile(np.abs(x - np.median(x) - (y - np.median(y))), 60)
        m = np.abs(x - np.median(x) - (y - np.median(y))) <= lo
        g = np.clip(np.polyfit(x[m], y[m], 1), [0.6, -60], [1.6, 60]) if m.sum() > 50 else (1, 0)
        B[..., c] = B[..., c] * g[0] + g[1]
    # small slips of the overlay don't count: the best fit within 3 px
    D = np.full((h, w), 1e9, np.float32)
    pad = np.pad(B, ((3, 3), (3, 3), (0, 0)), mode="edge")
    for dy in range(0, 7):
        for dx in range(0, 7):
            D = np.minimum(D, np.abs(A - pad[dy : dy + h, dx : dx + w]).max(2))
    D[~ok] = 0
    return D, B, ok
