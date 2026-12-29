"""Where the phone was in every frame, worked out from the flat picture of the mat."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from .geometry import lk, norm, project, root, rot

NEED = 30


class NotFound(Exception):
    pass


def load(film, rate=15.0, most=1200, side=1000):
    """grey, evened frames, at most `side` pixels long: (frames, times, scale, size of the film)"""
    v = cv2.VideoCapture(film)
    fps = v.get(cv2.CAP_PROP_FPS) or 30.0
    n = v.get(cv2.CAP_PROP_FRAME_COUNT)
    every = max(1, round(fps / rate), int(np.ceil(n / most)))
    out, t, i, z, size = [], [], -1, 1.0, None
    while v.grab():
        i += 1
        if i % every:
            continue
        ok, f = v.retrieve()
        if not ok:
            break
        size = (f.shape[1], f.shape[0])
        z = min(1.0, side / max(size))
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        out.append(norm(cv2.resize(g, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else g))
        t.append(i / fps)
    return out, np.array(t), z, size, every


def place(N, mat, width, pins=None):
    """matches between every frame and the mat (mm). pins = (frame, 4+ film points, their places in mm)"""
    m = cv2.imread(mat)
    if m is None:
        raise NotFound(f"can't open the picture of the mat: {mat}")
    s = width / m.shape[1]
    grey = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)

    def sized(px):
        return cv2.resize(
            grey, None, fx=s / px, fy=s / px, interpolation=cv2.INTER_AREA if s < px else cv2.INTER_CUBIC
        )

    n, (hs, ws) = len(N), N[0].shape
    px = 1.5
    mg, Zm = sized(px), np.diag([1 / px, 1 / px, 1.0])
    full = np.full_like(mg, 255)

    def fit(i, H, times):
        """draws the mat as this view should see it and follows its corners into the real frame"""
        for _ in range(times):
            T = np.linalg.inv(Zm @ H)
            im = cv2.warpPerspective(mg, T, (ws, hs), flags=cv2.INTER_LINEAR)
            on = cv2.erode(cv2.warpPerspective(full, T, (ws, hs)), np.ones((25, 25)))
            if (on > 0).mean() < 0.03:
                return H, None, 0
            a = norm(im)
            p = cv2.goodFeaturesToTrack(a, 700, 0.01, 9, mask=on)
            q, g = lk(a, N[i], np.zeros((0, 1, 2), np.float32) if p is None else p, levels=2)
            if g.sum() < 12:
                return H, None, 0
            X = cv2.perspectiveTransform(p[g].astype(np.float64), np.linalg.inv(T @ Zm))[:, 0]
            x = q[g][:, 0].astype(np.float64)
            H2, ok = cv2.findHomography(
                x.astype(np.float32), X.astype(np.float32), cv2.USAC_MAGSAC, 4, maxIters=2000
            )
            if H2 is None:
                return H, None, 0
            H, ok = H2, ok.ravel() > 0
        return H, (x[ok], X[ok]), int(ok.sum())

    if pins:
        H, _ = cv2.findHomography(np.float32(pins[1]), np.float32(pins[2]))
        H, _, k = fit(pins[0], H, 4)
        first = (k, pins[0], H)
    else:
        first = search(N, sized, fit)
    if first[0] < NEED:
        raise NotFound("this mat could not be found in the film by itself")

    def step(i, j, H):
        p = cv2.goodFeaturesToTrack(N[j], 500, 0.01, 9)
        q, g = lk(N[j], N[i], p, levels=2)
        if g.sum() < 12:
            return H
        T, _ = cv2.findHomography(q[g], p[g], cv2.USAC_MAGSAC, 2, maxIters=2000)
        return H if T is None else H @ T

    M = [None] * n
    _, seed, H0 = first
    M[seed] = fit(seed, H0, 1)[1]
    for order in (range(seed + 1, n), range(seed - 1, -1, -1)):
        H, j = H0, seed
        for i in order:
            guess = step(i, j, H)
            H, mm, k = fit(i, guess, 1)
            if k < 4 * NEED:
                H, mm, k = fit(i, guess, 2)
            M[i] = mm if k >= NEED else None
            if k < NEED:
                H = guess
            j = i
    return M, first


def search(N, sized, fit):
    """looks for the mat in some frames without any hint; a find counts only when the drawn mat really fits"""
    P, D = [], []
    for px in (1.6, 3.2):
        k, d = cv2.SIFT_create(7000, contrastThreshold=0.012).detectAndCompute(sized(px), None)
        P.append(np.array([q.pt for q in k]) * px)
        D.append(root(d))
    P, D = np.vstack(P), np.vstack(D)
    sf = cv2.SIFT_create(3000, contrastThreshold=0.015)
    tried = []
    for i in range(0, len(N), max(1, len(N) // 16)):
        k, d = sf.detectAndCompute(N[i], None)
        if d is None or len(k) < 12:
            continue
        p = np.array([q.pt for q in k])
        S = root(d) @ D.T
        r = np.arange(len(p))
        o = S.argmax(1)
        a = S[r, o]
        S[r, o] = -1
        g = (2 - 2 * a) < 0.7 * (2 - 2 * S.max(1))
        if g.sum() < 8:
            continue
        H, ok = cv2.findHomography(
            p[g].astype(np.float32), P[o[g]].astype(np.float32), cv2.USAC_MAGSAC, 12, maxIters=6000
        )
        if H is not None:
            tried.append((int(ok.sum()), i, H))
    best = (0, 0, None)
    for _, i, H in sorted(tried, key=lambda q: -q[0])[:8]:
        H2, _, k = fit(i, H, 4)
        if k > best[0]:
            best = (k, i, H2)
        if k > 250:
            break
    return best


def solve(M, size):
    """one zoom and lens for the whole film, one place of the phone for each frame; returns also the misses in pixels"""
    c = np.array([size[0] / 2, size[1] / 2])
    n = len(M)
    good = [i for i in range(n) if M[i] is not None]
    pick = good[:: max(1, len(good) // 25)]
    scale = np.r_[[0.01] * 3, [5.0] * 3]
    flat = {i: np.c_[M[i][1], np.zeros(len(M[i][1]))] for i in good}

    def pose(i, f, k1, p0=None):
        x = M[i][0]
        if p0 is None:
            K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
            _, r, t = cv2.solvePnP(flat[i], x, K, np.array([k1, 0, 0, 0.0]), flags=cv2.SOLVEPNP_IPPE)
            p0 = np.r_[r.ravel(), t.ravel()]
        s = least_squares(
            lambda p: (project(p, f, k1, c, flat[i]) - x).ravel(),
            p0,
            loss="soft_l1",
            f_scale=1.0,
            x_scale=scale,
        )
        return s.x, s.cost

    tries = max(size) * np.array([0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.2])
    f0 = min((sum(pose(i, f, 0.0)[1] for i in pick[::4]), f) for f in tries)[1]
    p0 = [pose(i, f0, 0.0)[0] for i in pick]
    rows = [2 * len(M[i][0]) for i in pick]
    A = lil_matrix((sum(rows), 2 + 6 * len(pick)), dtype=int)
    A[:, :2] = 1
    o = 0
    for j, r in enumerate(rows):
        A[o : o + r, 2 + 6 * j : 8 + 6 * j] = 1
        o += r

    def miss(v):
        return np.concatenate(
            [
                (project(v[2 + 6 * j : 8 + 6 * j], v[0] * 1000, v[1], c, flat[i]) - M[i][0]).ravel()
                for j, i in enumerate(pick)
            ]
        )

    s = least_squares(
        miss,
        np.r_[f0 / 1000, 0, np.concatenate(p0)],
        jac_sparsity=A,
        loss="soft_l1",
        f_scale=1.0,
        x_scale=np.r_[0.05, 0.02, np.tile(scale, len(pick))],
        max_nfev=40,
    )
    f, k1 = s.x[0] * 1000, s.x[1]
    Q = [pose(i, f, k1)[0] if M[i] is not None else None for i in range(n)]
    return Q, f, k1, c, float(np.median(np.abs(s.fun)))


def fill(Q):
    """frames without a sure place take a mix of their neighbours"""
    good = [i for i, q in enumerate(Q) if q is not None]
    a = np.array([Q[i] for i in good])
    at = np.clip(np.arange(len(Q)), good[0], good[-1])
    if len(good) == 1:
        return [a[0]] * len(Q)
    r = Slerp(good, Rotation.from_rotvec(a[:, :3]))(at).as_rotvec()
    # the place of the phone itself moves evenly, not the shift that depends on its turn
    eye = np.array([-(rot(q[:3]).T @ q[3:6]) for q in a])
    e = np.c_[[np.interp(at, good, eye[:, k]) for k in range(3)]].T
    return [np.r_[u, -(rot(u) @ v)] for u, v in zip(r, e)]
