"""The thing that drives, as one stiff body: its place and heading in every frame, and how high its parts are."""

import cv2
import numpy as np

from .geometry import corners, lk, root

H0 = 60.0  # first guess for the height of its parts, in mm; solved later


class NothingMoves(Exception):
    pass


def turn_shift(a, b):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    t = np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
    c, s = np.cos(t), np.sin(t)
    return (*(mb - np.array([[c, -s], [s, c]]) @ ma), t)


def put(p, a):
    """from the body to the mat"""
    c, s = np.cos(p[2]), np.sin(p[2])
    return a @ np.array([[c, s], [-s, c]]) + p[:2]


def back(p, b):
    """from the mat to the body"""
    c, s = np.cos(p[2]), np.sin(p[2])
    return (b - p[:2]) @ np.array([[c, -s], [s, c]])


def stiff(a, b, tol, rng, tries=250):
    """the turn and shift that most points agree on: (pose, which points) or None"""
    n = len(a)
    if n < 4:
        return None
    I = rng.integers(0, n, (tries, 2))
    da, db = a[I[:, 1]] - a[I[:, 0]], b[I[:, 1]] - b[I[:, 0]]
    la, lb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
    g = (la > 15) & (la < 450) & (abs(la - lb) < 2 * tol)
    I, da, db = I[g], da[g], db[g]
    if not len(I):
        return None
    t = np.arctan2(da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0], (da * db).sum(1))
    c, s, p, q = np.cos(t), np.sin(t), a[I[:, 0]], b[I[:, 0]]
    X = c[:, None] * (a[:, 0] - p[:, :1]) - s[:, None] * (a[:, 1] - p[:, 1:]) + q[:, :1]
    Y = s[:, None] * (a[:, 0] - p[:, :1]) + c[:, None] * (a[:, 1] - p[:, 1:]) + q[:, 1:]
    ok = np.hypot(X - b[:, 0], Y - b[:, 1]) < tol
    ok = ok[ok.sum(1).argmax()]
    pose = None
    for _ in range(3):
        if ok.sum() < 4:
            return None
        pose = turn_shift(a[ok], b[ok])
        ok = np.linalg.norm(put(pose, a) - b, axis=1) < tol
    return pose, ok


def table(V, i, shape, size):
    """the mat's own area in frame i"""
    a, b = size
    e = np.linspace(0, 1, 12)[:-1]
    r = np.concatenate(
        [np.c_[e * a, 0 * e], np.c_[0 * e + a, e * b], np.c_[a - e * a, 0 * e + b], np.c_[0 * e, b - e * b]]
    )
    X = np.c_[r, np.zeros(len(r))]
    X = X[(X @ V.R[i].T + V.t[i])[:, 2] > 50]
    m = np.zeros(shape, np.uint8)
    if len(X) > 2:
        cv2.fillPoly(m, [cv2.convexHull(V.film(i, X).clip(-9000, 9000).astype(np.int32))], 255)
    return m


def disc(V, i, shape, pose, cen, rad):
    th = np.linspace(0, 2 * np.pi, 24)
    ring = put(pose, cen + rad * np.c_[np.cos(th), np.sin(th)])
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, V.film(i, np.c_[ring, np.full(24, -H0)]).clip(-9000, 9000).astype(np.int32), 255)
    return m


def first_seen(G, V, size, rng, win=5):
    """the moment and the points where the most agree on one motion over the mat"""
    best, n = (0,), len(G)
    for i in range(0, n - win, max(3, n // 60)):
        p = q = corners(G[i], 400, 7, table(V, i, G[i].shape, size))
        g = np.ones(len(p), bool)
        for j in range(i, i + win):
            q, ok = lk(G[j], G[j + 1], q)
            g &= ok
        if g.sum() < 8:
            continue
        p, q = p[g], q[g]
        mv = np.linalg.norm(V.ground(i, p) - V.ground(i + win, q), axis=1) > 12
        if mv.sum() < 8:
            continue
        a = V.ground(i, p[mv], H0)
        r = stiff(a, V.ground(i + win, q[mv], H0), 5, rng)
        if r is None:
            continue
        ok = r[1] & (np.linalg.norm(a - np.median(a[r[1]], 0), axis=1) < 260)
        if ok.sum() > best[0]:
            best = (int(ok.sum()), i, p[mv][ok], a[ok])
    if best[0] < 12:
        raise NothingMoves("nothing stiff was seen driving over the mat")
    return best


class Finder:
    """remembers how the body's own points look, to find it again after a blur, a hand or a gap"""

    def __init__(self, rng):
        self.sf = cv2.SIFT_create(1200, contrastThreshold=0.02)
        self.d, self.a, self.rng = np.zeros((0, 128), np.float32), np.zeros((0, 2)), rng

    def see(self, g, m):
        k, d = self.sf.detectAndCompute(g, m)
        if not len(k):
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.array([q.pt for q in k], np.float32), root(d)

    def learn(self, V, j, g, pose, A, cen, rad):
        m = disc(V, j, g.shape, pose, cen, 0.9 * rad)
        x0, y0 = (
            np.maximum(np.r_[np.nonzero(m.any(0))[0][:1], np.nonzero(m.any(1))[0][:1]], 0)
            if m.any()
            else (0, 0)
        )
        m = m[y0:, x0:]
        x1, y1 = (np.nonzero(m.any(0))[0][-1] + 1, np.nonzero(m.any(1))[0][-1] + 1) if m.any() else (0, 0)
        if min(x1, y1) < 30:
            return
        p, d = self.see(g[y0 : y0 + y1, x0 : x0 + x1].copy(), m[:y1, :x1].copy())
        if not len(p):
            return
        q = back(pose, V.ground(j, p + [x0, y0], H0))
        near = np.linalg.norm(q[:, None] - A[None], axis=2).min(1) < 14
        self.d, self.a = np.r_[self.d, d[near]][-9000:], np.r_[self.a, q[near]][-9000:]

    def find(self, V, j, g, size):
        if len(self.d) < 30:
            return None
        p, d = self.see(g, table(V, j, g.shape, size))
        if len(p) < 8:
            return None
        S = d @ self.d.T
        o = S.argmax(1)
        a = S[np.arange(len(p)), o]
        other = np.linalg.norm(self.a[None] - self.a[o][:, None], axis=2) > 25
        b = np.where(other, S, -1).max(1)
        k = (a > 0.8) & ((2 - 2 * a) < 0.72 * (2 - 2 * b))
        if k.sum() < 7:
            return None
        A, x = self.a[o[k]], p[k]
        r = stiff(A, V.ground(j, x, H0), 10, self.rng, 600)
        return None if r is None or r[1].sum() < 7 else (r[0], A[r[1]], x[r[1]].reshape(-1, 1, 2))


def rough(G, V, size):
    """follows the body frame by frame, as if all its parts were at one height. returns poses, frames lost, middle, reach"""
    rng = np.random.default_rng(0)
    _, s, x0, a0 = first_seen(G, V, size, rng)
    n = len(G)
    pose = [None] * n
    pose[s] = (*a0.mean(0), 0.0)
    base = back(pose[s], a0)
    cen = np.median(base, 0)
    rad = np.percentile(np.linalg.norm(base - cen, axis=1), 95) + 45
    book, lost = Finder(rng), []
    none = np.zeros((0, 1, 2), np.float32)
    for order in (range(s + 1, n), range(s - 1, -1, -1)):
        i, A, x = s, base.copy(), x0.astype(np.float32).reshape(-1, 1, 2)
        C, CA, Cg, cp, lp = none, np.zeros((0, 2)), np.zeros((0, 2)), pose[s], None  # points on trial
        for j in order:
            q, g = lk(G[i], G[j], x)
            A, x = A[g], q[g]
            r = stiff(A, V.ground(j, x, H0), 7, rng)
            if r is None or r[1].sum() < 12:
                f = book.find(V, j, G[j], size)
                if f is not None:
                    r, A, x = (f[0], np.ones(len(f[1]), bool)), f[1], f[2]
                    C, CA, Cg = none, CA[:0], Cg[:0]
            if r is None or r[1].sum() < 6:
                pose[j] = pose[i]
                lost.append(j)
                i = j
                continue
            pose[j] = p = r[0]
            A, x = A[r[1]], x[r[1]]
            if len(C):
                q, g = lk(G[i], G[j], C)
                C, CA, Cg = q[g], CA[g], Cg[g]
            far = np.hypot(p[0] - cp[0], p[1] - cp[1]) > 30 or abs(p[2] - cp[2]) > 0.12
            if len(C) and far:  # new points join only when they really went along
                ok = np.linalg.norm(put(p, CA) - V.ground(j, C, H0), axis=1) < 8
                ok &= np.linalg.norm(V.ground(j, C) - Cg, axis=1) >= 5
                A, x, C = np.r_[A, CA[ok]], np.r_[x, C[ok]], none
            if not len(C) and (far or cp is pose[s] or len(x) < 60):
                m = disc(V, j, G[j].shape, p, cen, rad)
                for a in x[:, 0]:
                    cv2.circle(m, (int(a[0]), int(a[1])), 6, 0, -1)
                C, cp = corners(G[j], 300, 7, m), p
                CA, Cg = back(p, V.ground(j, C, H0)), V.ground(j, C)
            moved = lp is None or np.hypot(p[0] - lp[0], p[1] - lp[1]) > 90 or abs(p[2] - lp[2]) > 0.3
            if moved and len(x) >= 20:
                book.learn(V, j, G[j], p, A, cen, rad)
                lp = p
            if len(x) > 300:
                k = rng.permutation(len(x))[:300]
                A, x = A[k], x[k]
            i = j
    return bridge(np.array(pose), lost), sorted(set(lost)), cen, rad


def bridge(P, bad):
    """moments without a sure place take a mix of their neighbours"""
    ok = np.setdiff1d(np.arange(len(P)), np.asarray(bad, int))
    if 2 <= len(ok) < len(P):
        a = P[ok].copy()
        a[:, 2] = np.unwrap(a[:, 2])
        P = np.c_[[np.interp(np.arange(len(P)), ok, a[:, k]) for k in range(3)]].T
    return P


def refine(G, V, P, cen, rad, lost=(), views=9):
    """the same points seen from a few key moments; all frames, places and heights are solved together"""
    n = len(G)
    O, Xk, m0 = [], [], 0
    fine = [i for i in range(n) if i not in set(lost)]
    keys = sorted({fine[int(q)] for q in np.linspace(0, len(fine) - 1, views)})
    sq = cen + rad * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.0]])

    def corner4(i):
        return V.film(i, np.c_[put(P[i], sq), np.full(4, -H0)]).astype(np.float32)

    for k in keys:
        p = corners(G[k], 80, 10, disc(V, k, G[k].shape, P[k], cen, rad))
        if not len(p):
            continue
        A = back(P[k], V.ground(k, p, H0))
        Xk.append(np.c_[A, np.full(len(A), -H0)])
        for i in range(n):
            if abs(i - k) > n / views * 1.3 and (i + k) % 4:
                continue
            T = cv2.getPerspectiveTransform(corner4(k), corner4(i))
            im = cv2.warpPerspective(G[k], T, G[k].shape[::-1])
            q0 = cv2.perspectiveTransform(p, T)
            q, g = lk(im, G[i], q0, q0)
            g &= np.linalg.norm((q - q0)[:, 0], axis=1) < 30
            j = np.nonzero(g)[0]
            O.append(np.c_[np.full(len(j), i), m0 + j, q[g][:, 0]])
        m0 += len(p)
    O, X = np.concatenate(O), np.concatenate(Xk)
    R, T = np.array(V.R), np.array(V.t)
    fi, pj, xy, nx = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2:], len(X)

    def miss(P, X, fi, pj, xy, slopes=False):
        p, x, Rf = P[fi], X[pj], R[fi]
        c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
        W = np.c_[c * x[:, 0] - s * x[:, 1] + p[:, 0], s * x[:, 0] + c * x[:, 1] + p[:, 1], x[:, 2]]
        q = np.einsum("nij,nj->ni", Rf, W) + T[fi]
        z = q[:, 2:3]
        u = q[:, :2] / z
        r2 = (u**2).sum(1, keepdims=True)
        e = u * (1 + V.k1 * r2) * V.f + V.c - xy
        if not slopes:
            return e
        U = V.f * ((1 + V.k1 * r2)[..., None] * np.eye(2) + 2 * V.k1 * u[:, :, None] * u[:, None, :])
        D = np.concatenate([np.eye(2)[None] / z[..., None], -(u / z)[:, :, None]], 2)
        A = np.matmul(np.matmul(U, D), Rf)
        dt = np.c_[-s * x[:, 0] - c * x[:, 1], c * x[:, 0] - s * x[:, 1]]
        JP = np.concatenate([A[:, :, :2], np.einsum("nij,nj->ni", A[:, :, :2], dt)[:, :, None]], 2)
        Rz = np.zeros((len(p), 3, 3))
        Rz[:, 0, 0] = Rz[:, 1, 1] = c
        Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 2, 2] = -s, s, 1
        return e, JP, A @ Rz

    k3 = np.arange(n) * 3
    for tol in (30, 10, 4, 2.5):
        for it in range(6):
            if it % 3 == 0:
                keep = np.linalg.norm(miss(P, X, fi, pj, xy), axis=1) < tol
                cnt = np.bincount(pj[keep], minlength=nx)
                keep &= ((cnt >= 8) & (cnt > 0.35 * np.bincount(pj, minlength=nx)))[pj]
                a, b, o = fi[keep], pj[keep], xy[keep]
                if len(a) < 6 * n:
                    return P, X, np.bincount(a, minlength=n), float("nan"), (a, b, o, X)
            e, JP, JX = miss(P, X, a, b, o, True)
            w = 1 / np.sqrt(1 + (e**2).sum(1))
            JPw, JXw, ew = JP * w[:, None, None], JX * w[:, None, None], e
            Hp, gp = np.zeros((n, 3, 3)), np.zeros((n, 3))
            np.add.at(Hp, a, np.einsum("nki,nkj->nij", JP, JPw))
            np.add.at(gp, a, np.einsum("nki,nk->ni", JPw, ew))
            Hx = np.tile(
                np.diag([1e-6, 1e-6, 4e-3]), (nx, 1, 1)
            )  # heights lean softly towards the first guess
            gx = np.c_[np.zeros((nx, 2)), 4e-3 * (X[:, 2] + H0)]
            np.add.at(Hx, b, np.einsum("nki,nkj->nij", JX, JXw))
            np.add.at(gx, b, np.einsum("nki,nk->ni", JXw, ew))
            Hp += np.diag([1e-6, 1e-6, 1e-2])
            W = np.zeros((n * nx, 3, 3))
            np.add.at(W, a * nx + b, np.einsum("nki,nkj->nij", JP, JXw))
            W = W.reshape(n, nx, 3, 3).transpose(0, 2, 1, 3).reshape(3 * n, 3 * nx)
            Hi = np.linalg.inv(Hx + 1e-9 * np.eye(3))
            Y = np.einsum("rxi,xij->rxj", W.reshape(3 * n, nx, 3), Hi).reshape(3 * n, 3 * nx)
            S = -(Y @ W.T)
            for q in range(3):
                for r in range(3):
                    S[k3 + q, k3 + r] += Hp[:, q, r]
            S[np.arange(3), np.arange(3)] += 1e9  # the body's own zero is where it is in the first frame
            dp = np.linalg.solve(S, -(gp.ravel() - Y @ gx.ravel())).reshape(n, 3)
            dx = -np.einsum("nij,nj->ni", Hi, gx + (W.T @ dp.ravel()).reshape(nx, 3))
            P, X = P + dp, X + dx
    e = np.linalg.norm(miss(P, X, a, b, o), axis=1)
    cnt = np.bincount(a, minlength=n)
    return bridge(P, np.nonzero(cnt < 5)[0]), X[np.unique(b)], cnt, float(np.median(e)), (a, b, o, X)


def halves(V, P, seen):
    """the places worked out twice more, each time from one half of the points, which share nothing but the phone's place"""
    a, b, xy, X = seen
    R, T, n = np.array(V.R), np.array(V.t), len(P)
    out = []
    order = np.random.default_rng(1).permutation(int(b.max()) + 1)
    for half in (0, 1):
        k = order[b] % 2 == half
        fi, x, o, p = a[k], X[b[k]], xy[k], P.copy()
        for _ in range(6):
            c, s = np.cos(p[fi, 2]), np.sin(p[fi, 2])
            W = np.c_[c * x[:, 0] - s * x[:, 1] + p[fi, 0], s * x[:, 0] + c * x[:, 1] + p[fi, 1], x[:, 2]]
            q = np.einsum("nij,nj->ni", R[fi], W) + T[fi]
            z = q[:, 2:3]
            u = q[:, :2] / z
            g = 1 + V.k1 * (u**2).sum(1, keepdims=True)
            e = u * g * V.f + V.c - o
            D = np.concatenate([np.eye(2)[None] / z[..., None], -(u / z)[:, :, None]], 2) * V.f * g[..., None]
            A = D @ R[fi]
            dt = np.c_[-s * x[:, 0] - c * x[:, 1], c * x[:, 0] - s * x[:, 1]]
            J = np.concatenate([A[:, :, :2], np.einsum("nij,nj->ni", A[:, :, :2], dt)[:, :, None]], 2)
            w = 1 / np.sqrt(1 + (e**2).sum(1))
            Hm, gm = np.tile(np.diag([1e-6, 1e-6, 1e-2]), (n, 1, 1)), np.zeros((n, 3))
            np.add.at(Hm, fi, np.einsum("nki,nkj->nij", J, J * w[:, None, None]))
            np.add.at(gm, fi, np.einsum("nki,nk->ni", J * w[:, None, None], e))
            p = p - np.linalg.solve(Hm, gm[..., None])[..., 0]
        few = np.bincount(fi, minlength=n) < 4
        out.append(bridge(p, np.nonzero(few)[0]))
    return out
