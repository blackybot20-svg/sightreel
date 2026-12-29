"""Where a shot comes from: which film, from which second, how fast, backwards or not, mirrored, turned, zoomed."""

import os
from collections import namedtuple

import numpy as np

from ..latest import resolve
from ..util import die
from ..video import Video

try:
    import cv2
except ImportError:
    cv2 = None


class Source(namedtuple("Source", "start end film at speed mirrored zoom turn sure next_best way")):
    """start, end: the shot, in the edit. film, at: the picture seen first in the shot is at this second of this film. speed: minus
    is backwards. sure: how well the moving parts agree (0 to 1), next_best: the same for the best other place in any film; the two
    have to be well apart. way: 3x3, pixels of the edit to pixels of the film"""

    __slots__ = ()

    def __repr__(self):
        a = f"{self.start:7.2f} to {self.end:.2f}  "
        if not self.film:
            return a + "from none of these films"
        good = "clear" if self.sure > 0.25 and self.sure > 1.3 * self.next_best else "UNSURE, look"
        way = " backwards" if self.speed < 0 else ""
        return (
            f"{a}{self.film} from {self.at:.2f} s, {abs(self.speed):.3g}x{way}{', mirrored' if self.mirrored else ''},"
            f" zoom {self.zoom:.2f}, turned {self.turn:.0f}°   {good} ({self.sure:.2f}, next {self.next_best:.2f})"
        )


def _grey(v, ids, w, h):
    step = int(ids[1] - ids[0]) if len(ids) > 1 else 1
    G = np.zeros((len(ids), h, w), np.uint8)
    for j, (_, f) in enumerate(v.stream(int(ids[0]), int(ids[-1]) + 1, w, h, step=step)):
        if j < len(G):
            G[j] = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    return G


def _even(X):
    """light and contrast taken out of small pictures"""
    X = X.astype(np.float32)
    n = len(X)
    Y = np.stack([x - cv2.GaussianBlur(x, (0, 0), 6) for x in X])
    s = np.sqrt(np.stack([cv2.GaussianBlur(y * y, (0, 0), 6) for y in Y])) + 4
    return (Y / s).reshape(n, -1)


def source(edit, films, shots=None, speeds=(0.2, 5.0), proof=None):
    """edit: a film; films: the ones its shots may come from; shots: [(start, end)], or the cuts found by itself.
    Gives one Source for every shot (film None: from none of them). proof: a picture, three moments of every shot, each beside the
    film's frame laid into the same view"""
    if cv2 is None:
        die("the lab needs two more packages: pip install 'sightreel[lab]'")
    got = _source(edit, films, shots, speeds)
    if proof:
        _proof(edit, films, got, proof)
    return got


def _proof(edit, films, got, path):
    from PIL import Image, ImageDraw

    from ..util import font

    e, V = Video(resolve(str(edit))), {}
    for p in films:
        v = Video(resolve(str(p)))
        V[os.path.basename(v.path)] = v
    w, h = 244, round(244 * e.H / e.W)
    f, page = font(12), Image.new("RGB", (6 * (w + 2), len(got) * (h + 18)), (18, 20, 26))
    d = ImageDraw.Draw(page)
    small = np.diag([e.W / w, e.H / h, 1.0])
    for n, s in enumerate(got):
        y = n * (h + 18)
        d.text((4, y + 2), f"{n + 1}  {s!r}".replace("  ", " "), fill=(255, 215, 90), font=f)
        for c, q in enumerate((0.15, 0.5, 0.85)):
            t = s.start + q * (s.end - s.start)
            i = e.at(t)
            page.paste(Image.fromarray(e.grab([i], w, h)[0][1]), (2 * c * (w + 2), y + 18))
            if s.film:
                v = V[s.film]
                g = v.grab([v.at(max(0.0, s.at + s.speed * (e.pts[i] - s.start) + 0.4 / v.fps))], v.W, v.H)[
                    0
                ][1]
                g = cv2.warpPerspective(
                    g, s.way @ small, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
                page.paste(Image.fromarray(g), ((2 * c + 1) * (w + 2), y + 18))
    page.save(path)


def _source(edit, films, shots, speeds):
    e = Video(resolve(str(edit)))
    V = [Video(resolve(str(p))) for p in films]
    found = shots is None
    if found:
        cuts = _cuts(e)
        c = [0.0, *cuts, e.dur]
        shots = [(a, b) for a, b in zip(c, c[1:]) if b - a > 0.12]
    size = lambda v, m: (
        max(2, round(v.W * min(1, m / max(v.W, v.H)))),
        max(2, round(v.H * min(1, m / max(v.W, v.H)))),
    )
    sift = cv2.SIFT_create(900, contrastThreshold=0.02)
    # one shelf with the look of all films, about two pictures a second (at most 400 in all)
    gap = max(0.5, sum(v.dur for v in V) / 400)
    D, P, who, look = [], [], [], []
    for k, v in enumerate(V):
        w, h = size(v, 640)
        ids = np.arange(0, v.n, max(1, round(gap * v.fps)))
        for i, g in zip(ids, _grey(v, ids, w, h)):
            kp, d = sift.detectAndCompute(g, None)
            if d is not None:
                D.append(d)
                P.append(np.float32([q.pt for q in kp]))
                who.append(np.full(len(kp), len(look)))
            look.append((k, int(i)))
    D, P, who = np.concatenate(D), np.concatenate(P), np.concatenate(who)
    shelf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    shelf.add([D])
    shelf.train()
    small = {}

    def tiny(k):
        if k not in small:
            w, h = size(V[k], 320)
            small[k] = _grey(V[k], np.arange(V[k].n), w, h), V[k].pts
        return small[k]

    ew, eh = size(e, 640)

    def solve(a, b):
        ia, ib = e.at(a + 1e-4), e.at(b - 1e-4)
        pick = np.unique(np.linspace(ia + (ib - ia) * 0.1, ib - (ib - ia) * 0.1, 5).round().astype(int))
        got = dict(e.grab([int(q) for q in pick], ew, eh))
        cand = []
        for i in pick:
            for flip in (False, True):
                g = cv2.cvtColor(got[int(i)], cv2.COLOR_RGB2GRAY)
                g = g[:, ::-1].copy() if flip else g
                kp, d = sift.detectAndCompute(g, None)
                if d is None or len(kp) < 8:
                    continue
                p = np.float32([q.pt for q in kp])
                m = shelf.knnMatch(d, k=12)
                pairs = [
                    (q.queryIdx, q.trainIdx)
                    for r in m
                    for q in r
                    if q.distance < 0.9 * r[-1].distance or len(r) < 12
                ]
                if len(pairs) < 8:
                    continue
                pairs = np.array(pairs)
                votes = np.bincount(who[pairs[:, 1]], minlength=len(look))
                for j in np.argsort(-votes)[:4]:
                    on = pairs[who[pairs[:, 1]] == j]
                    if len(on) < 8:
                        continue
                    H, inl = cv2.estimateAffinePartial2D(
                        p[on[:, 0]], P[on[:, 1]], method=cv2.RANSAC, ransacReprojThreshold=4
                    )
                    if H is not None and inl.sum() >= 7 and 0.08 < np.hypot(H[0, 0], H[1, 0]) < 8:
                        H2, i2 = (
                            cv2.findHomography(p[on[:, 0]], P[on[:, 1]], cv2.RANSAC, 3)
                            if inl.sum() > 25
                            else (None, None)
                        )
                        if H2 is not None and i2.sum() > 1.1 * inl.sum():
                            H, inl = H2, i2
                        else:
                            H = np.r_[H, [[0, 0, 1]]]
                        cand.append((int(inl.sum()), look[j][0], flip, H, int(i)))
        cand.sort(key=lambda c: -c[0])
        tried, best = {}, []
        for n, k, flip, H, _ in cand:
            if len(tried.setdefault((k, flip), [])) >= 3 or n < 0.25 * cand[0][0]:
                continue
            tried[k, flip].append(1)
            best += _when(e, (ia, ib), tiny(k), H, flip, size(V[k], 640), (ew, eh), speeds, k)
        best.sort(key=lambda q: -q[0])
        if not best:
            return Source(a, b, None, None, None, None, None, None, 0.0, 0.0, None), None
        s, at, sp, k, flip, H = best[0]
        other = [
            q[0]
            for q in best[1:]
            if q[3] != k or q[4] != flip or abs(q[1] - at) > 0.35 or abs(q[2] - sp) > 0.25 * abs(sp)
        ]
        se, sv = ew / e.W, size(V[k], 640)[0] / V[k].W
        F = np.array([[-1, 0, ew - 1], [0, 1, 0], [0, 0, 1.0]]) if flip else np.eye(3)
        way = np.diag([1 / sv, 1 / sv, 1]) @ H @ F @ np.diag([se, se, 1])
        zoom, turn = (
            1 / np.sqrt(abs(np.linalg.det(H[:2, :2]))) * sv / se,
            np.degrees(np.arctan2(H[1, 0], H[0, 0])),
        )
        s = Source(a, b, os.path.basename(V[k].path), round(at, 3), round(sp, 3), flip, round(float(zoom), 3), round(float(turn), 1),
                   round(s, 3), round(max(other, default=0.0), 3), way)  # fmt: skip
        return s, (k, flip, H, size(V[k], 640))

    if not found:
        return [solve(a, b)[0] for a, b in shots]

    def reach(s, how, lo, hi):
        """from where to where one line tells the edit: every frame has to look more like its own film frame than like others"""
        k, flip, H, vs = how
        pts = tiny(k)[1]

        def along(t):
            q = s.at + s.speed * (t - s.start)
            return np.clip(np.searchsorted(pts, q - 0.02), 0, len(pts) - 1), (q > -0.04) & (
                q < pts[-1] + 0.04
            )

        got = _agree(e, (e.at(lo + 1e-4), e.at(hi - 1e-4)), tiny(k), H, flip, vs, (ew, eh), along)
        if got is None:
            return s.start, s.end
        c, t = got
        mid = c[(t >= s.start) & (t < s.end)]
        c = c - max(0.03, 0.4 * float(np.quantile(mid, 0.7)) if len(mid) else 0.1)
        best, run, a = (0.0, 0, 0), 0.0, 0
        for j, q in enumerate(c):
            if run <= 0:
                run, a = 0.0, j
            run += q
            best = max(best, (run, a, j + 1))
        _, a, b = best
        if b - a < 3:
            return s.start, s.end
        ends = [lo, hi, *cuts]
        snap = lambda x: next(
            (q for q in sorted(ends, key=lambda q: abs(q - x)) if abs(q - x) < 0.13), float(x)
        )
        return snap(t[a]), snap(t[b] if b < len(t) else hi)

    # the longest piece first; how far its line reaches says where the shot really begins and ends
    left, done = list(shots), []
    while left and len(done) < 200:
        p = max(left, key=lambda q: q[1] - q[0])
        left.remove(p)
        s, how = solve(*p)
        if how and s.sure > 0.15:
            lo = max([d.end for d in done if d.end <= s.start + 0.01], default=0.0)
            hi = min([d.start for d in done if d.start >= s.end - 0.01], default=e.dur)
            a, b = reach(s, how, lo, hi)
            s = s._replace(start=a, end=b, at=round(s.at + s.speed * (a - s.start), 3))
            rest = []
            for q in [*left, p]:
                rest += [(q[0], min(q[1], a)), (max(q[0], b), q[1])]
            left = [q for q in rest if q[1] - q[0] > 0.2]
            grew = b - a > 1.2 * (p[1] - p[0])
            if (
                grew
                or b - a < 0.6 * (p[1] - p[0])
                and not (p[0] - 0.01 <= a and b <= p[1] + 0.01 and s.sure > 0.35)
            ):
                s = _again(solve, a, b, s)
        done.append(s)
    return sorted(done, key=lambda q: q.start)


def _again(solve, a, b, s):
    """the part that belongs together, solved by itself"""
    r = solve(a, b)[0]
    return r if r.film and r.sure > s.sure else s


def _cuts(e):
    """every place that could be a cut. Too many is fine: pieces of one shot find together again"""
    from .film import Film

    f = Film(e.path)
    return [c for c in f.cuts if 0.1 < c < e.dur - 0.1]


def _agree(e, span, kept, H, flip, vs, es, along=None):
    """the pictures laid over each other: how alike every frame of the shot and every frame of the film are, by what moves only"""
    G, _ = kept
    gh, gw = G.shape[1:]
    ids = np.arange(
        span[0], span[1] + 1, max(1, round((span[1] - span[0] + 1) / (90 if along is None else 400)))
    )
    E = _grey(e, ids, *es)
    if flip:
        E = E[:, :, ::-1]
    S = np.diag([gw / vs[0], gh / vs[1], 1]) @ H
    # a grid of 96 x 54 points of the film, only where the shot covers it
    A = np.stack([cv2.warpPerspective(x, S, (gw, gh), flags=cv2.INTER_AREA) for x in E])
    on = (
        cv2.erode(cv2.warpPerspective(np.full(E.shape[1:], 255, np.uint8), S, (gw, gh)), np.ones((9, 9)))
        > 200
    )
    on[:2] = on[-2:] = on[:, :2] = on[:, -2:] = False
    if on.sum() < 200:
        return None
    y, x = np.nonzero(on)
    y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
    q = min(1.0, 90 / max(y1 - y0, x1 - x0))
    cut = lambda X: np.stack(
        [cv2.resize(z[y0:y1, x0:x1], None, fx=q, fy=q, interpolation=cv2.INTER_AREA) for z in X]
    )
    o = (
        cv2.resize(
            on[y0:y1, x0:x1].astype(np.uint8), None, fx=q, fy=q, interpolation=cv2.INTER_NEAREST
        ).ravel()
        > 0
    )
    if along is not None:  # only the film's frames along one line, and a few more to know what stays the same
        i, there = along(e.pts[ids])
        b = _even(cut(np.concatenate([G[i], G[:: max(1, len(G) // 40)]])))[:, o]
        a, usual = _even(cut(A))[:, o], np.median(b[len(i) :], 0)
        a, b = a - usual, b - usual
        a, b = (z / np.maximum(np.linalg.norm(z, axis=1), 1e-3)[:, None] for z in (a, b))
        other = a @ b[len(i) :].T
        return np.where(there, (a * b[: len(i)]).sum(1) - np.quantile(other, 0.8, axis=1), -0.5), e.pts[ids]
    a, b = _even(cut(A))[:, o], _even(cut(G))[:, o]
    # what stays the same says nothing about the time
    a, b = a - np.median(a, 0), b - np.median(b, 0)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    C = (a @ b.T) / np.maximum(na[:, None], np.median(na) * 0.5) / np.maximum(nb[None], np.median(nb) * 0.5)
    return C, e.pts[ids]


def _when(e, span, kept, H, flip, vs, es, speeds, k):
    """which straight line of film time against shot time fits best"""
    got = _agree(e, span, kept, H, flip, vs, es)
    if got is None:
        return []
    C, te = got
    te, tv = te - te[0], kept[1]
    dt = float(np.median(np.diff(tv)))
    sp = np.geomspace(*speeds, 90)
    starts = np.arange(0, len(tv))
    res = []

    def score(at, s):
        f = (at + s * te - tv[0]) / dt
        ok = (f >= -0.5) & (f <= len(tv) - 0.5)
        if ok.mean() < 0.95:
            return -1.0
        lo = np.clip(np.floor(f).astype(int), 0, len(tv) - 1)
        hi, w = np.clip(lo + 1, 0, len(tv) - 1), np.clip(f - lo, 0, 1)
        r = np.arange(len(te))
        return float(
            (np.maximum(C[r, lo], C[r, hi]) * 0.5 + 0.5 * (C[r, lo] * (1 - w) + C[r, hi] * w)).mean()
        )

    r = np.arange(len(te))[:, None]
    for s in np.r_[sp, -sp]:
        f = starts[None] + (s * te / dt)[:, None]
        i = np.round(f).astype(int)
        ok = (i >= 0) & (i < len(tv))
        y = np.where(ok, C[r, np.clip(i, 0, len(tv) - 1)], 0).mean(0)
        y[ok.mean(0) < 0.95] = -1
        for _ in range(2):
            j = int(np.argmax(y))
            res.append((float(y[j]), float(tv[j]), float(s)))
            y[max(0, j - int(0.3 / dt)) : j + int(0.3 / dt) + 1] = -1
    res.sort(key=lambda q: -q[0])
    keep = []
    for _, at, s in res[:60]:
        if any(abs(at - q[1]) < 0.35 and abs(s - q[2]) < 0.25 * abs(s) for q in keep) or len(keep) > 5:
            continue
        best = (score(at, s), at, s)
        for da, ds in ((dt, 0.03), (dt / 2, 0.012), (dt / 5, 0.004), (dt / 10, 0.002)):
            for _ in range(12):
                near = [
                    (
                        score(best[1] + x * da, best[2] * (1 + z * ds)),
                        best[1] + x * da,
                        best[2] * (1 + z * ds),
                    )
                    for x in (-2, -1, 0, 1, 2)
                    for z in (-2, -1, 0, 1, 2)
                ]
                top = max(near)
                if top[0] <= best[0] + 1e-6:
                    break
                best = top
        keep.append((*best, k, flip, H))
    return keep
