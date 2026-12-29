"""Following a whole pen, not two spots on it: every pixel of the part that shows helps to measure its place and lean."""

import math
import tempfile

import numpy as np

from .pen import soft


def sample(g, x, y):
    """picture values between the pixels, and which points lie inside"""
    h, w = g.shape
    ok = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = y.astype(np.int32), x.astype(np.int32)
    fy, fx = (y - i).astype(np.float32), (x - j).astype(np.float32)
    k = i * w + j
    q = g.ravel()
    top = q[k] * (1 - fx) + q[k + 1] * fx
    return top * (1 - fy) + (q[k + w] * (1 - fx) + q[k + w + 1] * fx) * fy, ok


def shrink(g, k):
    """k times smaller, by averaging"""
    h, w = (n // k * k for n in g.shape)
    return g[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3)) if k > 1 else g


def easy(n):
    """the next number that a Fourier transform is quick with"""
    while True:
        k = n
        for q in (2, 3, 5):
            while k % q == 0:
                k //= q
        if k == 1:
            return n
        n += 1


class Stick:
    """a stiff piece of the picture. a pose is its middle (x, y), its angle and the log of its size"""

    def __init__(self, g, x0, y0, x1, y1, wide):
        self.long = math.hypot(x1 - x0, y1 - y0)
        self.wide = wide
        pad = 0.35 * wide
        step = max(1.0, math.sqrt(self.long * wide * 1.5 / 4000))
        u, v = np.meshgrid(
            np.arange(-pad - self.long / 2, self.long / 2 + 0.1, step),
            np.arange(-wide / 2 - pad, wide / 2 + pad + 0.1, step),
        )
        self.u, self.v = u.ravel().astype(np.float32), v.ravel().astype(np.float32)
        self.pose = np.array([(x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0), 0.0])
        self.look = self.grab(g, self.pose)[0]
        self.trust = np.ones(len(self.u), np.float32)

    def grab(self, g, p):
        c, s = math.cos(p[2]) * math.exp(p[3]), math.sin(p[2]) * math.exp(p[3])
        return sample(g, p[0] + c * self.u - s * self.v, p[1] + s * self.u + c * self.v)

    def ends(self, p):
        c = np.array([math.cos(p[2]), math.sin(p[2])]) * math.exp(p[3]) * self.long / 2
        return p[:2] - c, p[:2] + c

    def match(self, g, p, look=None):
        a, ok = self.grab(g, p)
        if ok.sum() < 20:
            return -1.0
        w = self.trust[ok] / self.trust[ok].sum()
        a, b = a[ok], (self.look if look is None else look)[ok]
        a, b = a - w @ a, b - w @ b
        return float((w * a) @ b / math.sqrt((w * a) @ a * ((w * b) @ b) + 1e-9))

    def fit(self, g, p, look=None, lock=0.3, turns=20):
        """least squares on all pixels at once: place, turn and size, finer than a pixel"""
        look = self.look if look is None else look
        p = p.copy()
        slopes = np.gradient(g, axis=(1, 0))
        far = max(np.abs(self.u).max(), 1)
        for _ in range(turns):
            a, ok = self.grab(g, p)
            if ok.sum() < 20:
                return p, -1.0
            c, s, k = math.cos(p[2]), math.sin(p[2]), math.exp(p[3])
            u, v = k * self.u, k * self.v
            x, y = c * u - s * v, s * u + c * v
            dx, dy = (sample(q, p[0] + x, p[1] + y)[0] for q in slopes)
            d = np.stack([dx, dy, dy * x - dx * y, dx * x + dy * y], 1)
            b = look[ok] - look[ok].mean()
            gain = np.clip((a[ok] - a[ok].mean()) @ b / (b @ b + 1e-6), 0.4, 2.5)
            r = a[ok].mean() + gain * (look - look[ok].mean()) - a
            m = 1.4826 * np.median(np.abs(r[ok])) + 1
            w = ok * self.trust / (1 + (r / (2.5 * m)) ** 2)
            d = d - w @ d / (w.sum() + 1e-6)
            A = (d * w[:, None]).T @ d
            k = np.array([0, 0, 0, lock * A[2, 2] + 1e-3])
            q = np.linalg.solve(A + np.diag(k) + 1e-6 * np.trace(A) * np.eye(4), d.T @ (w * r) - k * p[3])
            q = np.clip(q, [-4, -4, -0.08, -0.03], [4, 4, 0.08, 0.03])
            p += q
            if abs(q[0]) + abs(q[1]) + far * (abs(q[2]) + abs(q[3])) < 0.01:
                break
        return p, self.match(g, p, look)

    def slides(self, g, p, look, far):
        """how likely the pen is slid along itself by each step of far. a plain pen looks the same all along, so
        what tells is where it stops: from its end on every stripe across it must look like pen, beyond it like anything"""
        c, s, size = math.cos(p[2]), math.sin(p[2]), math.exp(p[3])
        us, vs = np.unique(self.u), np.unique(self.v)
        q = look.reshape(len(vs), len(us))
        mid = np.abs(vs) < 0.42 * self.wide
        q, v = q[mid], vs[mid]
        end = -self.long / 2
        x = np.arange(end + 0.12 * self.wide, min(end + 1.8 * self.wide, self.long / 2), 1.0)  # on the pen
        pen = np.stack([np.interp(x, us, r) for r in q])
        out = np.arange(
            end - 1.2 * self.wide, end - 0.08 * self.wide, 1.0
        )  # beyond it, held against its first stripes
        lip = np.stack([np.interp(np.full(len(out), end + 0.3 * self.wide), us, r) for r in q])
        want = np.concatenate([lip, pen], 1)
        u = np.concatenate([out, x])[None, None, :] + far[:, None, None]
        a, ok = sample(
            g, p[0] + size * (c * u - s * v[None, :, None]), p[1] + size * (s * u + c * v[None, :, None])
        )
        on = pen.shape[1]
        d = a - want[None]
        d = d - np.median(d[len(far) // 2, :, -on:])  # the light may change
        e = np.sqrt((d * d * ok).mean(1))
        n = np.percentile(e[:, -on:], 25) + 1.5
        z = np.clip(1.2 - 0.5 * (e / n) ** 2, -4, 1.2)
        ends = (z[:, -on:].sum(1) - z[:, :-on].sum(1)) / 3
        # print, rings and clips tell more surely than the end, where there are any
        k = max(1, len(self.u) // 1500)
        m = (np.abs(self.v) < 0.5 * self.wide) & (self.u > end)
        m &= np.arange(len(m)) % k == 0
        u, v = self.u[m][None] + far[:, None], self.v[m][None]
        a, ok = sample(g, p[0] + size * (c * u - s * v), p[1] + size * (s * u + c * v))
        b = look[m][None]
        w = ok / (ok.sum(1, keepdims=True) + 1e-9)
        a, b = a - (w * a).sum(1, keepdims=True), b - (w * b).sum(1, keepdims=True)
        same = (w * a * b).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1) + 1e-6)
        return ends + 100 * same


class Finder:
    """where in a frame could the pen be? a matching search over place and angle that looks at the pen alone, not at what is behind it"""

    TURNS = np.radians(np.arange(-15, 15.1, 5.0))

    def __init__(self, g, stick, pose):
        self.k = max(1, round(stick.long / 60))
        pad = 0.35 * stick.wide
        self.half = stick.long / 2 + pad + stick.wide / 2 + 2
        m = math.ceil(self.half / self.k)
        y, x = np.mgrid[-m : m + 1, -m : m + 1] * float(self.k)
        small = shrink(g, self.k)
        self.m, self.angle, self.parts = m, pose[2], []
        c, s = math.cos(pose[2]), math.sin(pose[2])
        off = (self.k - 1) / 2
        for a in self.TURNS:
            xr, yr = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
            t = sample(small, (pose[0] + xr - off) / self.k, (pose[1] + yr - off) / self.k)[0]
            u, v = c * xr + s * yr, -s * xr + c * yr
            mask = (
                (u > -stick.long / 2 - pad) & (u < stick.long / 2) & (np.abs(v) < stick.wide / 2 + pad)
            ).astype(np.float32)
            t = (t - (t * mask).sum() / mask.sum()) * mask
            self.parts.append((a, t, mask, float((t * t).sum()), float(mask.sum())))

    def places(self, g, mid, reach, most=5, lean=None):
        """rows of match, x, y, angle. lean: look only near this angle, unless nothing there fits well"""
        k, m = self.k, self.m
        r = int((reach + self.half) / k) + 1
        small = shrink(g, k) if g.shape[0] > 2 * k else g
        off = (k - 1) / 2
        cx, cy = int(round((mid[0] - off) / k)), int(round((mid[1] - off) / k))
        h, w = small.shape
        yy, xx = (np.clip(np.arange(c - r, c + r + 1), 0, n - 1) for c, n in ((cy, h), (cx, w)))
        z = small[np.ix_(yy, xx)].astype(np.float64)
        z = z - z.mean()
        n = 2 * r + 1
        size = (easy(n), easy(n))
        F, F2 = np.fft.rfft2(z, size), np.fft.rfft2(z * z, size)
        back = lambda q: np.fft.irfft2(q, size)[: n - 2 * m, : n - 2 * m]
        out = []
        parts = self.parts
        if lean is not None:
            parts = [q for q in parts if abs(self.angle + q[0] - lean) < math.radians(7.6)] or parts
        for a, t, mask, tt, cnt in parts:
            T, M = np.conj(np.fft.rfft2(t, size)), np.conj(np.fft.rfft2(mask, size))
            q = back(F2 * M) - back(F * M) ** 2 / cnt
            s = back(F * T) / np.sqrt(np.maximum(q, 1e-3 * cnt) * tt + 1e-9)
            for _ in range(most):
                y, x = np.unravel_index(s.argmax(), s.shape)
                out.append((s[y, x], (x + m - r + cx) * k + off, (y + m - r + cy) * k + off, self.angle + a))
                s[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = -1
        out.sort(reverse=True)
        if len(parts) < len(self.parts) and out[0][0] < 0.75:
            return self.places(g, mid, reach, most)
        return np.array(out[:14])


def road(t, cand, pins, wide):
    """the smoothest way through every frame's candidates (Viterbi). pins: frame -> (x, y) known for sure"""
    pin = lambda i: 30 * np.minimum(1, np.hypot(*(cand[i][:, 1:3] - pins[i]).T) / 2) if i in pins else 0
    cost, back = -8 * cand[0][:, 0] + pin(0), [None]
    for i in range(1, len(cand)):
        a, b = cand[i], cand[i - 1]
        dt = min(4, max(0.25, (t[i] - t[i - 1]) * 30))
        d = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2]) / (wide * 0.5 + 1.5) / dt
        turn = np.abs(a[:, None, 3] - b[None, :, 3]) / 0.1
        c = cost[None] + np.minimum(d**2, 6) + 0.5 * np.minimum(turn**2, 3)
        back.append(c.argmin(1))
        cost = c.min(1) - 8 * a[:, 0] + pin(i)
    j, out = int(cost.argmin()), []
    for i in range(len(cand) - 1, -1, -1):
        out.append([*cand[i][j, 1:4], 0.0])
        j = int(back[i][j]) if i else 0
    return np.array(out[::-1])


def tint(f, pen):
    """the mix of red, green and blue in which this pen stands out best from what is around it"""
    x0, y0, x1, y1, wide = pen
    q = np.array([x1 - x0, y1 - y0])
    long = float(np.hypot(*q))
    q = q / long
    r = int(1.5 * wide + 0.6 * long)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ya, xa = max(0, int(cy - long / 2 - r)), max(0, int(cx - long / 2 - r))
    z = f[ya : int(cy + long / 2 + r), xa : int(cx + long / 2 + r)].astype(np.float32)
    y, x = np.mgrid[: z.shape[0], : z.shape[1]]
    u = (x + xa - x0) * q[0] + (y + ya - y0) * q[1]
    v = np.abs(-(x + xa - x0) * q[1] + (y + ya - y0) * q[0])
    on = z[(u > 0.2 * wide) & (u < long) & (v < 0.35 * wide)]
    off = z[((v > 0.75 * wide) | (u < -0.3 * wide)) & (u < 0.8 * long)]
    luma = np.array([0.299, 0.587, 0.114])
    if len(on) < 20 or len(off) < 50:
        return luma
    S = np.cov(on.T) + np.cov(off.T) + 60 * np.eye(3)
    w = np.linalg.solve(S, on.mean(0) - off.mean(0))
    w = w / (np.abs(w).sum() + 1e-9)
    far = lambda k: abs((on.mean(0) - off.mean(0)) @ k) / math.sqrt(k @ S @ k)
    return w if far(w) > 1.25 * far(luma) else luma


def settle(t, P, piece, corner, stick, look, pins):
    """put right the frames in which the pen was found too far up or down along itself"""
    far = np.arange(-1.6 * stick.wide - 2, 1.6 * stick.wide + 2.1, 1.0)
    S = np.stack([stick.slides(piece[i].astype(np.float32), P[i], look[i], far) for i in range(len(P))])
    for i in pins:
        S[i] -= 30 * np.minimum(1, np.abs(far) / 3)
    ax = np.stack([np.cos(P[:, 2]), np.sin(P[:, 2])], 1)
    at = P[:, :2] + corner
    cost, back = -S[0], [None]
    for i in range(1, len(P)):
        dt = min(4, max(0.25, (t[i] - t[i - 1]) * 30))
        went = float((at[i] - at[i - 1]) @ ax[i])
        d = (went + far[:, None] - far[None]) / (stick.wide * 0.25 + 1) / dt
        c = cost[None] + np.minimum(d**2, 30)
        back.append(c.argmin(1))
        cost = c.min(1) - S[i]
    j, out = int(cost.argmin()), np.zeros(len(P))
    for i in range(len(P) - 1, -1, -1):
        out[i] = far[j]
        j = int(back[i][j]) if i else 0
    Q = P.copy()
    Q[:, :2] += ax * out[:, None]
    return Q


def shelf(shape, room):
    """space for that many small pictures: in memory, or in a file that deletes itself when they need more than room bytes"""
    if 2 * math.prod(shape) <= room:
        return np.zeros(shape, np.float16)
    return np.memmap(tempfile.TemporaryFile(), np.float16, "w+", shape=shape)


def track(frames, t, pen, also=(), rounds=3, lock=0.3, room=6e8):
    """frames: a function that gives the rgb frames afresh each time it is called, one for each time in t.
    pen: x0, y0 (the end that shows), x1, y1 (as far down as it shows) and its width, on the first frame;
    also: (time, x0, y0, x1, y1) for places given by hand. returns the two ends in every frame and how well each frame matched
    """
    n = len(t)
    x0, y0, x1, y1, wide = pen
    a0 = math.atan2(y1 - y0, x1 - x0)
    pins = {0: np.array([(x0 + x1) / 2, (y0 + y1) / 2, a0, 0.0])}
    for q in also:
        a = math.atan2(q[4] - q[2], q[3] - q[1])
        a = a0 + (a - a0 + math.pi) % (2 * math.pi) - math.pi
        pins[int(np.argmin(np.abs(t - q[0])))] = np.array([(q[1] + q[3]) / 2, (q[2] + q[4]) / 2, a, 0.0])
    order = sorted(pins)
    stick, finders, looks, mix = None, {}, {}, None
    mono = lambda f: soft((f.astype(np.float32) @ mix).astype(np.float32))
    for i, f in enumerate(frames()):
        if i in pins:
            if mix is None:
                mix = tint(f, pen).astype(np.float32)
            g = mono(f)
            if stick is None:
                stick = Stick(g, x0, y0, x1, y1, wide)
            else:
                p, m = stick.fit(g, pins[i], lock=0.5)
                if m > 0.6 and np.hypot(*(p - pins[i])[:2]) < 0.4 * wide + 2:
                    pins[i] = p
            v = stick.grab(g, pins[i])[0]
            looks[i] = (v - v.mean()) * (stick.look.std() / (v.std() + 1e-6)) + stick.look.mean()
            finders[i] = Finder(g, stick, pins[i])
        if i >= order[-1]:
            break
    # 1. the likely places in every frame, then one road through them
    guess = lambda i: np.array([np.interp(i, order, [pins[k][j] for k in order]) for j in (0, 1)])
    far = max(40.0, 1.2 * stick.long)
    cand, mid, lean, fresh, since = [], None, None, None, 0
    for i, f in enumerate(frames()):
        if i >= n:
            break
        g = mono(f)
        k = min(int(np.searchsorted(order, i)), len(order) - 1)
        near = {order[max(0, k - 1)], order[k]}
        at = guess(i) if mid is None or len(order) > 2 else (mid + guess(i)) / 2 if len(order) > 1 else mid
        c = np.vstack(
            [q.places(g, at, far, lean=lean) for q in [finders[j] for j in near] + ([fresh] if fresh else [])]
        )
        if mid is not None:  # far from where it just was is unlikely, however well it matches
            c[:, 0] -= 0.25 * np.minimum(1, (np.hypot(*(c[:, 1:3] - mid).T) / (2 * wide + 12)) ** 2)
        c = c[np.argsort(-c[:, 0])][:14]
        since += 1
        if since > 0.4 / max(1e-3, (t[-1] - t[0]) / n) and i not in pins:
            # a pen rolls and its light changes: take a new picture of it now and then, where it is surely found
            old = fresh.look if fresh else looks[min(order, key=lambda j: abs(j - i))]
            p, m = stick.fit(g, np.array([*c[0, 1:4], 0.0]), old)
            if m > 0.85 and np.hypot(*(p[:2] - c[0, 1:3])) < 0.5 * wide + 2:
                v = stick.grab(g, p)[0]
                fresh, since = Finder(g, stick, p), 0
                fresh.look = 0.7 * old + 0.3 * (
                    (v - v.mean()) * (stick.look.std() / (v.std() + 1e-6)) + stick.look.mean()
                )
        best = c[c[:, 0] > c[0, 0] - 0.03][:, 1:3].mean(0)
        mid = best if mid is None else 0.7 * mid + 0.3 * best
        lean = c[0, 3]
        cand.append(np.vstack([[1.5, *pins[i][:3]], c]) if i in pins else c)
    n = len(cand)
    way = road(t[:n], cand, {i: p[:2] for i, p in pins.items()}, wide)
    # 2. small pieces of every frame round the pen are enough from here on
    half = int(finders[0].half + 1.8 * wide + 12)
    piece, corner = None, np.zeros((n, 2))
    for i, f in enumerate(frames()):
        if i >= n:
            break
        h, w = f.shape[:2]
        x, y = (int(np.clip(way[i, k] - half, 0, max(0, s - 2 * half))) for k, s in ((0, w), (1, h)))
        pad = 4  # the blur needs a rim
        xa, ya = max(0, x - pad), max(0, y - pad)
        g = mono(f[ya : y + 2 * half + pad, xa : x + 2 * half + pad])
        g = g[y - ya :, x - xa :][: 2 * half, : 2 * half]
        if piece is None:
            piece = shelf((n, *g.shape), room)
        piece[i] = g
        corner[i] = x, y
    P = way.copy()
    P[:, :2] -= corner
    first = P.copy()
    Q = np.zeros(n)
    keys = np.array(order)
    look = [looks[keys[np.argmin(np.abs(keys - i))]] for i in range(n)]
    amp = stick.look.std() + 1e-6
    first = P = settle(t, P, piece, corner, stick, look, pins)
    P = P.copy()
    for turn in range(rounds):
        got = np.zeros((n, len(stick.u)), np.float32)
        seen = np.zeros((n, len(stick.u)), np.float32)
        for i in range(n):
            g = piece[i].astype(np.float32)
            starts = [P[i]]
            if not turn and i and Q[i - 1] > 0.6:
                q = P[i - 1].copy()
                q[:2] += corner[i - 1] - corner[i]
                starts.append(q)
            best = None
            for s in starts:
                p, m = stick.fit(g, s, look[i], lock)
                if np.hypot(*(p - first[i])[:2]) > 0.8 * wide + 2 or abs(p[2] - first[i, 2]) > 0.12:
                    p, m = first[i].copy(), stick.match(g, first[i], look[i]) - 0.05
                if best is None or m > best[1]:
                    best = p, m
            P[i], Q[i] = best
            v, ok = stick.grab(g, P[i])
            if ok.any():
                v = v - v[ok].mean()
                got[i], seen[i] = v / (v[ok].std() + 1e-6), ok
        # a frame that sits far from both its neighbours, who agree with each other, slipped
        z = P[:, :2] + corner
        for i in range(1, n - 1):
            m = (z[i - 1] + z[i + 1]) / 2
            if (
                np.hypot(*(z[i] - m)) > 0.35 * wide + 2
                and np.hypot(*(z[i + 1] - z[i - 1])) < 0.5 * np.hypot(*(z[i] - m))
                and i not in pins
            ):
                P[i, :2], P[i, 2] = m - corner[i], (P[i - 1, 2] + P[i + 1, 2]) / 2
                P[i], Q[i] = stick.fit(piece[i].astype(np.float32), P[i], look[i])
                got[i] = seen[i] = 0
        if turn == rounds - 1:
            break
        # 3. learn from all frames together how the pen looks at every moment, then measure again
        good = np.clip(Q - np.percentile(Q, 15), 0.02, None).astype(np.float32)
        gap = np.zeros((n, len(stick.u)), np.float32)
        look = []
        for i in range(n):
            w = (good * (0.15 + np.exp(-0.5 * ((t[:n] - t[i]) / 1.2) ** 2))).astype(np.float32)
            mean = np.einsum("i,ij,ij->j", w, seen, got) / (w @ seen + 1e-6)
            look.append(mean * amp)
            gap[i] = (got[i] - mean) ** 2 * seen[i]
        var = good @ gap / (good @ seen + 1e-6)
        stick.trust = 1 / (var + 0.5 * np.median(var) + 1e-6)
        stick.trust /= stick.trust.mean()
    P[:, :2] += corner
    e = np.array([stick.ends(p) for p in P])
    return e[:, 0], e[:, 1], Q


def mend(t, points, match):
    """frames that matched badly are drawn from their good neighbours instead"""
    good = match >= min(0.8, float(np.median(match)) - 0.1)
    if good.all() or good.sum() < 4:
        return points
    return np.stack([np.interp(t, t[good], c[good]) for c in points.T], 1)


def quiet_spots(g, ends, lows, wide, most=16):
    """boxes on the picture with enough texture to follow, spread out, clear of the pen in every frame"""
    h, w = g.shape
    s = int(np.clip(min(h, w) / 11, 18, 90))
    gy, gx = np.gradient(g)
    k = np.linspace(0, len(ends) - 1, min(len(ends), 24)).astype(int)
    along = np.linspace(0, 1.4, 15)[:, None, None]  # a little past the low end, where the hand is
    pen = (ends[k] + along * (lows[k] - ends[k])).reshape(-1, 2)
    out = []
    for y in range(s // 2, h - s - s // 2, max(4, s // 2)):
        for x in range(s // 2, w - s - s // 2, max(4, s // 2)):
            if np.abs(pen - [x + s / 2, y + s / 2]).max(1).min() < s / 2 + 0.8 * wide:
                continue
            a, b = gx[y : y + s, x : x + s], gy[y : y + s, x : x + s]
            p, q, r = (a * a).mean(), (b * b).mean(), (a * b).mean()
            out.append(((p + q) / 2 - math.sqrt(((p - q) / 2) ** 2 + r * r), x, y))
    out.sort(reverse=True)
    kept = []
    for v, x, y in out:
        if v > 0.4 and all(abs(x - k[0]) >= 1.5 * s or abs(y - k[1]) >= 1.5 * s for k in kept):
            kept.append((x, y, s, s))
        if len(kept) == most:
            break
    return kept


def moves_as_one(raw, sure):
    """which of the followed spots belong to the still background: the biggest group that keeps its shape, and shakes least.
    raw: frames x spots x 2; sure: spots that were followed well. gives indices"""
    if len(sure) < 2:
        return list(sure)
    z = raw[:, sure] @ np.array([1, 1j])
    best, group = -1.0, [sure[0]]
    for i in range(len(sure)):
        for j in range(i + 1, len(sure)):
            d0 = z[0, j] - z[0, i]
            if abs(d0) < 40:
                continue
            turn = d0 / (z[:, j] - z[:, i])
            miss = np.abs(
                (z - z[:, i : i + 1]) * turn[:, None] - (z[0] - z[0, i])
            )  # how far each one is from where it should be
            ok = np.percentile(miss, 80, axis=0) < 1.2 + 0.004 * np.abs(z[0] - z[0, i])
            shake = np.median(np.abs(np.diff(z[:, ok].mean(1), 2))) if len(z) > 3 else 0.0
            worth = ok.sum() - 1.5 * min(2.0, shake)
            if worth > best:
                best, group = worth, [sure[k] for k in np.flatnonzero(ok)]
    return group


def still_camera(raw, group):
    """for every frame a function's numbers (turn, from, to) that put the camera back where it was in the first frame"""
    n = len(raw)
    if not group:
        return np.ones(n, complex), np.zeros(n, complex), 0j
    z = raw[:, group] @ np.array([1, 1j])
    a, b = z.mean(1), z[0].mean()
    turn = np.ones(n, complex)
    if len(group) > 1:
        d = np.conj(z - a[:, None])
        turn = (d * (z[0] - b)).sum(1) / (d * (z - a[:, None])).sum(1)
    return turn, a, b


def put_back(points, camera):
    turn, a, b = camera
    q = (points @ np.array([1, 1j]) - a) * turn + b
    return np.stack([q.real, q.imag], 1)
