"""What light tells: the brightness and colour of a surface over time, and which video's light it follows."""

import os

import numpy as np

from .video import Video

COLS, ROWS = 32, 18  # the picture is kept as this many patches
RATE = 15  # samples a second for the comparison
BANDS = (0, 0.15, 0.4, 1.2)  # seconds: changes are compared band by band, slower ones are the camera's own
AMBIENT = 0.1  # room light against a white screen; the comparison hardly depends on it
OWN, CROSS = 0.01, 10.0  # how freely a signal may follow its own counterpart, and the others
# what each signal of the surface may follow: brightness, red-green, blue-green, left-right, top-bottom
FOLLOWS = np.array(
    [[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [1, 0, 0, 1, 1], [1, 0, 0, 1, 1]], bool
)
_X = np.linspace(-1, 1, COLS)[None, None, :, None]
_Y = np.linspace(1, -1, ROWS)[None, :, None, None]


def patches(v, i0, i1, crop=None):
    """linear light of every patch: frame times, array of frames x ROWS x COLS x 3"""
    step = max(1, round(v.fps / 30))
    out = [
        ((f.astype(np.float32) / 65535) ** 2.2).astype(np.float32)
        for _, f in v.stream(i0, i1, COLS, ROWS, crop, step, deep=True)
    ]
    return v.pts[i0:i1:step][: len(out)], np.stack(out)


def steady(P):
    """patches that change with the rest; a thing that moves in front changes on its own"""
    L = np.log(P.mean(3) + 1e-4).reshape(len(P), -1)
    L = L - soft(L, 8)
    own = L - np.median(L, 1)[:, None]
    s = np.sqrt((own**2).mean(0))
    keep = (s < 4 * np.percentile(s, 30)) & (P.mean((0, 3)).ravel() > 2e-4)
    return (keep if keep.sum() >= 40 else np.ones_like(keep)).reshape(ROWS, COLS)


def sides(P, keep=None):
    """mean light, left-right and top-bottom difference: frames x 3 x 3 colours"""
    w = np.ones((1, ROWS, COLS, 1)) if keep is None else keep[None, :, :, None].astype(float)
    n = w.sum()
    x, y = (g - (g * w).sum() / n for g in (_X * np.ones_like(w), _Y * np.ones_like(w)))
    return np.stack([(P * w * g).sum((1, 2)) / n for g in (np.ones_like(w), x, y)], 1)


def screen_light(path):
    """`sides` of a whole video, kept in its folder for the next time: Video, times, light"""
    v = Video(path)
    f = os.path.join(v.outdir(), "light.npz")
    if os.path.exists(f):
        z = np.load(f)
        return v, z["t"], z["S"]
    step = max(1, round(v.fps / 30))
    S = [
        sides(((a.astype(np.float32) / 65535) ** 2.2)[None])[0]
        for _, a in v.stream(0, v.n, COLS, ROWS, None, step, deep=True)
    ]
    t = v.pts[::step][: len(S)]
    S = np.stack(S)
    np.savez(f, t=t, S=S)
    return v, t, S


def even(t, x, rate=RATE, speed=1.0, shift=0.0):
    """mean of x over each step of an even grid; speed = seconds of the video per second of recording"""
    gap = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
    e = np.append(t, t[-1] + gap)
    c = np.concatenate([np.zeros((1, x[0].size)), np.cumsum(x.reshape(len(x), -1) * np.diff(e)[:, None], 0)])
    n = int((e[-1] - e[0]) * speed * rate - shift * rate + 1e-6)
    g = e[0] + (np.arange(n + 1) / rate + shift) / speed
    k = np.clip(np.searchsorted(e, g, "right") - 1, 0, len(e) - 2)
    f = np.clip((g - e[k]) / (e[k + 1] - e[k]), 0, 1)[:, None]
    C = c[k] * (1 - f) + c[k + 1] * f
    return (np.diff(C, axis=0) * rate * speed).reshape((n,) + x.shape[1:])


def soft(x, s):
    """x smoothed over time by a bell curve of s samples, right up to the ends"""
    if not s:
        return x
    r = int(4 * s) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    n = len(x) + 2 * r
    K = np.fft.rfft(k, n)
    one = np.fft.irfft(np.fft.rfft(np.ones(len(x)), n) * K, n)[r : r + len(x)]
    K, one = K.reshape((-1,) + (1,) * (x.ndim - 1)), one.reshape((-1,) + (1,) * (x.ndim - 1))
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * K, n, axis=0)[r : r + len(x)] / one


def signals(S, ambient):
    """five signals: brightness, red-green, blue-green, left-right, top-bottom. logs, so the camera's gain drops out of all but the first"""
    m = S[:, 0] + ambient
    l = m.mean(1)
    q = [np.log(l), np.log(m[:, 0] / m[:, 1]), np.log(m[:, 2] / m[:, 1])]
    return np.stack(q + [S[:, 1].mean(1) / l, S[:, 2].mean(1) / l], 1)


def split(Z):
    """the signals in bands of time, each levelled by its own local size and with its largest jumps held back"""
    G = [soft(Z, b * RATE) for b in BANDS]
    out = []
    for p, q, b in zip(G, G[1:], BANDS[1:]):
        d = p - q
        z = d / (np.sqrt(np.maximum(soft(d**2, 2 * b * RATE), 0)) + 0.3 * np.sqrt((d**2).mean(0)) + 1e-9)
        out.append(np.arcsinh(z))
    return out


def follow_light(Y, X, least):
    """how well surface Y follows video X for every start of Y in X (samples, may be negative): starts, evidence per band and signal"""
    n, m = len(Y[0]), len(X[0])
    o = np.arange(-(n - least), m - least + 1)
    if not len(o):
        return o, np.zeros((len(Y), 5, 0))
    N = 1 << int(np.ceil(np.log2(n + m)))
    a, b = np.clip(o, 0, m), np.clip(o + n, 0, m)
    run = lambda z: np.concatenate([np.zeros((1,) + z.shape[1:]), np.cumsum(z, 0)])
    E = np.zeros((len(Y), 5, len(o)))
    for k, (y, x) in enumerate(zip(Y, X)):
        F = np.fft.rfft(x, N, axis=0)[:, :, None] * np.conj(np.fft.rfft(y, N, axis=0))[:, None]
        S = np.fft.irfft(F, N, axis=0)[o % N]
        cx, cy = run(x[:, :, None] * x[:, None]), run(y**2)
        XX, yy = cx[b] - cx[a], cy[b - o] - cy[a - o] + 1e-3 * n * y.var(0) + 1e-12
        size = n * (x.var(0) + 1e-12)
        for j in range(5):
            s = S[:, :, j]
            B = np.linalg.solve(XX + np.diag(np.where(FOLLOWS[j], OWN, CROSS) * size), s[..., None])[..., 0]
            r = (2 * (s * B).sum(1) - np.einsum("oi,oik,ok->o", B, XX, B)) / yy[:, j]
            if j < 3:  # a brighter or redder screen can't make the wall darker or greener
                r = np.where((s[:, 0] if j == 0 else B[:, j]) > 0, r, 0)
            # samples that are neighbours in a slow band say the same thing twice
            E[k, j] = -0.5 * (b - a) * np.log1p(-np.clip(r, 0, 0.9999)) * min(1, 1 / (BANDS[k + 1] * RATE))
    return o, E


def tops(o, e, gap=RATE):
    """the best start, and the best of all others more than a second away"""
    k = int(e.argmax())
    far = np.abs(o - o[k]) > gap
    return k, float(e[far].max()) if far.any() else 0.0


class Surface:
    """the light on a surface, ready to be compared"""

    def __init__(self, t, S, speeds):
        self.t, self.S = t, S
        self.Y = {s: split(signals(even(t, S, speed=s), 0)) for s in speeds}
        self.n = len(self.Y[speeds[0]][0])
        self.least = max(3 * RATE, self.n // 2)

    def against(self, t, S):
        """best start in one video: evidence, start, speed, runner-up inside it, and the evidence a video that can't be it gets by luck"""
        X = split(signals(even(t, S), AMBIENT))
        back = [x[::-1] for x in X]
        out = dict(ev=0.0, at=0.0, speed=1.0, second=0.0, luck=0.0)
        for s, Y in self.Y.items():
            o, E = follow_light(Y, X, self.least)
            if not len(o):
                continue
            e = E.sum((0, 1))
            k, second = tops(o, e)
            if e[k] > out["ev"]:
                second = max(second, out["ev"] if abs(out["at"] - o[k] / RATE) > 1 else out["second"])
                out.update(ev=float(e[k]), at=o[k] / RATE, speed=s, second=second)
            else:
                out["second"] = max(out["second"], second if abs(out["at"] - o[k] / RATE) < 1 else e[k])
            # the same video played backwards has the same cuts and colours and is never right
            out["luck"] = max(out["luck"], float(follow_light(Y, back, self.least)[1].sum((0, 1)).max()))
        return out

    def place(self, t, S, at, speed):
        """start and speed to a small part of a frame, around a start already found: start, speed, evidence per signal"""
        long = self.t[-1] - self.t[0]
        a, b = at - 2, at + long * speed + 3
        k = (t >= a) & (t <= b)
        if k.sum() < 30:
            return at, speed, np.zeros(5)
        t, S = t[k], S[k]
        best = None
        fine = [split(signals(even(t, S, shift=q / 4 / RATE), AMBIENT)) for q in range(4)]
        for s in speed * (1 + np.arange(-5, 6) * 0.002):
            Y = split(signals(even(self.t, self.S, speed=s), 0))
            for q, X in enumerate(fine):
                o, E = follow_light(Y, X, self.least)
                c = np.abs(o / RATE + t[0] + q / 4 / RATE - at) < 0.7
                if c.any():
                    e = np.where(c, E.sum((0, 1)), -1) * (1 - 1e-4 * abs(s / speed - 1) / 0.002)
                    i = int(e.argmax())
                    if best is None or e[i] > best[0]:
                        best = (e[i], o[i] / RATE + t[0] + q / 4 / RATE, s, E[:, :, i].sum(0))
        return best[1:] if best else (at, speed, np.zeros(5))

    def drawn(self, t, S, at, speed):
        """the surface's clearest signal, and what this video would do to it: seconds, both curves, name of the signal"""
        long = self.t[-1] - self.t[0]
        y = signals(even(self.t, self.S), 0)
        g = lambda z: np.stack(
            [
                np.interp(at + (np.arange(len(y)) + 0.5) / RATE * speed, t, c, left=np.nan, right=np.nan)
                for c in z.T
            ],
            1,
        )
        x = g(signals(S, AMBIENT))
        ok = ~np.isnan(x[:, 0])
        s = 2.0 * RATE
        y, x = y - soft(y, s), np.where(np.isnan(x), np.nanmean(x, 0) if ok.any() else 0, x)
        x = x - soft(x, s)
        x[~ok] = 0
        fit, r = [], []
        for j in range(5):
            A = x * FOLLOWS[j]
            B = np.linalg.solve(A.T @ A + 1e-3 * np.diag(A.var(0) * len(A) + 1e-12), A.T @ y[:, j])
            fit.append(A @ B)
            r.append(1 - ((y[:, j] - fit[-1])[ok] ** 2).sum() / ((y[ok, j] ** 2).sum() + 1e-12))
        return (np.arange(len(y)) + 0.5) / RATE * long / max(long, 1e-9), y, np.stack(fit, 1), np.array(r)


SIGNALS = (
    "brightness",
    "red against green",
    "blue against green",
    "left against right",
    "top against bottom",
)


def switches(t, P):
    """moments when a lamp or the room light is switched: dicts with time, part of the picture that jumps, how the rest (`jump`) and the brightest patches (`glow`) change"""
    T, n = len(P), 3
    L = np.log(P.mean(3) + 0.002).reshape(T, -1)
    if T < 4 * n:
        return []
    mid = lambda a, b: np.median(L[max(0, a) : max(1, min(T, b))], 0)
    D = np.zeros_like(L)
    for k in range(n, T - n):
        D[k] = mid(k + 1, k + 1 + n) - mid(k - n + 1, k + 1)
    part = np.maximum((D > 0.08).mean(1), (D < -0.08).mean(1))
    size = np.abs(np.median(D, 1))
    hit = np.flatnonzero((part > 0.55) & (size > 0.06))
    out, fps = [], (T - 1) / max(t[-1] - t[0], 1e-6)
    for run in np.split(hit, np.flatnonzero(np.diff(hit) > 1.3 * fps) + 1) if len(hit) else []:
        k = int(run[np.argmax(size[run])])
        a = mid(int(run[0]) - n - 4, int(run[0]) - n + 2)
        b = mid(int(run[-1]) + n, int(run[-1]) + n + max(3, int(0.3 * fps)))
        # the camera answers a lamp by darkening everything else, so only the brightest patches tell on from off
        top = np.argsort(np.maximum(a, b))[-6:]
        glow = float((b - a)[top].mean())
        jump = float(np.median(D[k]))
        if abs(glow) < 0.2:  # white before and after: look at how the camera answered
            glow -= float(np.median(b - a))
            if abs(glow) < 0.35:
                continue
        elif abs(glow) < 0.35 and abs(jump) < 0.4:
            continue
        first = next(int(q) for q in run if size[q] > 0.4 * size[k])
        near = range(max(1, first - 2), min(T, first + 5))
        first = max(near, key=lambda q: np.median(np.abs(L[q] - L[q - 1])))
        out.append(dict(t=float(t[first]), part=float(part[run].max()), jump=jump, glow=glow))
        out[-1]["spot"] = int(top[np.argmax(np.abs((b - a)[top]))])
    return out


def runs(on):
    """first and past-the-last sample of every stretch that is on"""
    e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return e[::2], e[1::2]


def tidy(on):
    """leave out blips of one or two frames when the stretches are much longer: noise, or something passing"""
    e = np.concatenate([[0], np.flatnonzero(np.diff(on.astype(int))) + 1, [len(on)]])
    long = np.diff(e)
    if len(long) > 2 and np.median(long[1:-1]) >= 5:
        for a, n in zip(e[1:-1], long[1:-1]):
            if n <= 2:
                on[a : a + n] = on[a - 1]
    return on


def pulses(t, x):
    """when a brightness curve is on: list of (from, to) in samples, and how clearly it has two levels, 0-1"""
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    best = [], 0.0
    if x.max() - x.min() < 1e-6:
        return best
    # the two levels: where most samples gather, the ends of the whole curve, or, when the ground drifts, of the seconds around
    for span in ("heaps", None, 4, 2):
        if span == "heaps":
            lo, hi = np.percentile(x, [10, 90])
            for _ in range(12):
                up = x > (lo + hi) / 2
                if up.all() or not up.any():
                    break
                lo, hi = np.median(x[~up]), np.median(x[up])
        elif span is None:
            lo, hi = np.percentile(x, [4, 96])
            if hi - lo < 0.5 * (x.max() - x.min()):  # on or off only for a moment
                lo, hi = x.min(), x.max()
        else:
            n = int(span * fps) | 1
            if n >= len(x):
                continue
            w = np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2, "reflect"), n)
            lo, hi = np.percentile(w, [6, 94], axis=1)
            if np.median(hi - lo) < 0.3 * (x.max() - x.min()):
                continue
        z = (x - lo) / np.maximum(hi - lo, 1e-9)
        two = float((np.minimum(np.abs(z), np.abs(z - 1)) < 0.25).mean())
        if two > best[1] + 0.1:
            best = list(zip(*runs(tidy(z > 0.5)))), two
    return best


def spot_light(v, i0, i1, box):
    """brightness of a box over time, by itself and against a ring around it: whatever passes or drifts there hits both"""
    x, y, w, h = box
    x0, y0, x1, y1 = (
        max(0, x - w // 2),
        max(0, y - h // 2),
        min(v.W, x + w + w // 2),
        min(v.H, y + h + h // 2),
    )
    n = 24
    gx = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    gy = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    inside = ((gx >= x) & (gx < x + w))[None] & ((gy >= y) & (gy < y + h))[:, None]
    F = (
        np.stack([f.mean(2) for _, f in v.stream(i0, i1, n, n, (x0, y0, x1 - x0, y1 - y0), deep=True)])
        / 65535
    )
    a, b = F[:, inside].mean(1), F[:, ~inside].mean(1) if (~inside).any() else np.ones(len(F))
    return a, a - b


def blinkers(t, P, most=4):
    """patches that go on and off while the rest stays: (row, col, pulses, two levels, swing)"""
    L = np.log(P.mean(3) + 0.002)
    L = L - np.median(L, (1, 2))[:, None, None]
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    got = []
    for r in range(ROWS):
        for c in range(COLS):
            x = L[:, r, c] - soft(L[:, r, c], 2.5 * fps)
            swing = np.percentile(x, 97) - np.percentile(x, 3)
            rough = np.median(np.abs(np.diff(x))) + 1e-6
            if swing < 0.04 or swing < 5 * rough:
                continue
            p, two = pulses(t, x)
            share = sum(b - a for a, b in p) / len(x)
            if len(p) < 5 or two < 0.85 or not 0.1 < share < 0.85:
                continue
            # a lamp switches within two frames, a hand glides
            edge = [q for on in p for q in on if 3 <= q < len(x) - 3]
            jump = [
                abs(x[q + 1] - x[q - 2]) / (abs(x[q : q + 6].mean() - x[max(0, q - 6) : q].mean()) + 1e-6)
                for q in edge
            ]
            if np.mean(np.array(jump) > 0.8) < 0.8:
                continue
            e = [0, *(q for on in p for q in on), len(x)]
            off = np.concatenate([x[a:b] - np.median(x[a:b]) for a, b in zip(e, e[1:]) if b > a])
            flat = np.percentile(np.abs(off), 80) / swing  # a lamp holds its level in between
            if flat > 0.05:
                continue
            got.append((len(p) * (0.06 - flat), r, c, p, two, swing))
    got.sort(key=lambda g: -g[0])
    out = []
    for g in got:
        if len(out) < most and all(abs(g[1] - q[0]) > 1 or abs(g[2] - q[1]) > 1 for q in out):
            out.append(g[1:])
    return out


THUMBS = 5  # small pictures a second for the search by picture


def thumbs(v, i0=0, i1=None, every=None):
    """small pictures of a video: times, frames x ROWS x COLS x 3"""
    i1 = v.n if i1 is None else i1
    f = None if every or i0 or i1 < v.n else os.path.join(v.outdir(), "thumbs.npz")
    if f and os.path.exists(f):
        z = np.load(f)
        return z["t"], z["A"]
    step = every or max(1, int(v.fps / THUMBS / 1.5))
    A = np.stack([a.copy() for _, a in v.stream(i0, i1, COLS, ROWS, None, step)])
    t = v.pts[i0:i1:step][: len(A)]
    if f:
        np.savez(f, t=t, A=A)
    return t, A


def plain(A, keep=1.0):
    """pictures without brightness and contrast, in three bands from top to bottom, so that a caption spoils only one: frames x 3 x values. keep: only this middle part of the width"""
    c = max(4, round(COLS * keep / 2) * 2)
    A = A[:, :, (COLS - c) // 2 : (COLS + c) // 2].astype(np.float32)
    x = np.linspace(0, c, 9).round().astype(int)
    A = np.stack([A[:, :, a:b].mean(2) for a, b in zip(x, x[1:])], 2)
    A = ((A[:, ::2] + A[:, 1::2]) / 2).reshape(len(A), 3, -1, 3)
    A = A - A.mean(2, keepdims=True)
    A = A.reshape(len(A), 3, -1)
    return A / np.sqrt((A**2).sum(2, keepdims=True) + 16 * A.shape[2])


def alike(bands):
    """likeness from the two bands that fit best"""
    s = np.sort(bands, 0)
    return (s[1] + s[2]) / 2


def nearest(t, g):
    k = np.clip(np.searchsorted(t, g), 1, max(1, len(t) - 1))
    return np.where(g - t[k - 1] < t[np.minimum(k, len(t) - 1)] - g, k - 1, np.minimum(k, len(t) - 1))


def find_picture(q, c, keep=1.0, flip=False):
    """likeness (1 = the same) of a clip's pictures to a longer video at every start: starts in s, likeness"""
    (tq, Q), (tc, C) = q, c
    a = plain(Q)[nearest(tq, np.arange(tq[0], tq[-1] + 1e-6, 1 / THUMBS))]
    b = plain(C[:, :, ::-1] if flip else C, keep)[nearest(tc, np.arange(tc[0], tc[-1] + 1e-6, 1 / THUMBS))]
    n, m = len(a), len(b)
    if m < n:
        return np.zeros(0), np.zeros(0)
    N = 1 << int(np.ceil(np.log2(n + m)))
    got = []
    for r in range(3):
        tot = 0
        for j in range(0, a.shape[2], 24):
            x, y = np.fft.rfft(b[:, r, j : j + 24], N, axis=0), np.fft.rfft(a[:, r, j : j + 24], N, axis=0)
            tot = tot + (x * np.conj(y)).sum(1)
        got.append(np.fft.irfft(tot, N)[: m - n + 1] / n)
    return tc[0] + np.arange(m - n + 1) / THUMBS, alike(np.stack(got))
