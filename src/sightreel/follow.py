"""Following one thing through a whole clip, from one or more boxes given by hand.

Every frame offers a handful of places that look like the thing. The path is the cheapest way through all of them that passes
the given boxes, so a look-alike or a hand in front doesn't pull it away for good, and later boxes also correct earlier frames."""

from functools import lru_cache

import numpy as np
from numpy.fft import irfft2, rfft2

from .motion import camera, flow, gray

HIDE = 0.62  # what it costs per frame to say "hidden here" instead of naming a place
STAY = 0.3  # what it costs at most to say "still where it was given before and after"


def _fast(n):
    """the next size that transforms quickly"""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


@lru_cache(256)
def mask(w, h):
    """the middle counts more than the corners, where the background shows"""
    y, x = np.mgrid[:h, :w]
    m = np.exp(-(((x - (w - 1) / 2) / (0.62 * w)) ** 4) - ((y - (h - 1) / 2) / (0.62 * h)) ** 4)
    return (m / m.sum()).astype(np.float32)


class Look:
    """one stored look of the thing, ready to be compared with a frame of one size"""

    def __init__(self, patch, size):
        h, w = patch.shape[:2]
        m = mask(w, h)[..., None]
        self.mean, self.wh = (patch * m).sum((0, 1)), (w, h)
        z = patch - self.mean
        self.n = float(np.sqrt((z * z * m).sum()) + 1e-6)
        self.F = np.conj(rfft2((z * m).transpose(2, 0, 1), size))


class Frame:
    """a frame ready to be searched. the local means are kept: every look of one size needs the same ones"""

    def __init__(self, f):
        self.H, self.W = f.shape[:2]
        self.size = (_fast(self.H), _fast(self.W))
        self.F = rfft2(f.transpose(2, 0, 1), self.size)
        self.F2 = rfft2((f**2).sum(-1), self.size)
        self.known = {}

    def local(self, w, h, masks):
        if (w, h) not in self.known:
            if (w, h) not in masks:
                masks[w, h] = np.conj(rfft2(mask(w, h), self.size))
            cut = np.s_[: self.H - h + 1, : self.W - w + 1]
            mean = [irfft2(F * masks[w, h], self.size)[cut] for F in self.F]
            var = irfft2(self.F2 * masks[w, h], self.size)[cut] - sum(m * m for m in mean)
            self.known[w, h] = mean, np.sqrt(np.maximum(var, 0))
        return self.known[w, h]

    def answer(self, look, masks):
        """how much each place looks like it: structure and colour, 0 to 1"""
        w, h = look.wh
        mean, var = self.local(w, h, masks)
        top = irfft2((self.F * look.F).sum(0), self.size)[: self.H - h + 1, : self.W - w + 1]
        # flat things have no structure to match: noise is added to both sides, and colour decides
        s = (top + 25) / (np.maximum(var, 0.5 * look.n) * look.n + 25)
        off = sum((m - c) ** 2 for m, c in zip(mean, look.mean))
        return np.clip(s, 0, 1) * np.exp(-off / 3600)


def peaks(m, n, rx, ry):
    out = []
    m = m.copy()
    for _ in range(n):
        y, x = np.unravel_index(m.argmax(), m.shape)
        q = m[y, x]
        if q < 0.3:
            break
        out.append((float(q), int(x), int(y)))
        m[max(0, y - ry) : y + ry + 1, max(0, x - rx) : x + rx + 1] = 0
    return out


def piece(f, box, w, h):
    """the picture inside a box, brought to w x h; what lies outside the frame is filled from its edge"""
    H, W = f.shape[:2]
    x, y = box[0] + (np.arange(w) + 0.5) * box[2] / w - 0.5, box[1] + (np.arange(h) + 0.5) * box[3] / h - 0.5
    x, y = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    u, v = (x - x0)[None, :, None].astype(np.float32), (y - y0)[:, None, None].astype(np.float32)
    top = f[y0[:, None], x0] * (1 - u) + f[y0[:, None], x0 + 1] * u
    return top * (1 - v) + (f[y0[:, None] + 1, x0] * (1 - u) + f[y0[:, None] + 1, x0 + 1] * u) * v


def alike(p, q):
    """how much two pieces of one size look alike, by the same measure as Frame.answer"""
    m = mask(p.shape[1], p.shape[0])[..., None]
    a, b = (p * m).sum((0, 1)), (q * m).sum((0, 1))
    n, r = (np.sqrt((((z - c) ** 2) * m).sum()) + 1e-6 for z, c in ((p, a), (q, b)))
    s = (((p - a) * (q - b) * m).sum() + 25) / (max(r, 0.5 * n) * n + 25)
    return float(np.clip(s, 0, 1) * np.exp(-((a - b) ** 2).sum() / 3600))


class Thing:
    """one thing to follow: its given boxes, how it looked at some moments, and the places that look like it"""

    def __init__(self, frames, spec, times, anchors, hidden=(), first=0):
        self.frames, self.spec, self.times, self.anchors = frames, spec, times, anchors
        self.keys = sorted(anchors)
        self.hidden, self.first = hidden, first
        given = np.array([anchors[k] for k in self.keys], float)
        self.given = given
        self.looks = [(k, 1.0, anchors[k]) for k in self.keys]  # when it was seen, how sure, the box
        self.made, self.seen = {}, {}

    def size(self, i):
        """how big it should be, in few steps, so that few looks need preparing"""
        w = [np.interp(i, self.keys, self.given[:, c]) for c in (2, 3)]
        w = np.maximum(5, np.round(np.exp(np.round(np.log(w) / 0.07) * 0.07))).astype(int)
        return min(w[0], self.spec[0].W - 2), min(w[1], self.spec[0].H - 2)

    def places(self, i, masks, sizes=()):
        """the places in frame i that look most like it: cost, middle, size, likeness"""
        if i in self.anchors:
            x, y, w, h = self.anchors[i]
            return [(0.0, x + w / 2, y + h / 2, w, h, 1.0)]
        if i < self.first or any(p <= self.times[i] <= q for p, q in self.hidden):
            return []
        near = sorted(self.looks, key=lambda q: abs(q[0] - i))
        use = near[:3]  # the looks nearest in time, and always one given by hand
        use += [q for q in near if q[1] == 1.0 and q not in use][:1]
        w, h = self.size(i)
        c = []
        for k, sure, box in use:
            if (k, w, h) not in self.made:
                self.made[k, w, h] = Look(piece(self.frames[k], box, w, h), self.spec[0].size)
            if (i, k) not in self.seen:
                m = self.spec[i].answer(self.made[k, w, h], masks)
                self.seen[i, k] = peaks(m, 4, max(1, w // 3), max(1, h // 3))
            age = min(1.0, abs(self.times[k] - self.times[i]) / 4)
            for q, x, y in self.seen[i, k]:
                q = q * (0.94 + 0.06 * sure) * (1 - 0.05 * age)
                c.append((1 - q, x + w / 2, y + h / 2, w, h, q, k, box))
        c.sort(key=lambda z: z[0])
        keep = []
        for z in c:
            if all(abs(z[1] - y[1]) > w * 0.2 or abs(z[2] - y[2]) > h * 0.2 for y in keep):
                keep.append(z)
            if len(keep) >= 8:
                break
        out = []
        for z in keep:
            best = z[:6]
            for s in sizes if len(out) < 4 else ():  # a little nearer or further away?
                b = (z[1] - w * s / 2, z[2] - h * s / 2, w * s, h * s)
                q = alike(piece(self.frames[z[6]], z[7], w, h), piece(self.frames[i], b, w, h)) - 0.02
                if q > best[5]:
                    best = (1 - q, z[1], z[2], w * s, h * s, q)
            out.append(best)
        b = self.stayed(i)
        if b is not None:
            k = min(self.keys, key=lambda k: abs(k - i))
            q = alike(
                piece(self.frames[k], self.anchors[k], w, h),
                piece(self.frames[i], b, w, h),
            )
            out.append((min(STAY, 1 - q), b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3], max(q, 1 - STAY)))
        return out

    def stayed(self, i):
        """the box when the thing was in one place both before and after: most likely it never left"""
        j = int(np.searchsorted(self.keys, i))
        if not 0 < j < len(self.keys):
            return None
        p, q = self.given[j - 1], self.given[j]
        if np.abs(p[:2] + p[2:] / 2 - q[:2] - q[2:] / 2).max() > 0.25 * min(*p[2:], *q[2:]):
            return None
        f = (i - self.keys[j - 1]) / (self.keys[j] - self.keys[j - 1])
        return p * (1 - f) + q * f

    def learn(self, path, conf):
        """what it looked like on the way becomes a look of its own, one every half second or so"""
        self.looks = [q for q in self.looks if q[1] == 1.0]
        last = -9.0
        for i, t in enumerate(self.times):
            near = min(abs(t - self.times[k]) for k in self.keys)
            if conf[i] > 0.72 and near > 0.4 and t - last > 0.7:
                self.looks.append((i, conf[i] * 0.95, tuple(path[i])))
                last = t

    def solve(self, cand):
        return _cheapest(cand, self.times, self.given[:, 2:].mean(), self.keys)


def follow(frames, times, things, sizes=(0.87, 1.15), rounds=2):
    """frames: float32 RGB pictures. things: {name: ({frame number: (x, y, w, h)}, hidden stretches)} in their pixels.
    returns {name: (boxes (n, 4), sureness (n,))}, sureness 0 where it is hidden and only the likely place is given"""
    spec, masks = [Frame(f) for f in frames], {}
    T = {k: Thing(frames, spec, times, a, h, min(a)) for k, (a, h) in things.items()}
    n, out, cand = len(frames), {}, {}
    for turn in range(rounds):
        for k, t in T.items():
            if turn:
                t.learn(*out[k])
            cand[k] = [t.places(i, masks, sizes if turn + 1 == rounds else ()) for i in range(n)]
            out[k] = t.solve(cand[k])
    if len(T) > 1:
        # two things are never in one place: the surest one keeps it
        order = sorted(T, key=lambda k: -out[k][1].mean())
        for turn in range(2):
            for k in order:
                others = [q for q in order if q != k and (turn or order.index(q) < order.index(k))]
                out[k] = T[k].solve([_taken(cand[k][i], i, [out[q] for q in others]) for i in range(n)])
    return out


def _taken(cand, i, others):
    """the places of one frame, dearer where another thing of like size already sits"""
    out = []
    for z in cand:
        cost = z[0]
        for path, conf in others:
            x, y, w, h = path[i]
            if conf[i] < 0.5 or not 0.4 < w * h / (z[3] * z[4]) < 2.5:
                continue
            a = min(z[1] + z[3] / 2, x + w) - max(z[1] - z[3] / 2, x)
            b = min(z[2] + z[4] / 2, y + h) - max(z[2] - z[4] / 2, y)
            part = max(0, a) * max(0, b) / min(w * h, z[3] * z[4])
            cost += 0.8 * conf[i] * max(0, part - 0.4) * (z[0] > 0)
        out.append((cost, *z[1:]))
    return out


def _cheapest(cand, times, unit, keys):
    """Viterbi over the places offered in each frame plus 'hidden', which stays where it was last seen"""
    n = len(cand)
    prev = None
    for i in range(n):
        c = cand[i]
        P = np.array([z[1:5] for z in c]).reshape(-1, 4)
        own = np.array([z[0] for z in c])
        if prev is None:
            tot = own
            state = [(tot[k], P[k], False) for k in range(len(c))] or [
                (HIDE, np.array([0, 0, unit, unit]), True)
            ]
            prev = state
            hist = [[(-1, s[1], s[2]) for s in state]]
            continue
        dt = max(1e-3, times[i] - times[i - 1])
        A = np.array([s[1] for s in prev])
        C0 = np.array([s[0] for s in prev])
        H0 = np.array([s[2] for s in prev])
        state, h = [], []
        for k in range(len(c)):
            d = np.hypot(*(A[:, :2] - P[k, :2]).T) / (0.5 * (P[k, 2] + P[k, 3]) + 1e-6)
            grow = np.abs(np.log(np.maximum(A[:, 2], 1) / P[k, 2]))
            free = 0.12 + (2.2 + 3 * H0) * dt  # how far it may go between two looks, in sizes of itself
            move = 0.06 * (d / free) ** 2 + 1.2 * grow + 0.12 * H0
            z = C0 + np.minimum(move, 3.0) + own[k]
            j = int(z.argmin())
            state.append((z[j], P[k], False))
            h.append((j, P[k], False))
        if i not in keys:  # hidden: only worth carrying for the best few
            for j in np.argsort(C0)[:6]:
                state.append((C0[j] + HIDE + (0.1 if not H0[j] else 0), A[j], True))
                h.append((int(j), A[j], True))
        if not state:
            j = int(C0.argmin())
            state, h = [(C0[j] + HIDE, A[j], True)], [(j, A[j], True)]
        m = min(s[0] for s in state)
        prev = [(s[0] - m, s[1], s[2]) for s in state]
        hist.append(h)
    j = int(np.argmin([s[0] for s in prev]))
    path, conf = np.zeros((n, 4)), np.zeros(n)
    for i in range(n - 1, -1, -1):
        b, p, hid = hist[i][j]
        path[i] = [p[0] - p[2] / 2, p[1] - p[3] / 2, p[2], p[3]]
        if not hid:
            q = [z for z in cand[i] if abs(z[1] - p[0]) < 1e-6 and abs(z[2] - p[1]) < 1e-6]
            conf[i] = max(0.05, q[0][5] if q else 0.5)
        j = b
    # while it is hidden, slide from where it went to where it came back
    i = 0
    while i < n:
        if conf[i] == 0:
            q = i
            while i < n and conf[i] == 0:
                i += 1
            if q > 0 and i < n:
                for k in range(q, i):
                    f = (times[k] - times[q - 1]) / (times[i] - times[q - 1])
                    path[k] = path[q - 1] * (1 - f) + path[i] * f
        else:
            i += 1
    return path, conf


def with_camera(fr, path, conf):
    """while a thing is hidden it moves with the picture when the camera moves: the straight line from where it went to
    where it came back is drawn on the background, not on the frame"""
    n, i, path = len(conf), 0, path.copy()
    while i < n:
        if conf[i] or not i:
            i += 1
            continue
        q = i
        while i < n and conf[i] == 0:
            i += 1
        last = min(i, n - 1)
        M, at = np.eye(3), {}
        z = max(1, round(max(fr[0].shape) / 220))  # small pictures: a fast pan stays inside the search
        small = lambda k: (
            gray(fr[k][: fr[k].shape[0] // z * z, : fr[k].shape[1] // z * z])
            .reshape(fr[k].shape[0] // z, z, fr[k].shape[1] // z, z)
            .mean((1, 3))
        )
        a = small(q - 1)
        for k in range(q, last + 1):
            b = small(k)
            vec, ok, _, _ = flow(a, b, 8, 12)
            S, share, _ = camera(vec, ok, 8)
            if share >= 0.35 and ok.sum() >= 12:
                M = np.vstack([S[:2] * [1, 1, z], [0, 0, 1]]) @ M
            x, y, w, h = path[q - 1]
            c = M @ [x + w / 2, y + h / 2, 1]
            g = float(np.clip(np.hypot(M[0, 0], M[1, 0]), 0.5, 2))
            at[k] = np.array([c[0] - w * g / 2, c[1] - h * g / 2, w * g, h * g])
            a = b
        off = path[i] - at[i] if i < n else np.zeros(4)
        for k in range(q, i):
            path[k] = at[k] + off * (k - q + 1) / (i - q + 1)
    return path


def several(v, boxes, i0, i1, gone=None, also=(), rate=10.0, most=400):
    """follow one or more things through frames i0..i1 of a video. boxes: {name: {source frame: (x, y, w, h)}} in source
    pixels. also: frames that must be looked at. returns {name: (boxes in source pixels, sureness, their frame numbers)}"""
    small = min(min(b[2], b[3]) for q in boxes.values() for b in q.values())
    k = min(1.0, most / max(v.W, v.H), max(22 / max(small, 1), 240 / max(v.W, v.H)))
    w, h = int(v.W * k), int(v.H * k)
    gap = max(1, round(1 / rate / v.dt))
    ids = sorted(
        set(range(i0, i1, gap)) | {int(i) for q in (*boxes.values(), also) for i in q if i0 <= i < i1}
    )
    want = set(ids)
    fr = [x.astype(np.float32) for i, x in v.stream(i0, i1, w, h) if i in want]
    ids = np.array(ids[: len(fr)])
    scale = np.array([w / v.W, h / v.H] * 2)
    things = {
        name: (
            {int(np.abs(ids - i).argmin()): tuple(np.array(b) * scale) for i, b in q.items() if i0 <= i < i1},
            (gone or {}).get(name, ()),
        )
        for name, q in boxes.items()
    }
    out = {}
    for name, (p, c) in follow(fr, v.pts[ids], things).items():
        p = with_camera(fr, p, c) / scale
        x0, y0 = np.clip(p[:, 0], 0, v.W), np.clip(p[:, 1], 0, v.H)
        x1, y1 = np.clip(p[:, 0] + p[:, 2], 0, v.W), np.clip(p[:, 1] + p[:, 3], 0, v.H)
        out[name] = np.stack([x0, y0, x1 - x0, y1 - y0], 1), c, ids
    return out
