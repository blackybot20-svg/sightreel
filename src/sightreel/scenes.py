"""An index of a long video: its scenes, what comes and goes in under two seconds, places that come back, what is heard where."""

import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from .changes import BLK, FPS_SCAN_LONG, blocks, components, stills

CACHE = "long8.npz"


class Progress:
    """a line now and then while something slow runs"""

    def __init__(self, what, total, every=15):
        self.what, self.total, self.every = what, total, every
        self.t0 = self.last = time.time()

    def __call__(self, done):
        now = time.time()
        if now - self.last > self.every and done < 0.97 * self.total:
            self.last = now
            left = (now - self.t0) * (self.total - done) / max(done, 1)
            print(f"... {self.what}: {done / self.total:.0%}, about {left:.0f} s left", file=sys.stderr)


class LaidOn:
    """sharp detail that appears, stands perfectly still for up to four seconds and goes: text and signs laid over a picture,
    also over a lively one. fed with the looks of the scan, one after the other"""

    def __init__(self, longest=26):
        self.y, self.k, self.longest, self.found = None, 0, longest, []

    def feed(self, planes):
        y = planes.sum(0, dtype=np.int16)
        h, w = y.shape
        if self.y is None:
            self.start = np.zeros((h, w), np.int32)
        else:
            gone = np.abs(y - self.y) > 45
            age = self.k - self.start
            end = gone & self.edge & (age >= 2) & (age <= self.longest)
            if 40 <= int(end.sum()) < 0.25 * h * w:
                self._collect(end, w // BLK, h // BLK)
            self.start[gone] = self.k
        e = np.zeros((h, w), bool)
        for g, a, b in (
            (np.abs(y[:, 1:] - y[:, :-1]) > 120, e[:, 1:], e[:, :-1]),
            (np.abs(y[1:] - y[:-1]) > 120, e[1:], e[:-1]),
        ):
            a |= g
            b |= g
        self.y, self.edge = y, e
        self.k += 1

    def _collect(self, end, gw, gh):
        first = self.start[end]
        yy, xx = np.nonzero(end)
        for a in np.flatnonzero(np.bincount(first) >= 40):
            m = first == a
            c = np.zeros((gh, gw), np.int32)
            np.add.at(c, (yy[m] // BLK, xx[m] // BLK), 1)
            for q in components(c >= 12, 1):
                px = int(c[q[:, 0], q[:, 1]].sum())
                if len(q) < 2 or px < 40:
                    continue
                full = (
                    px / len(q) / BLK**2
                )  # letters fill their box with edges, the outline of a hand doesn't
                sure = min(1, max(0, (full - 0.12) / 0.3)) * min(1, px / 150) ** 0.5
                (y0, x0), (y1, x1) = q.min(0), q.max(0) + 1
                if sure > 0.3:
                    self.found.append((int(a), self.k - 1, sure, x0, y0, x1 - x0, y1 - y0))


def long_scan(v):
    """the whole video in one pass: six frames a second for stills and scenes, and a tiny copy of every frame for what is
    there only for a moment. cached. dict: ids, B, T, S as in quick_scan; cuts; brief"""
    cache = os.path.join(v.outdir(), CACHE)
    if os.path.exists(cache):
        return dict(np.load(cache))
    s = FPS_SCAN_LONG / max(v.W, v.H)
    w, h = max(BLK, round(v.W * s / BLK) * BLK), max(BLK, round(v.H * s / BLK) * BLK)
    gw, gh = w // BLK, h // BLK
    step = max(1, round(1 / 6 / v.dt))
    thin = max(1, round(1 / 30 / v.dt))  # 60 fps video: every second frame is enough
    tiny = tempfile.TemporaryDirectory()  # a second pipe would not work on Windows
    second = os.path.join(tiny.name, "small.rgb")
    vf = v._vf(w, h, None)
    graph = (
        f"[0:{v.sidx}]split[p][q];[p]select=not(mod(n\\,{step})),{vf}[a];"
        f"[q]select=not(mod(n\\,{thin})),{v._vf(gw, gh, None)}[b]"
    )
    raw = ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", v.path, "-filter_complex", graph]
    cmd += ["-map", "[a]", *raw, "-", "-map", "[b]", *raw, second]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    say = Progress("reading the picture", v.n)
    B, T, S, prev = [], [], [], None
    laid = LaidOn()
    nb = w * h * 3
    while len(b := p.stdout.read(nb)) == nb:
        prev, change, t, sharp = blocks(np.frombuffer(b, np.uint8).reshape(h, w, 3), prev)
        B.append(change)
        T.append(t)
        S.append(sharp)
        laid.feed(prev)
        say(len(B) * step)
    p.wait()
    with open(second, "rb") as f:
        t = np.frombuffer(f.read(), np.uint8)
    tiny.cleanup()
    t = t[: len(t) // (gw * gh * 3) * (gw * gh * 3)].reshape(-1, gh, gw, 3)
    n = min(len(B), -(-v.n // step))
    ids = np.arange(n) * step
    cuts = np.array([min(v.n - 1, c * thin) for c in scene_starts(t, v.fps / thin)], int)
    brief = [
        (a * thin, b * thin, *r) for a, b, *r in there_and_back(t, v.fps / thin, [c // thin for c in cuts])
    ]
    brief += [(a * step, b * step + step - 1, *r) for a, b, *r in laid.found]
    keep = []
    for f in sorted(brief, key=lambda f: -f[2]):
        if all(f[1] < g[0] or f[0] > g[1] for g in keep):
            keep.append((f[0], min(v.n - 1, f[1]), *f[2:]))
    brief = np.array(keep[:400], float).reshape(-1, 7)
    out = dict(
        ids=ids, B=np.array(B[:n]), T=np.array(T[:n]), S=np.array(S[:n], np.float32), cuts=cuts, brief=brief
    )
    np.savez(cache, **out)
    return out


def _flat(t):
    """tiny pictures as rows whose product says how alike two are (1 = the same up to brightness and contrast)"""
    x = t.astype(np.float32).reshape(len(t), -1, 3)
    x = (x - x.mean(1, keepdims=True)).reshape(len(t), -1)
    return x / (np.sqrt((x * x).sum(1, keepdims=True)) + 1e-3)


def _alike(a, b):
    """correlation of two tiny pictures, 1 = the same up to brightness"""
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-3))


def _swap(t, a, b):
    """how much frames a to b look like one picture giving way to another: (share of the picture that changes, how steadily it
    changes 0-1, how far apart in frames the parts change, share that is the same before and after, middle frame).
    a cut and a dissolve change everything together; hands and camera moves change one part after the other"""
    x = t[a : b + 1].astype(np.int16)
    lit = (x[0].max(2) > 14) | (x[-1].max(2) > 14)  # black borders say nothing
    if not lit.any():
        return 0, 0, 99, 1, a
    same = float((np.abs(x[0] - x[-1]).max(2) < 8)[lit].mean())
    x = x[:, lit].reshape(len(x), -1)
    ab = x[-1] - x[0]
    big = np.abs(ab) > 15
    if big.mean() < 0.35:
        return float(big.mean()), 0, 99, same, a
    x, net = x[:, big], ab[big]
    steady = np.median(np.abs(net) / np.abs(np.diff(x, axis=0)).sum(0))
    half = ((x - x[0]) / net > 0.5).argmax(0)
    p, q = np.percentile(half, (20, 80))
    return float(big.mean()), float(steady), float(q - p), same, a + int(np.median(half))


def _comes_back(t, k, reach, gap, hop, thr):
    """True when the picture before frame k is seen again shortly after it: something only passed in front"""
    a, b = t[max(0, k - reach) : max(1, k - gap) : hop], t[k + gap : k + reach : hop]
    return bool(len(a) and len(b) and (_flat(a) @ _flat(b).T).max() > thr)


def scene_starts(t, fps):
    """first frame of every scene in a stack of tiny frames: hard cuts, dissolves and fades"""
    n = len(t)
    if n < 8:
        return []
    d = np.zeros(n, np.float32)
    whole = np.zeros(n, np.float32)
    for a in range(1, n, 2000):
        q = np.abs(t[a : a + 2000].astype(np.int16) - t[a - 1 : a - 1 + len(t[a : a + 2000])]).max(3)
        d[a : a + len(q)] = q.mean((1, 2))
        whole[a : a + len(q)] = (q > 8).mean((1, 2))
    r, hop = max(3, round(0.4 * fps)), max(1, round(0.2 * fps))
    calm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(d, r, mode="edge"), 2 * r + 1), 1)
    got = []
    for k in np.flatnonzero((whole > 0.5) & (d > np.maximum(9, 4 * calm + 4))):
        if d[k] < d[max(0, k - 2) : k + 3].max():
            continue
        p, q = max(0, k - r), min(n - 1, k + r)
        far = np.abs(t[p].astype(np.int16) - t[q]).mean()
        if far > 12 and _swap(t, k - 1, k)[3] < 0.15 and _alike(t[p], t[q]) < 0.85:
            clean = d[k] > 3 * max(d[k - 1], d[min(n - 1, k + 1)])  # one step and all is different
            if not _comes_back(
                t, k, round((1 if clean else 3) * fps), round(0.3 * fps), hop, 0.9 if clean else 0.78
            ):
                got.append((k, 2.0))
    # a dissolve: every part of the picture goes over to the next one at the same time
    for half in (0.2, 0.35, 0.7):
        w = max(2, round(half * fps))
        far = np.zeros(n, np.float32)
        for a in range(w, n - w, 2000):
            e = min(n - w, a + 2000)
            far[a:e] = np.abs(t[a - w : e - w].astype(np.int16) - t[a + w : e + w]).mean((1, 2, 3))
        last = -n
        top = np.lib.stride_tricks.sliding_window_view(np.pad(far, w // 2), 2 * (w // 2) + 1).max(1)
        for k in np.flatnonzero((far > 14) & (far > 0.9 * top))[:: max(1, round(fps / 15))]:
            if k - last <= w // 2:  # just found
                continue
            if (np.abs(t[k - w].astype(np.int16) - t[k + w]) > 15).mean() < 0.5:  # quick look first
                continue
            share, steady, apart, same, mid = _swap(t, k - w, k + w)
            if (
                share < 0.6
                or steady < 0.75
                or apart > max(3, 0.5 * w)
                or same > 0.12
                or abs(mid - k) > w // 3
            ):
                continue
            if _alike(t[k - w], t[k + w]) < 0.8 and not _comes_back(
                t, mid, 3 * round(fps), max(w, round(0.3 * fps)) + 2, hop, 0.65
            ):
                got.append((mid, steady * share))
                last = k
    keep = []
    for k, _ in sorted(got, key=lambda x: -x[1]):
        if k > 0.2 * fps and all(abs(k - q) > 0.6 * fps for q in keep):
            keep.append(k)
    return sorted(int(k) for k in keep)


def _fades(x):
    """True when all blocks go from the first look to the last one together, as a fade does and a hand doesn't"""
    x = x.astype(np.float32)
    ab = x[-1] - x[0]
    z = (ab * ab).sum(1)
    if len(x) < 3 or (z < 1).any():
        return len(x) < 3
    share = ((x[1:-1] - x[0]) * ab).sum(2) / z
    return float(share.std(1).max()) < 0.2


def there_and_back(t, fps, cuts, longest=4.0, most=300):
    """patches (or the whole picture) that change in one step and go back to what they were in one step, within a few seconds:
    captions, pop-ups, a frame from elsewhere. [(first, last frame, score, x, y, w, h in blocks)], strongest first"""
    n, gh, gw = t.shape[:3]
    found, edge = [], set()
    for c in cuts:
        edge.update(range(c - max(1, round(0.1 * fps)), c + max(2, round(0.1 * fps) + 1)))
    for step in sorted({1, max(1, round(0.13 * fps)), max(1, round(0.3 * fps))}):  # wide steps: fades
        u = t[::step]
        m = len(u)
        far = max(1, round(longest * fps / step))
        r = max(3, round(0.3 * fps / step))
        d = np.zeros((m, gh, gw), np.uint8)
        for a in range(1, m, 2000):
            q = u[a : a + 2000]
            d[a : a + len(q)] = np.abs(q.astype(np.int16) - u[a - 1 : a - 1 + len(q)]).max(3)
        for i in np.flatnonzero((d > 16).sum((1, 2)) > 1):
            if i * step in edge or i < 1 or i > m - 2:
                continue
            lo = max(1, i - r)
            busy = d[lo:i].mean(0) if i - lo > 1 else np.zeros((gh, gw), np.float32)
            y, x = np.nonzero((d[i] > 16) & (d[i] > 3 * busy + 8))  # a place that is always busy says nothing
            if len(y) < 2:
                continue
            end = min([m, i + far + 1] + [c // step for c in cuts if i * step < c])
            if end <= i + 1:
                continue
            size = d[i, y, x].astype(np.float32)
            left = np.abs(u[i + 1 : end, y, x].astype(np.int16) - u[i - 1, y, x]).max(2)
            back = (left < 0.35 * size) & (d[i + 1 : end, y, x] > 0.5 * size)
            k = int(back.sum(1).argmax())
            if back[k].sum() < 2 or (step > 1 and k < 2):
                continue
            mask = np.zeros((gh, gw), bool)
            mask[y[back[k]], x[back[k]]] = True
            j = i + k + 1  # the first frame without it
            for c in components(mask, 1):
                y1, x1 = c[:, 0], c[:, 1]
                if len(c) < 2:
                    continue
                amount = d[i, y1, x1].mean()
                whole = len(c) > 0.6 * gh * gw
                # things that are laid on stand still and come and go at once; hands and shadows slide in and out
                inside = (
                    np.median(d[i + 1 : j, y1, x1], 1).mean() / amount if j > i + 1 and not whole else 0.0
                )
                around = [np.median(d[q, y1, x1]) / amount for q in (i - 1, j + 1) if 0 < q < m]
                loose = max(around, default=0.0)
                if inside > (0.15 if step == 1 else 0.07) or loose > (0.35 if j > i + 1 else 0.2):
                    continue
                if step > 1 and not (
                    _fades(t[(i - 1) * step : i * step + 1, y1, x1])
                    and _fades(t[(j - 1) * step : j * step + 1, y1, x1])
                ):
                    continue
                y0, x0 = y1.min(), x1.min()
                sure = (
                    (1 - loose / 0.4) * (1 - inside / 0.2) * min(1, amount / 40) * min(1, len(c) / 6) ** 0.5
                )
                sure *= 1 if j > i + 1 else 0.7  # a single frame is often just something quick
                found.append(
                    (i * step, j * step - 1, float(sure), x0, y0, x1.max() + 1 - x0, y1.max() + 1 - y0)
                )
    keep = []
    for f in sorted(found, key=lambda f: -f[2]):
        if all(f[1] < g[0] - 2 or f[0] > g[1] + 2 for g in keep):
            keep.append(f)
        if len(keep) >= most:
            break
    return keep


def same_places(T, scene, thr=0.45):
    """pairs of scenes that may show the same place: [(likeness, scene, scene)], best first. likeness is how well two tiny
    pictures fit, one a little shifted if need be, times how many colours they share. T: tiny pictures, scene: number of each"""
    n, h, w, _ = T.shape
    q = (T // 32).astype(np.int32)
    q = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    hist = np.stack([np.bincount(x.ravel(), minlength=512) for x in q]) / (h * w)
    colours = np.stack([np.minimum(x, hist).sum(1) for x in hist])
    fit = np.zeros((n, n), np.float32)
    for dy in range(-(h // 6), h // 6 + 1, 2):
        for dx in range(-(w // 6), w // 6 + 1, 2):
            a = T[:, max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
            b = T[:, max(0, -dy) : h + min(0, -dy), max(0, -dx) : w + min(0, -dx)]
            fit = np.maximum(fit, _flat(a) @ _flat(b).T)
    c = np.maximum(fit, fit.T) * np.sqrt(colours)
    best = {}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = int(scene[i]), int(scene[j])
            if a != b and c[i, j] > max(thr, best.get((a, b), (0,))[0]):
                best[a, b] = (float(c[i, j]), a, b)
    return sorted(best.values(), reverse=True)


def index(v, most):
    """everything `index` prints, from the long scan"""
    z = long_scan(v)
    got, starts = stills(v, z["ids"], z["B"], z["T"], z["S"], most, cuts=z["cuts"])
    return z, got, starts


def scene_span(v, text):
    """'12' or '12-14' to seconds"""
    z = long_scan(v)
    st = [0, *z["cuts"]]
    p, _, q = text.partition("-")
    p, q = int(p), int(q or p)
    if not 1 <= p <= q <= len(st):
        raise ValueError(f"scenes go from 1 to {len(st)}")
    return float(v.pts[st[p - 1]]), float(v.pts[st[q]]) if q < len(st) else v.dur
