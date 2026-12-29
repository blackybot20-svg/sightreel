"""Sound against picture: which place in the picture makes a sound, and which known sound an unknown one is."""

import numpy as np

from ..latest import resolve
from ..util import die
from ..video import Video

try:
    import cv2
except ImportError:
    cv2 = None


def _motion(v, boxes, a, b):
    """for every box and frame how much changes, and how suddenly a movement ends"""
    w = 640 if v.W > 640 else v.W
    k = w / v.W
    h = max(2, round(v.H * k))
    i0, i1 = v.at(a) if a else 0, (v.at(b - 1e-6) + 1 if b else v.n)
    last, M = None, []
    cut = [tuple(int(round(q * k)) for q in (x, y, x + bw, y + bh)) for x, y, bw, bh in boxes]
    for _, f in v.stream(i0, i1, w, h):
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.int16)
        if last is None:
            M.append([0.0] * len(boxes))
        else:
            d = np.abs(g - last)
            M.append([float(np.maximum(d[y0:y1, x0:x1] - 4, 0).mean()) for x0, y0, x1, y1 in cut])
        last = g
    return v.pts[i0 : i0 + len(M)], np.array(M).T


def heard_from(path, boxes, parts=None, late=(-0.3, 1.0), start=None, end=None):
    """boxes: places that may make the sound (x, y, w, h). parts: [(start, end)] stretches with one source each (all in one if None).
    late: how much later than the picture the sound may run, the same for the whole film. Returns (late_by, how clear, table):
    table[part] = [(box number, score)], best first. A score is a lead: look at the pictures around the hits when two are close"""
    from .sound import Ear

    v = Video(resolve(str(path)))
    if not v.audio:
        die("no sound in this file")
    t, M = _motion(v, boxes, start, end)
    dt = float(np.median(np.diff(t)))
    ear = Ear(v)
    s = ear.attack
    parts = parts or [(float(t[0]), float(t[-1] + dt))]
    # movement, its sudden ends and its sudden starts; every box measured against itself
    L = np.sqrt(M)
    L = L - np.median(L, 1, keepdims=True)
    L = L / (np.quantile(np.abs(L), 0.9, axis=1, keepdims=True) + 0.15)
    pad = lambda x, n: np.pad(x, ((0, 0), (n, n)), mode="edge")
    P = pad(L, 2)
    before, after = (P[:, 1:-3] + P[:, 0:-4]) / 2, (P[:, 3:-1] + P[:, 4:]) / 2
    kinds = [np.maximum(before - after, 0), L, np.maximum(after - before, 0)]
    kinds = [np.minimum(q, 4) for q in kinds]
    lags = np.arange(late[0], late[1] + 1e-6, dt / 2)
    score = np.zeros((len(parts), len(boxes), len(lags)))
    for p, (a, b) in enumerate(parts):
        on = (s.t >= a) & (s.t < b)
        ts, y = s.t[on], np.minimum(s.y[on], np.quantile(s.y[on], 0.995))
        y = np.maximum(y - np.quantile(y, 0.6), 0)
        if y.sum() <= 0:
            continue
        for j, lag in enumerate(lags):
            i = np.clip(np.round((ts - lag - t[0]) / dt).astype(int), 0, len(t) - 1)
            for weight, K in zip((1.0, 0.5, 0.35), kinds):
                x = K[:, i]
                x = x - x.mean(1, keepdims=True)
                sd = np.sqrt((x**2).sum(1)) + 0.25 * np.sqrt(len(ts))
                score[p, :, j] += weight * (x @ (y - y.mean())) / sd / np.linalg.norm(y - y.mean())
    # the lag that serves all parts together
    top = np.sort(score, 1)[:, -1] - np.median(score, 1)
    total = top.sum(0)
    k = np.ones(3) / 3
    total = np.convolve(np.pad(total, 1, mode="edge"), k, "valid")
    j = int(np.argmax(total))
    far = np.abs(lags - lags[j]) > 0.1
    clear = float((total[j] - np.median(total)) / (np.std(total[far]) + 1e-9)) if far.any() else 0.0
    near = score[:, :, max(0, j - 2) : j + 3].max(2)
    table = [[(int(q), round(float(near[p, q]), 2)) for q in np.argsort(-near[p])] for p in range(len(parts))]
    return round(float(lags[j]), 3), round(clear, 1), table


def _look(ear, a, b, whole):
    """a sound as a small picture: 26 bands against time, steady noise taken out, loudness evened. whole=False: cut to the sound itself"""
    from ..audio import HOPS_PER_SECOND

    R = int(round(HOPS_PER_SECOND))

    i, j = max(0, int(a * R)), int(b * R) + 1
    k = np.array_split(np.arange(ear.mel.shape[1]), 26)
    bands = lambda m: np.stack([m[:, q].mean(1) for q in k], 1)
    floor = np.quantile(bands(ear.mel[max(0, i - 3 * R) : j + 3 * R]), 0.3, axis=0)
    x = np.maximum(bands(ear.mel[i:j]) - floor - 6, 0)
    x = (x[: len(x) // 2 * 2 : 2] + x[1 : len(x) // 2 * 2 : 2]) / 2
    if not whole:
        e = x.mean(1)
        on = np.nonzero(e > 0.12 * e.max())[0]
        # the longest run, gaps up to 0.12 s allowed (the silence inside "stop" or "right")
        cut = np.split(on, np.nonzero(np.diff(on) > 0.06 * R)[0] + 1)
        run = max(cut, key=lambda q: e[q].sum())
        x = x[run[0] : run[-1] + 1]
    n = np.sqrt((x**2).mean(1, keepdims=True)) + 4
    d = np.gradient(x, axis=0) if len(x) > 1 else x * 0
    return np.concatenate([x / n, d / n], 1)


def _far(k, x):
    """how well the known sound k is found somewhere inside x, a bit faster or slower"""
    C = np.sqrt(((k[:, None] - x[None]) ** 2).mean(2))
    n, m = C.shape
    D, L = np.full((n + 1, m + 1), np.inf), np.zeros((n + 1, m + 1))
    D[0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            o = [
                (D[i - 1, j - 1], 0.0, i - 1, j - 1),
                (D[i - 1, j], 0.1, i - 1, j),
                (D[i, j - 1], 0.1, i, j - 1),
            ]
            q, extra, a, b = min(o)
            D[i, j], L[i, j] = q + C[i - 1, j - 1] + extra, L[a, b] + 1
    return float((D[n] / np.maximum(L[n], 1)).min())


def same_sound(path, known, asked):
    """known: [(start, end, name)], asked: [(start, end)], all in one file. For each asked sound [(name, distance)], nearest first.
    Good for words of a few known speakers, a bird, a machine. Two names closer than about 5 % apart can't be told by this alone"""
    from .sound import Ear

    ear = Ear(Video(resolve(str(path))))
    K = [(name, _look(ear, a, b, False)) for a, b, name in known]
    out = []
    for a, b in asked:
        x = _look(ear, a, b, True)
        best = {}
        for name, k in K:
            best[name] = min(best.get(name, 9.0), round(_far(k, x), 3))
        out.append(sorted(best.items(), key=lambda q: q[1]))
    return out
