"""Shapes that only movement shows: every single picture is noise, but the noise inside the shape goes another way."""

import numpy as np

from .util import die, side_by_side

try:
    import cv2
except ImportError:
    cv2 = None

REACH = 60  # the longest step from frame to frame that is looked for, in px


def step_map(F):
    """how well the pictures fit the ones after them for every step, summed up: one sharp peak for each layer that slides"""
    h, w = F[0].shape
    G = [cv2.dft(f - f.mean(), flags=cv2.DFT_COMPLEX_OUTPUT) for f in F]
    c = np.zeros((h, w), np.float32)
    for a, b in zip(G, G[1:]):
        x = cv2.mulSpectrums(b, a, 0, conjB=True)
        x /= np.linalg.norm(x, axis=2, keepdims=True) + 1e-3
        c += cv2.dft(x, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    return np.fft.fftshift(c) / max(1, len(F) - 1)


def layers(c, most=3):
    """[(dy, dx, how far it stands out)]: the strongest steps, the clearest first"""
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    ry, rx = min(REACH, cy - 2), min(REACH, cx - 2)
    q = c[cy - ry : cy + ry + 1, cx - rx : cx + rx + 1].copy()
    noise = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    out = []
    for _ in range(most):
        y, x = np.unravel_index(int(q.argmax()), q.shape)
        top = float(q[y, x])
        at = []
        for p, n, line in ((y, q.shape[0], q[:, x]), (x, q.shape[1], q[y])):  # between two pixels too
            sub = 0.0
            if 0 < p < n - 1:
                a, b = max(float(line[p - 1]), 0), max(float(line[p + 1]), 0)
                sub = (b - a) / (top + max(a, b)) if max(a, b) > 0.25 * top else 0.0
            at.append(p + sub)
        out.append((at[0] - ry, at[1] - rx, top / noise))
        q[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = -9
    return out


def misfit(F, d):
    """for every place: how badly the picture moved by d fits the next one, averaged over all pictures"""
    h, w = F[0].shape
    M = np.float32([[1, 0, d[1]], [0, 1, d[0]]])
    s = np.zeros((h, w), np.float32)
    for a, b in zip(F, F[1:]):
        moved = cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        s += np.minimum(cv2.absdiff(moved, b), 120)
    return s / max(1, len(F) - 1)


def sharp(maps, soft=0):
    """how much stands out in the mean of these maps, the edges of the picture left out. soft: blurred first, so grain doesn't count"""
    m = np.mean(maps, 0)
    if soft:
        m = cv2.GaussianBlur(m, (0, 0), soft)
    rim = max(4, round(0.05 * min(m.shape)))
    return float(m[rim:-rim, rim:-rim].std())


def together(maps, solid=False):
    """a shape that wanders over the picture would smear: moves every map onto the middle one where that fits clearly better.
    solid: go by the outline alone, not by the grain inside, which may stand still while the outline wanders over it"""
    mid = len(maps) // 2
    h, w = maps[mid].shape
    k = 240 / max(h, w)
    size = (max(16, round(w * k)), max(16, round(h * k)))
    small = [cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in maps]
    rim = max(3, round(0.03 * min(size)))
    small = [q[rim:-rim, rim:-rim] for q in small]  # the edges of the picture never fit
    if solid:
        for i, q in enumerate(small):
            q = cv2.GaussianBlur(q, (0, 0), 2.5)
            lo, hi = np.percentile(q, [30, 98])
            small[i] = np.clip((q - lo) / max(hi - lo, 1e-6) * 3 - 1, 0, 1).astype(np.float32)
    window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
    like = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    out, last = list(maps), {mid: (0.0, 0.0)}
    for way in (1, -1):
        for i in range(mid + way, len(maps) if way > 0 else -1, way):
            # neighbours look most alike, so the way is added up from one to the next
            a, b = small[i - way], small[i]
            (dx, dy), _ = cv2.phaseCorrelate(b, a, window)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            if (
                like(cv2.warpAffine(b, M, b.shape[::-1], borderMode=cv2.BORDER_REPLICATE), a)
                < like(b, a) + 0.03
            ):
                dx = dy = 0.0
            x, y = last[i] = last[i - way][0] + dx, last[i - way][1] + dy
            if max(abs(x), abs(y)) > 0.7:
                M = np.float32([[1, 0, x / k], [0, 1, y / k]])
                out[i] = cv2.warpAffine(maps[i], M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out if sharp(out) > 1.1 * sharp(maps) else maps


def reveal(v, i0, i1, crop=None, part=8):
    """(grey picture of what moves differently, [(step of the ground, step of the shape or None, how clear each)] over time)"""
    if cv2 is None:
        die("reveal needs two more packages: pip install 'sightreel[lab]'")
    w, h = crop[2:] if crop else (v.W, v.H)
    F = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for _, f in v.stream(i0, i1, w, h, crop)]
    if len(F) < 4:
        die("reveal needs at least four frames")
    # a short part at a time, because the speed may change
    n = max(1, round((len(F) - 1) / part))
    edge = np.linspace(0, len(F) - 1, n + 1).round().astype(int)
    parts = [F[a : b + 1] for a, b in zip(edge, edge[1:]) if b - a >= 3]
    found = side_by_side(lambda P: layers(step_map(P)), [(P,) for P in parts])

    def one(P, L):
        ground, shape = L[0], L[1]
        if shape[2] < 100:  # nothing else slides: the shape is where the ground's step doesn't fit
            return misfit(P, ground), None
        return misfit(P, ground) - misfit(P, shape), shape

    def smooth(maps, soft):
        out = []
        for m in maps:
            m = cv2.GaussianBlur(m, (0, 0), soft)
            if out and float((m * out[0]).mean() - m.mean() * out[0].mean()) < 0:
                m = -m  # ground and shape changed places
            out.append(m)
        return out

    soft = max(1.5, min(w, h) / 220)
    done = side_by_side(one, zip(parts, found))
    steps = [(L[0], shape) for (_, shape), L in zip(done, found)]
    maps = smooth([m for m, _ in done], soft)
    best = together(maps)
    # a shape that wanders fast smears within one part already: the same again from every two steps
    pairs = [(P[i : i + 3], L) for P, L in zip(parts, found) for i in range(0, len(P) - 2, 2)]
    if len(pairs) > len(parts):
        fine = together(smooth([m for m, _ in side_by_side(one, pairs)], 1.5 * soft), solid=True)
        if sharp(fine, 3 * soft) > 1.05 * sharp(best, 3 * soft):
            best = fine
    m = np.mean(best, 0)
    lo, hi = np.percentile(m, [2, 98])
    return np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8), steps
