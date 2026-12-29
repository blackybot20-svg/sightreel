"""Thin layers seen edge on: cards in a packet, sheets, tiles. Counts them, and reads how two packets are woven together."""

import numpy as np
from PIL import Image

from .motion import gray, ncc
from .order import draw
from .pen import peak

UP = 4  # how much finer than the source the averaged picture is


def steady_view(v, i, crop, most=24, span=None):
    """the frames around frame i in which nothing moves, laid exactly on each other and averaged, UP times as large.
    the camera's shake makes this sharper than any one frame. gives (grey picture, first frame, last frame)"""
    x, y, w, h = crop
    r = int(round(0.6 * v.fps))
    a, b = span or (max(0, i - r), min(v.n - 1, i + r))
    got = {k: gray(f) for k, f in v.stream(a, b + 1, w, h, crop)}
    ref = got[i]
    m = max(2, min(6, h // 6, w // 6))

    def shift(g):
        dx, dy, fit = peak(ncc(g, ref[m : h - m, m : w - m]))
        return dx - m, dy - m, fit

    def moved(g, dx, dy):
        """does some small part differ, although the whole fits? one layer still falling is enough"""
        a = np.asarray(
            Image.fromarray(g).transform((w, h), Image.AFFINE, (1, 0, dx, 0, 1, dy), Image.BICUBIC)
        )
        q = np.abs(a - ref)[m : h - m, m : w - m]
        q = q[: q.shape[0] // 6 * 6, : q.shape[1] // 6 * 6]
        q = q.reshape(q.shape[0] // 6, 6, q.shape[1] // 6, 6).mean((1, 3))
        return q.max() > 12 + 3 * np.median(q)

    same = {i: (0.0, 0.0, 1.0)}
    for side in (range(i + 1, b + 1), range(i - 1, a - 1, -1)):
        for k in side:
            if k not in got:
                break
            s = shift(got[k])
            if not span and (s[2] < 0.9 or moved(got[k], s[0], s[1])):
                break
            same[k] = s
    use = sorted(same, key=lambda k: abs(k - i))[:most]
    acc, much = np.zeros((h * UP, w * UP), np.float32), 1e-6
    for k in use:
        dx, dy, _ = same[k]
        lay = lambda a: np.asarray(
            Image.fromarray(a).transform(
                (w * UP, h * UP), Image.AFFINE, (1 / UP, 0, dx, 0, 1 / UP, dy), Image.BICUBIC
            )
        )
        acc += lay(got[k] + 1)  # + 1, so that what a shift leaves empty weighs nothing
        much = much + (lay(np.ones_like(got[k])))
    return acc / np.maximum(much, 1e-3) - 1, min(use), max(use)


def profile(S):
    """brightness from top to bottom of a strip, with the layers' slant taken out (it may grow towards the top)"""
    h, w = S.shape
    xs = np.linspace(0, w - 1, min(w, 16)).round().astype(int)
    y = np.arange(h)[:, None]
    u = (np.arange(h)[:, None] / max(1, h - 1)) - 0.5
    k = max(3, h // 12) | 1

    def look(a, b, cols):
        q = y + (cols - (w - 1) / 2) * (a + b * u)
        i = np.clip(q, 0, h - 1.001)
        j = i.astype(int)
        f = i - j
        return (S[j, cols] * (1 - f) + S[j + 1, cols] * f).mean(1)

    def sharp(p):
        p = p - np.convolve(np.pad(p, k // 2, "edge"), np.ones(k) / k, "valid")
        return float((p * p).sum())

    best = (0.0, 0.0)
    for step, n in ((0.08, 6), (0.03, 3), (0.01, 3)):
        a0, b0 = best
        best = max(
            ((a0 + i * step, b0 + j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)),
            key=lambda q: sharp(look(*q, xs)),
        )
    return look(*best, np.arange(w)), best


def lines(p):
    """bright layers in a profile: [middle, in px from the top] and the usual distance of neighbours. a band too thick
    for one layer counts as several"""
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
    q = np.convolve(np.pad(p, 3, "edge"), k / k.sum(), "valid")
    lo, hi = np.percentile(q, 3), np.percentile(q, 97)
    top = [i for i in range(1, len(q) - 1) if q[i - 1] < q[i] >= q[i + 1] and q[i] > lo + 0.35 * (hi - lo)]
    keep = []
    for i in top:  # a real dip, however small, parts two layers
        if keep:
            dip = q[keep[-1] : i + 1].min()
            if min(q[i], q[keep[-1]]) - dip < 0.02 * (hi - lo):
                if q[i] > q[keep[-1]]:
                    keep[-1] = i
                continue
        keep.append(i)
    if len(keep) < 3:
        return [[i, i, i, 1, 1.0] for i in keep], 0.0
    gap = np.diff(keep)
    pitch = float(np.median(np.sort(gap)[: max(3, len(gap) // 3)]))
    out = []
    for i in keep:  # how far the bright band reaches to both sides, but not into the next line's half
        half = (q[i] + lo) / 2
        a = b = i
        while a > 0 and q[a - 1] > half and (a - 1 > i - 3 * pitch):
            a -= 1
        while b < len(q) - 1 and q[b + 1] > half and (b + 1 < i + 3 * pitch):
            b += 1
        out.append((i, a, b))
    bands = []
    for n, (i, a, b) in enumerate(out):
        if n and out[n - 1][0] >= a:
            a = (out[n - 1][0] + i) // 2
        if n + 1 < len(out) and out[n + 1][0] <= b:
            b = (out[n + 1][0] + i) // 2
        bands.append([i, a, b, max(1, int(round((b - a + 1) / pitch - 0.25))), (q[i] - lo) / (hi - lo)])
    return bands, pitch


def places(bands):
    """the middle of every layer, a thick band cut into as many as it holds"""
    out = []
    for i, a, b, m, _ in bands:
        out += [i] if m == 1 else list(a + (np.arange(m) + 0.5) * (b - a + 1) / m)
    return np.array(out, float)


def fill_up(sides, count):
    """makes the layers come out at the known number, for both sides together or for each: the thickest lines hold the
    missing ones; a faint line, or one of the two that lie closest, was none. gives how many were missing"""
    if len(count) == 1:
        short = count[0] - sum(q[3] for bands, _ in sides for q in bands)
        groups = [([q for bands, _ in sides for q in bands], short)] if short > 0 else []
    else:
        groups = [(bands, n - sum(q[3] for q in bands)) for (bands, _), n in zip(sides, count)]
        short = sum(abs(n) for _, n in groups)
    for bands, n in groups:
        for _ in range(min(n, 8)):
            q = max(bands, key=lambda q: (q[2] - q[1] + 1) / q[3] / (1 + 0.15 * q[3]))
            q[3] += 1
            q[4] = -1.0  # a guess: remembered as shaky
        for _ in range(min(-n, 8)):
            thick, faint = max(bands, key=lambda q: q[3] / (q[2] - q[1] + 1)), min(bands, key=lambda q: q[4])
            if 0 <= faint[4] < 0.75 * np.median([q[4] for q in bands]):
                bands.remove(faint)
            elif thick[3] > 1:
                thick[3] -= 1
            else:
                k = min(range(len(bands) - 1), key=lambda k: bands[k + 1][0] - bands[k][0])
                a, b = bands[k], bands.pop(k + 1)
                bands[k] = [(a[0] + b[0]) / 2, a[1], b[2], a[3], a[4]]
    return short


def heights(yl, yr):
    """the layers' heights over the lowest one, lowest first, for both sides"""
    base = max(yl.max(), yr.max())
    return [np.sort(base - q) for q in (yl, yr)]


def clues(up, t, beta, shift):
    """what the heights say, for layers t thick, when one layer in between opens a gap by beta * t: how well a gap
    fits 0, 1, 2 ... layers of the other side, and how well each layer fits right above each one of the other side"""
    n = len(up[0]), len(up[1])
    out = []
    for u, other in zip(up, n[::-1]):
        k = np.arange(other + 1)
        g = np.concatenate([[u[0] + t], np.diff(u)])[:, None]
        sd = t * (0.14 + 0.13 * np.sqrt(k))
        out.append(np.maximum(np.exp(-0.5 * ((g - t * (1 + beta * k)) / sd) ** 2) / sd * t, 1e-7))
    # a layer's height is made of its place in its own packet and its level in the whole. take the first away, and
    # what is left has to rise from layer to layer, whichever side they come from
    z = [u - (1 - beta) * t * np.arange(len(u)) for u in up]
    d = (z[0][:, None] - z[1][None] + shift * t) / (beta * t)
    over = lambda d: np.exp(-0.5 * ((d - 1.1) / CROSS) ** 2) + 1e-4
    return (*out, over(d), over(-d).T)


def weave(yl, yr, pitch, how=None, tries=300, seed=1):
    """which side each layer comes from, bottom first (True = left), from the lines seen on both sides. two things
    speak: a gap on one side is as wide as the layers of the other side that lie in it, and a layer that lies above
    one of the other side is seen higher. `how` from an earlier look saves time.
    gives (order, how sure each layer is, (t, beta, shift))"""
    up = heights(yl, yr)
    n = len(up[0]), len(up[1])
    best = None

    def look(t, beta, shift):
        nonlocal best
        f = clues(up, t, beta, shift)
        E = forward(f, n)
        w = (E[0][n] + E[1][n]) * np.exp(-0.5 * (shift / 0.4) ** 2)
        if best is None or w > best[0]:
            best = (w, f, E, (t, beta, shift))

    # first the layers' thickness, then how much the strips are shifted: they may not lie quite alike
    for t in np.array([0.95, 1, 1.05]) * how[0] if how else np.array([0.85, 0.95, 1.05, 1.15, 1.25]) * pitch:
        for beta in [how[1]] if how else (0.55, 0.65, 0.75, 0.85, 1.0):
            look(t, beta, 0)
    for shift in (-0.3, 0.3, -0.6, 0.6):
        look(*best[3][:2], shift)
    w, f, E, how = best
    if not w > 0:
        return None
    z = E[0][n] + E[1][n]
    rng = np.random.default_rng(seed)
    votes = []
    for _ in range(tries):
        l, r = n
        side = int(rng.random() * z > E[0][l, r])
        out = []
        while l + r:
            own, oth = (l, r) if side == 0 else (r, l)
            m = int(draw(run_weights(f, E, side, own, oth)[None], rng)[0]) + 1
            out += [side == 0] * m
            l, r = (l - m, r) if side == 0 else (l, r - m)
            side = 1 - side
        votes.append(out[::-1])
    votes = np.array(votes)
    # the try that agrees best with all others is the answer
    share = votes.mean(0)
    k = (votes * share + ~votes * (1 - share)).sum(1).argmax()
    order = votes[k]
    return order, np.where(order, share, 1 - share), how


def settle(sides, tops, how, most=250):
    """in which lines do the layers lie that weren't seen by themselves? tries other lines for them and keeps what
    makes the two sides fit best"""
    t = how[0]
    one = np.median([q[2] - q[1] + 1 for bands, _ in sides for q in bands if q[4] >= 0])
    thick = lambda q, m: -0.5 * ((q[2] - q[1] + 1 - one - 0.85 * (m - 1) * t) / (0.3 * t)) ** 2

    def score():
        up = heights(*[places(b) + y for (b, _), y in zip(sides, tops)])
        E = forward(clues(up, *how), (len(up[0]), len(up[1])))
        z = E[0][-1, -1] + E[1][-1, -1]
        return np.log(z + 1e-300) + sum(thick(q, q[3]) for bands, _ in sides for q in bands)

    now, used = score(), 0
    while used < most:
        best = None
        for bands, _ in sides:
            for a in [q for q in bands if q[3] > 1]:
                near = sorted(
                    (q for q in bands if q is not a), key=lambda q: thick(q, q[3]) - thick(q, q[3] + 1)
                )[:8]
                for b in near:
                    a[3], b[3] = a[3] - 1, b[3] + 1
                    z, used = score(), used + 1
                    if best is None or z > best[0]:
                        best = z, a, b
                    a[3], b[3] = a[3] + 1, b[3] - 1
        if best is None or best[0] < now + 0.1:
            break
        now, a, b = best
        a[3], b[3], b[4] = a[3] - 1, b[3] + 1, -1.0


def read_weave(strips, tops, count=None):
    """the whole way from two strips to (order, sure, lines seen, how many were missing, px of one layer)"""
    got = [lines(profile(c)[0]) for c in strips]
    if any(not b[1] for b in got):
        return None
    seen = [sum(q[3] for q in b) for b, _ in got]
    pitch = sum(b[1] for b in got) / 2
    short = fill_up(got, count) if count else 0
    at = lambda: [places(b) + t for (b, _), t in zip(got, tops)]
    r = weave(*at(), pitch)
    if r and short > 0:  # which lines hold the unseen layers? the two sides together tell
        settle(got, tops, r[2])
        r = weave(*at(), pitch, r[2]) or r
    if not r:
        return None
    return dict(order=r[0], sure=r[1], how=r[2], seen=seen, short=short, pitch=pitch / UP, at=at())


def agree(reads):
    """the reading most like the others. a layer is only as sure as the share of the readings that say the same"""
    main = [r for r in reads if len(r["order"]) == len(reads[0]["order"])]
    k = max(range(len(main)), key=lambda k: (sum((main[k]["order"] == r["order"]).sum() for r in main), -k))
    share = np.mean([main[k]["order"] == r["order"] for r in main], 0)
    far = [r["order"] for r in main if (r["order"] != main[k]["order"]).mean() > 0.1]
    return main[k] | dict(sure=np.minimum(main[k]["sure"], share), other=far[0] if far else None)


LONG = 16  # no run is longer than this
CROSS = 0.6  # how far a layer may lie from where it should be, compared to the one below from the other side


def run_weights(f, E, side, own, oth):
    """for runs of 1, 2, 3 ... layers of one side that end at (own, oth): the weight of all ways up to there.
    a run fills one gap of the other side, has none itself, and lies above the other side's last layer"""
    k = np.arange(1, min(own, LONG) + 1)
    prev = E[1 - side][own - k, oth] if side == 0 else E[1 - side][oth, own - k]
    if oth == 0:
        prev = np.where(own == k, 1.0, 0.0)
    w = prev * (f[1 - side][oth, k] if oth < len(f[1 - side]) else 1.0)
    w = w * np.concatenate([[1.0], np.cumprod(f[side][own - k[:-1], 0])])
    if oth:
        w = w * f[2 + side][own - k, oth - 1]
    return w


def forward(f, n):
    """weight of all weaves up to (l, r) that end with a run of the left, and of the right"""
    A, B = n
    E = np.zeros((2, A + 1, B + 1))
    inner = []  # [side][own][k - 1]: the k - 1 gaps inside a run of k that ends at own hold nothing
    for side, m in enumerate(n):
        t = np.zeros((m + 1, LONG))
        for own in range(1, m + 1):
            k = np.arange(1, min(own, LONG) + 1)
            t[own, : len(k)] = np.concatenate([[1.0], np.cumprod(f[side][own - k[:-1], 0])])
        inner.append(t)
    fill = [np.vstack([f[s], np.ones(f[s].shape[1])]) for s in (0, 1)]
    r = np.arange(B + 1)
    for l in range(A + 1):
        if l:  # all r at once: a run of k from the left stands on weaves that end with the right
            k = np.arange(1, min(l, LONG) + 1)
            w = E[1][l - k] * fill[1][r][:, k].T * inner[0][l, k - 1][:, None]
            w[:, 1:] *= f[2][l - k][:, r[1:] - 1]
            w[:, 0] = np.where(k == l, inner[0][l, k - 1] * fill[1][0, k], 0)
            E[0][l] = w.sum(0)
        k = np.arange(1, min(B, LONG) + 1)
        i = r[:, None] - k  # and for a run from the right the ones that end with the left, in the same row
        ok = i >= 0
        i = np.maximum(i, 0)
        below = E[0][l][i] if l else (i == 0).astype(float)
        w = below * fill[0][l, k] * inner[1][r][:, k - 1] * ok
        if l:
            w = w * f[3][np.minimum(i, B - 1), l - 1]
        E[1][l] = w.sum(1)
    E[:, 0, 0] = 0
    return E


def as_runs(order, sure=None):
    """'R3 L1 R2?' from the bottom; ? where the reading is shaky"""
    out, i = [], 0
    while i < len(order):
        j = i
        while j < len(order) and order[j] == order[i]:
            j += 1
        shaky = sure is not None and sure[i:j].min() < 0.85
        out.append(f"{'L' if order[i] else 'R'}{j - i}{'?' if shaky else ''}")
        i = j
    return " ".join(out)


def strip(g, x, y, h, w, slant):
    """one frame's profile of a strip, UP times as fine as the source, along the slant found before"""
    a, b = slant
    im = np.asarray(Image.fromarray(g[y : y + h, x : x + w]).resize((w * UP, h * UP), Image.BICUBIC))
    H, W = im.shape
    cols = np.arange(W)
    q = np.arange(H)[:, None] + (cols - (W - 1) / 2) * (a + b * (np.arange(H)[:, None] / (H - 1) - 0.5))
    i = np.clip(q, 0, H - 1.001)
    j = i.astype(int)
    f = i - j
    return (im[j, cols] * (1 - f) + im[j + 1, cols] * f).mean(1)


def block(bands, pitch):
    """the longest row of lines without a gap: the packet itself, not what lies above or below it"""
    rows = [[bands[0]]]
    for q in bands[1:]:
        if q[1] - rows[-1][-1][2] > 2 * pitch:
            rows.append([])
        rows[-1].append(q)
    return max(rows, key=lambda r: r[-1][2] - r[0][1])


def lifting(cost):
    """cost[t, m] = how badly frame t fits when the m lowest layers are gone. m can only grow: the cheapest way through"""
    n, k = cost.shape
    D, back = cost[0].copy(), np.zeros((n, k), int)
    for t in range(1, n):
        i = np.arange(k)
        low = np.minimum.accumulate(D)
        i = np.maximum.accumulate(np.where(D <= low, i, 0))
        back[t], D = i, D[i] + cost[t]
    m = np.zeros(n, int)
    m[-1] = D.argmin()
    for t in range(n - 1, 0, -1):
        m[t - 1] = back[t][m[t]]
    return m


def falling(v, i0, i1, boxes, count=None, held=None, most=24):
    """two packets held still, whose layers drop from below one by one: when does each layer leave its place?
    gives for both sides (profiles, one a frame; the layers' places, lowest first; the frame each one left in)"""
    bx, by = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    crop = (bx, by, x1 - bx, y1 - by)
    # the packets may still be on their way up at the start: begin where they first come to rest
    last, move = None, []
    for _, f in v.stream(i0, min(i1, i0 + int(1.2 * v.fps)) + 1, *crop[2:], crop):
        g = np.stack(
            [
                gray(f)[y - by : y - by + h, x - bx : x - bx + w].mean(1)
                for x, y, w, h in boxes
                if h == boxes[0][3]
            ]
        )
        if last is not None:
            move.append(float(np.percentile(np.abs(g - last), 80)))
        last = g
    calm = np.array([max(move[k : k + 3]) for k in range(max(1, len(move) - 3))])
    i0 = (
        held if held is not None else i0 + int(np.nonzero(calm <= 1.25 * np.percentile(calm, 15) + 0.2)[0][0])
    )
    view, _, _ = steady_view(v, i0, crop, most, (i0, min(v.n - 1, i0 + 3)))
    side = []
    for x, y, w, h in boxes:
        ref, slant = profile(view[(y - by) * UP : (y - by + h) * UP, (x - bx) * UP : (x - bx + w) * UP])
        bands, pitch = lines(ref)
        side.append(dict(box=(x - bx, y - by, h, w), slant=slant, ref=ref, bands=bands, pitch=pitch, rows=[]))
    if any(not s["pitch"] for s in side):
        return None
    for s in side:
        s["bands"] = block(s["bands"], s["pitch"])
        a, b = min(q[1] for q in s["bands"]), max(q[2] for q in s["bands"]) + 1
        s["high"], s["at"] = b - a, np.sort(places(s["bands"]))[::-1]
        s["seen"] = len(s["at"])
    if count and len(count) == 1:  # only the whole is known: share it out by height
        n = round(count[0] * side[0]["high"] / (side[0]["high"] + side[1]["high"]))
        count = (n, count[0] - n)
    for s, n in zip(side, count or (0, 0)):
        if n:  # a squared packet has even layers, so their places follow from its height
            b = max(q[2] for q in s["bands"]) + 1
            s["pitch"] = s["high"] / n
            s["at"] = b - (np.arange(n) + 0.5) * s["pitch"]
    for s in side:
        # rows of the packet, from its top down to below each layer: held(m) = the rows above the m lowest layers
        top = int(s["at"][-1] - s["pitch"] / 2)
        s["top"] = max(0, top)
        s["cut"] = [int(round(y + s["pitch"] / 2)) - s["top"] for y in s["at"]] + [0]
        r = s["ref"][s["top"] : s["top"] + s["cut"][0]]
        s["odd"] = (
            0.3 * (np.percentile(r, 95) - np.percentile(s["ref"], 5))
        ) ** 2  # a row that isn't the packet's own
        s["cost"] = []
        s["off"] = 0
    for k, f in v.stream(i0, i1 + 1, *crop[2:], crop):
        g = gray(f)
        for s in side:
            p = strip(g, *s["box"], s["slant"])
            y = np.arange(s["top"], s["top"] + s["cut"][0])
            best = None
            # the camera's shake, up or down. each side by itself: the layers slant, so a shake sideways moves them apart
            for e in (0, -1, 1, -2, 2):
                at = s["off"] + e
                q = p[np.clip(y + at, 0, len(p) - 1)] - s["ref"][np.clip(y, 0, len(p) - 1)]
                c = np.concatenate([[0], np.cumsum(np.minimum(q * q, 4 * s["odd"]) - s["odd"])])[s["cut"]]
                z = c.min() + 0.3 * abs(e) * s["odd"] * s["pitch"]
                if best is None or z < best[0]:
                    best = z, at, c
            s["off"] = best[1]
            s["rows"].append(p[np.clip(np.arange(len(p)) + best[1], 0, len(p) - 1)])
            s["cost"].append(best[2])
    for s in side:
        s["rows"] = np.array(s["rows"])
        gone = lifting(np.array(s["cost"]))
        s["left"] = np.array(
            [np.nonzero(gone > k)[0][0] if gone[-1] > k else len(gone) for k in range(len(s["at"]))]
        )
    return side, i0


def merged(tl, tr, end):
    """two lists of leaving times as runs from the bottom. what left in the same frame goes in brackets, runs whose
    order hangs on a single frame get a ?"""
    out = []  # [side, count, first time, last time]
    for t in sorted(set(tl) | set(tr)):
        l, r = int((tl == t).sum()), int((tr == t).sum())
        if t >= end:
            out.append(["?", l + r, t, t])
        elif l and r:
            out.append([f"(L{l} R{r})", 0, t, t])
        elif out and out[-1][0] == ("L" if l else "R"):
            out[-1][1] += l + r
            out[-1][3] = t
        else:
            out.append(["L" if l else "R", l + r, t, t])
    word = []
    for i, (c, n, a, b) in enumerate(out):
        close = (i > 0 and a - out[i - 1][3] < 2) or (i + 1 < len(out) and out[i + 1][2] - b < 2)
        word.append(c if not n else f"{c}{n}" + ("?" if close and c != "?" else ""))
    return " ".join(word)
