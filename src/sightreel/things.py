"""things: every thing you name followed through the film, shown side by side over time, with what is odd about how it goes."""

import numpy as np
from PIL import Image, ImageDraw

from .sheets import tokens, write
from .util import font

try:
    import cv2
except ImportError:
    cv2 = None


def _spots(g, box):
    """good points on the thing: inside the oval that fits the box, where there is less backdrop"""
    x, y, w, h = (float(q) for q in box)
    m = np.zeros_like(g)
    c = (int(x + w / 2), int(y + h / 2))
    cv2.ellipse(m, c, (max(3, int(w * 0.46)), max(3, int(h * 0.46))), 0, 0, 360, 255, -1)
    p = cv2.goodFeaturesToTrack(g, 90, 0.01, 3, mask=m, blockSize=3)
    return np.zeros((0, 2), np.float32) if p is None else p[:, 0]


def _colours(f, box):
    """what colours the thing has, the middle counting most"""
    x, y, w, h = box
    q = _patch(f, (x + 0.15 * w, y + 0.15 * h, 0.7 * w, 0.7 * h)) >> 5
    if not q.size:
        return np.zeros(512)
    n = np.bincount((q[..., 0].astype(int) * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512)
    return n / n.sum()


def _patch(f, box):
    x, y, w, h = (int(round(q)) for q in box)
    x, y = max(0, x), max(0, y)
    return f[y : y + max(4, h), x : x + max(4, w)]


def _find(f, patch, near, reach):
    """(top left, how unlike) of the place around `near` that looks most like the patch"""
    h, w = patch.shape[:2]
    x0, y0 = max(0, int(near[0] - reach)), max(0, int(near[1] - reach))
    part = f[y0 : int(near[1] + h + reach), x0 : int(near[0] + w + reach)]
    if part.shape[0] < h or part.shape[1] < w or min(h, w) < 3:
        return None
    r = cv2.matchTemplate(part, patch, cv2.TM_SQDIFF)
    _, _, at, _ = cv2.minMaxLoc(r)
    return (x0 + at[0], y0 + at[1]), float(np.sqrt(r[at[1], at[0]] / patch.size))


def _near(f, box, seen):
    """how far the picture in the box is from what was seen in it a frame ago (middle part, 0 = the same)"""
    x, y, w, h = box
    q = _patch(f, (x + 0.12 * w, y + 0.12 * h, 0.76 * w, 0.76 * h)).astype(float)
    m = tuple(min(a, b) for a, b in zip(q.shape[:2], seen.shape[:2]))
    if min(m) < 3:
        return 99.0
    return float(np.sqrt(np.median(((q[: m[0], : m[1]] - seen[: m[0], : m[1]]) ** 2).mean(2)) + 1)) + float(
        np.abs(q[: m[0], : m[1]] - seen[: m[0], : m[1]]).mean()
    )


def _middle(f, box):
    x, y, w, h = box
    return _patch(f, (x + 0.12 * w, y + 0.12 * h, 0.76 * w, 0.76 * h)).astype(float)


def go(F, G, way, k, box, end, flips):
    """follow a box from frame k to frame end (either way): [(frame, box, size against the start, degrees turned, alike)]"""
    d = 1 if end > k else -1
    box = np.array(box, float)
    first, seen, mid = _patch(F[k], box), _patch(F[k], box), _middle(F[k], box)
    size, deg, step, out = 1.0, 0.0, np.zeros(2), []
    look, unlike = _colours(F[k], box), 0
    H, W = G[k].shape
    lk = dict(winSize=(13, 13), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for i in range(k + d, end + d, d):
        p, tries = _spots(G[i - d], box), []
        C = np.linalg.inv(way[i]) if d > 0 else way[i - d]
        if len(p) >= 4:
            guess = (p + step).astype(np.float32)
            q, st, _ = cv2.calcOpticalFlowPyrLK(G[i - d], G[i], p[:, None], guess[:, None].copy(), **lk)
            r, s2, _ = cv2.calcOpticalFlowPyrLK(G[i], G[i - d], q, p[:, None].copy(), **lk)
            ok = (st[:, 0] > 0) & (s2[:, 0] > 0) & (np.linalg.norm(r[:, 0] - p, axis=1) < 0.8)
            a, b = p[ok], q[ok, 0]
            # what moves by itself in the box, and all there is in it: the picture decides which one is the thing
            own = (
                np.linalg.norm(b - (a @ C[:2, :2].T + C[:2, 2]), axis=1) > 0.35
                if len(a)
                else np.zeros(0, bool)
            )
            for keep in (own, ~own) if own.any() else (~own,):
                if keep.sum() < 4 or keep.mean() < 0.15:
                    continue
                M, on = cv2.estimateAffinePartial2D(a[keep], b[keep], ransacReprojThreshold=1.0)
                if M is None or on.sum() < 4:
                    continue
                s = float(np.hypot(M[0, 0], M[1, 0]))
                if on.sum() < 7 or not 0.9 < s < 1.11 or on.mean() < 0.4:  # too few to tell more than the way
                    e = np.median(b[keep][on[:, 0] > 0] - a[keep][on[:, 0] > 0], axis=0)
                    M, s = np.array([[1, 0, e[0]], [0, 1, e[1]]], float), 1.0
                c = M @ [box[0] + box[2] / 2, box[1] + box[3] / 2, 1]
                wh = box[2:] * s
                nb = np.array([*(c - wh / 2), *wh])
                tries.append((_near(F[i], nb, mid), nb, s, float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))))
        if not tries or min(q[0] for q in tries) > 25:
            far = 0.4 * max(box[2:]) + np.abs(step).max() * 1.5 + 6
            for patch in (seen, first):
                r = _find(F[i], patch, box[:2] + step, far)
                if r:
                    nb = np.array([*r[0], *box[2:]], float)
                    tries.append((_near(F[i], nb, mid) + 4, nb, 1.0, 0.0))
        if tries and min(q[0] for q in tries) > 14:  # is it itself, seen in a mirror?
            other = seen[:, ::-1].copy()
            even = np.abs(other.astype(float) - seen).mean() < 16  # it has no left and right
            r = None if even else _find(F[i], other, box[:2] + step, 0.35 * box[2] + np.abs(step).max() + 6)
            if r:
                nb = np.array([*r[0], *box[2:]], float)
                off = _near(F[i], nb, _middle(other, (0, 0, *box[2:])))
                if off < 0.6 * min(q[0] for q in tries):
                    tries = [(off, nb, 1.0, 0.0)]
                    flips.append(i)
        if not tries:
            break
        off, new, s, t = min(tries, key=lambda q: q[0])
        size *= s
        deg += t
        step = new[:2] - box[:2]
        box = new
        inside = (
            (min(box[0] + box[2], W) - max(box[0], 0)) / box[2],
            (min(box[1] + box[3], H) - max(box[1], 0)) / box[3],
        )
        if min(inside) < 0.4:
            break
        # something else in the box for a while: it was lost, or it is hidden
        same = np.minimum(look, _colours(F[i], box)).sum()
        unlike = unlike + 1 if same < 0.4 else 0
        out.append((i, box.copy(), size, deg, same if min(inside) > 0.985 else 0.0))
        if unlike >= 5:
            return out[:-5]
        seen, mid = _patch(F[i], box), _middle(F[i], box)
    return out


def follow_all(v, i0, i1, named, k, way):
    """{name: dict(i, box (n, 4), size, deg)} in source pixels. named: {name: (time, x, y, w, h)}"""
    W, H = max(2, round(v.W * k)), max(2, round(v.H * k))
    F = [f for _, f in v.stream(i0, i1, W, H)]
    G = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    Z = np.diag([k, k, 1.0])
    way = [Z @ M @ np.linalg.inv(Z) for M in way]
    out = {}
    for name, (t, *b) in named.items():
        j = int(np.clip(v.at(t) - i0, 0, len(F) - 1))
        b = np.array(b, float) * k
        flips = []
        L = go(F, G, way, j, b, 0, flips)[::-1] if j > 0 else []
        L.append((j, b, 1.0, 0.0, 1.0))
        if j < len(F) - 1:
            L += go(F, G, way, j, b, len(F) - 1, flips)
        out[name] = dict(
            i=np.array([q[0] for q in L]),
            box=np.array([q[1] for q in L]) / k,
            size=np.array([q[2] for q in L]),
            deg=np.array([q[3] for q in L]),
            sure=np.array([q[4] for q in L]),
            flips=sorted(flips),
        )
        out[name]["spin"] = spin(F, out[name], k) if len(L) > 8 else (np.zeros(0),) * 3
    return out


def on_ground(way, T):
    """middles with the camera taken out: where the thing is on the backdrop of its first frame"""
    M, out = np.eye(3), []
    for n, i in enumerate(T["i"]):
        if n:
            for j in range(T["i"][n - 1] + 1, i + 1):
                M = M @ way[j]
        x, y, w, h = T["box"][n]
        q = M @ [x + w / 2, y + h / 2, 1]
        out.append(q[:2] / q[2])
    return np.array(out)


def spin(F, T, k):
    """degrees a frame that something round turns about the middle of its box (clockwise +), and how clear that is"""
    side, rays = 72, 180
    crops = []
    for i, (x, y, w, h) in zip(T["i"], T["box"] * k):
        m = np.float32([[w / side, 0, x], [0, h / side, y]])
        crops.append(cv2.warpAffine(F[i], m, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    X = np.array(crops, np.float32)
    X -= np.median(X[:: max(1, len(X) // 60)], axis=0)
    X = np.array(
        [
            cv2.warpPolar(q, (26, rays), (side / 2 - 0.5, side / 2 - 0.5), side / 2, cv2.INTER_LINEAR)[
                :, 6:
            ].reshape(rays, -1)
            for q in X
        ]
    )
    X -= X.mean(1, keepdims=True)
    Z = np.fft.rfft(X, axis=1)
    power = np.sqrt((X**2).sum((1, 2)))
    c = (
        np.fft.irfft((Z[1:] * np.conj(Z[:-1])).sum(2), n=rays, axis=1)
        / (power[1:] * power[:-1] + 1e-3)[:, None]
    )
    most = 20  # 40 degrees a frame
    c = np.concatenate([c[:, -most:], c[:, : most + 1]], 1)
    j = c.argmax(1)
    e = np.clip(j, 1, 2 * most - 1)
    r = np.arange(len(c))
    l, m, n = c[r, e - 1], c[r, e], c[r, e + 1]
    part = np.where(np.abs(l - 2 * m + n) > 1e-6, 0.5 * (l - n) / (l - 2 * m + n), 0)
    return (j - most + np.clip(part, -0.5, 0.5)) * 2.0, c.max(1), power[1:]


def turning(T, t, fps):
    """what a wheel, a rotor or a tumbling thing does"""
    said = []
    v, clear, power = T["spin"]
    n = 5
    if len(v) < 3 * n:
        return said
    v = np.where(clear > 0.55, v, np.nan)
    if np.isnan(v).mean() < 0.4 and np.median(power) > 60:
        v = np.interp(np.arange(len(v)), np.flatnonzero(~np.isnan(v)), v[~np.isnan(v)])
        v = np.array([np.median(v[max(0, i - 2) : i + 3]) for i in range(len(v))])
        g = np.cumsum(v)
        one = max(g.max() - g[0], g[0] - g.min(), np.ptp(g))
        if one > 100:
            up, down = v > 0.8, v < -0.8
            if min(np.abs(v[up]).sum(), np.abs(v[down]).sum()) > 60:
                first, second = (up, down) if np.flatnonzero(up)[0] < np.flatnonzero(down)[0] else (down, up)
                at = np.flatnonzero(second)[0]
                said.append(
                    (
                        0.3,
                        f"{t[at]:.2f} s: its turning REVERSES, {'clockwise' if first is up else 'counterclockwise'} before",
                    )
                )
            fast = np.abs(v) > 0.8
            said.append(
                (
                    0.02,
                    f"turns {'clockwise' if g[-1] > g[0] else 'counterclockwise'}, about {np.median(np.abs(v[fast])) * fps:.0f} degrees/s, turning {fast.mean():.0%} of the time",
                )
            )
            for j in range(n, len(v) - 2 * n):
                x, y = np.abs(v[j - n : j]), np.abs(v[j + 2 : j + 2 + n])
                if np.median(x) > 3 and x[-2:].min() > 0.7 * np.median(x) and y.max() < 0.1 * np.median(x):
                    said.append(
                        (
                            0.25,
                            f"{t[j + 1]:.2f} s: its turning STOPS DEAD from {np.median(x) * fps:.0f} degrees/s",
                        )
                    )
                    break
    return said


def odd(name, T, P, pts, fps, short):
    """what a person would call odd, measured. P: places on the ground"""
    said, n = [], len(P)
    # judge only where the thing is whole and still looks like itself, a while before it gets lost or hidden too
    r = max(3, round(0.12 * fps))
    bad = np.convolve(T["sure"] < 0.6, np.ones(2 * r + 1), "same") > 0
    bad[: 2 if T["i"][0] == 0 else r] = True
    if T["i"][-1] < len(pts) - 1:
        bad[-3 * r :] = True
    if n < 6:
        return [f"{name}: seen in {n} frames only"]
    t = pts[T["i"]]
    d = np.diff(P, axis=0)
    v = np.linalg.norm(d, axis=1)
    least = max(1.2, 0.0022 * short)  # a clear movement, in source pixels for each frame
    a, b = P[0], P[-1]
    head = f"{name}: {t[0]:.2f} to {t[-1]:.2f} s, on the ground from {a[0]:.0f},{a[1]:.0f} to {b[0]:.0f},{b[1]:.0f}, top speed {np.quantile(v, 0.97) * fps:.0f} px/s"
    # jumps: one step far from the steps around it
    skip = np.zeros(len(v), bool)
    lost = bad[1:] | bad[:-1]
    for j in range(2, len(v) - 2):
        near = np.median(d[max(0, j - 4) : j + 5], axis=0)
        e = np.linalg.norm(d[j] - near)
        if not lost[j] and e > max(
            5 * least, 3.5 * np.median(v[max(0, j - 4) : j + 5]), 0.12 * T["box"][j, 2:].max()
        ):
            said.append(
                (e / short, f"{t[j + 1]:.2f} s: JUMPS by {d[j][0]:.0f},{d[j][1]:.0f} px in one frame")
            )
            skip[max(0, j - 1) : j + 2] = True
    # stops and starts without slowing down or getting going
    j = r
    while j < len(v) - r:
        x, y = v[j - r : j], v[j + 1 : j + 1 + r]
        if not (skip | lost)[j - r : j + r + 1].any() and not lost[j : j + 4 * r].any():
            if (
                np.median(x) > 2 * least
                and x[-2:].min() > 0.75 * np.median(x)
                and y.max() < 0.15 * np.median(x)
            ):
                said.append(
                    (
                        0.2,
                        f"{t[j]:.2f} s: STOPS DEAD from {np.median(x) * fps:.0f} px/s within {2 if v[j] > 0.15 * np.median(x) else 1} frame(s)",
                    )
                )
                j += r
            elif (
                np.median(y) > 2 * least
                and y[:2].min() > 0.75 * np.median(y)
                and x.max() < 0.15 * np.median(y)
            ):
                said.append(
                    (0.1, f"{t[j]:.2f} s: starts at full speed ({np.median(y) * fps:.0f} px/s) from rest")
                )
                j += r
        j += 1
    # falls
    w = max(2, round(0.08 * fps))
    vy = np.convolve(d[:, 1], np.ones(w) / w, "same")
    down = vy > least
    e = np.flatnonzero(np.diff(np.r_[0, down.astype(int), 0]))
    for p, q in zip(e[::2], e[1::2]):
        far = P[q, 1] - P[p, 1] if q < n else 0
        side = abs(P[min(q, n - 1), 0] - P[p, 0])
        if lost[p:q].mean() < 0.3 and q - p > 0.3 * fps and far > 0.12 * short and far > 1.2 * side:
            th = (q - p) // 3
            v1, v2, v3 = (np.mean(d[p + m * th : p + (m + 1) * th, 1]) * fps for m in range(3))
            said.append(
                (
                    0.01 if v3 > 1.6 * v1 else 0.05,
                    f"{t[p]:.2f} to {t[q - 1]:.2f} s: goes down {far:.0f} px, speed {v1:.0f}, {v2:.0f}, {v3:.0f} px/s"
                    + ("" if v3 > 1.35 * v1 else ": does NOT speed up"),
                )
            )
    # size and turning
    ok = ~bad if (~bad).sum() > 5 else np.ones(n, bool)
    s = T["size"][ok]
    lo, hi = np.quantile(s, 0.03), np.quantile(s, 0.97)
    if hi / lo > 1.18 and np.ptp(T["deg"][ok]) < 40:
        said.append(
            (
                0.1,
                f"size x{s[-1] / s[0]:.2f} from first to last picture, between x{lo / s[0]:.2f} and x{hi / s[0]:.2f}",
            )
        )
    said += turning(T, t, fps)
    for f0, f1 in zip(T["flips"][::2], T["flips"][1::2]):
        said.append(
            (
                0.5,
                f"{pts[f0]:.2f} to {pts[f1]:.2f} s: MIRRORED, it faces the other way for {abs(f1 - f0)} frames",
            )
        )
    if len(T["flips"]) == 1:
        said.append((0.3, f"{pts[T['flips'][0]]:.2f} s: turns into its MIRROR picture in one frame"))
    return [head] + ["    " + q for _, q in sorted(said, reverse=True)[:6]]


def pairs(named, Ts, Ps, pts, fps, short):
    """things that travel together but don't keep their distance"""
    out, names = [], list(named)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A, B = Ts[names[a]], Ts[names[b]]
            i, p, q = np.intersect1d(A["i"][A["sure"] > 0.62], B["i"][B["sure"] > 0.62], return_indices=True)
            p, q = np.flatnonzero(A["sure"] > 0.62)[p], np.flatnonzero(B["sure"] > 0.62)[q]
            if len(i) < 0.6 * fps:
                continue
            # in the picture as it stands: the camera moves both alike
            ca, cb = (T["box"][k, :2] + T["box"][k, 2:] / 2 for T, k in ((A, p), (B, q)))
            r = max(2, round(0.15 * fps))
            va, vb = (np.array(Ps[n])[k] for n, k in ((names[a], p), (names[b], q)))
            va, vb = va[r:] - va[:-r], vb[r:] - vb[:-r]
            on = np.maximum(np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)) > 0.006 * short
            if on.sum() < 0.4 * fps:
                continue
            like = np.linalg.norm(va - vb, axis=1) < 0.35 * np.maximum(
                np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
            )
            if like[on].mean() < 0.55:
                continue
            g = np.linalg.norm(ca - cb, axis=1)
            unit = np.mean([A["box"][p, 2:].max(1).mean(), B["box"][q, 2:].max(1).mean()])
            apart = np.quantile(g, 0.95) - np.quantile(g, 0.05)
            if apart > 0.22 * unit:
                k = np.linspace(0, len(g) - 1, 6).round().astype(int)
                out.append(
                    (
                        apart / unit,
                        f"{names[a]} and {names[b]} travel together, but (if both rows show the right thing) the distance between their middles goes "
                        + ", ".join(f"{g[j]:.0f}" for j in k)
                        + f" px ({pts[i[k[0]]]:.2f} to {pts[i[k[-1]]]:.2f} s, evenly)",
                    )
                )
    return [q for _, q in sorted(out, reverse=True)[:5]]


def strips(v, i0, Ts, path, cols=12):
    """one row for each thing: itself at even times, always at the same scale"""
    px = 1500 // cols - 3
    f = font(11)
    rows, want = [], {}
    for name, T in Ts.items():
        k = np.linspace(0, len(T["i"]) - 1, min(cols, len(T["i"]))).round().astype(int)
        side = float(np.quantile(T["box"][:, 2:].max(1), 0.9)) * 1.5
        side = min(max(side, 40), min(v.W, v.H))
        ratio = float(np.clip(np.median(T["box"][:, 3] / T["box"][:, 2]) * 1.0, 0.6, 1.3))
        h = round(px * ratio)
        w, hh = side if ratio <= 1 else side / ratio, side * ratio if ratio <= 1 else side
        L = []
        for j in k:
            c = T["box"][j, :2] + T["box"][j, 2:] / 2
            box = (
                int(np.clip(c[0] - w / 2, 0, max(0, v.W - w))),
                int(np.clip(c[1] - hh / 2, 0, max(0, v.H - hh))),
                int(w),
                int(hh),
            )
            L.append((i0 + int(T["i"][j]), box))
        rows.append((name, h, L))
        for i, _ in L:
            want[i] = None
    for i, q in v.grab(sorted(want), v.W, v.H):
        want[i] = q
    im = Image.new("RGB", (cols * (px + 3), sum(h + 3 for _, h, _ in rows)), (24, 24, 28))
    y = 0
    for name, h, L in rows:
        for c, (i, (bx, by, bw, bh)) in enumerate(L):
            t = Image.fromarray(want[i][by : by + bh, bx : bx + bw]).resize((px, h), Image.LANCZOS)
            d = ImageDraw.Draw(t)
            s = f"{v.pts[i]:.2f}" + (f" {name}" if not c else "")
            d.rectangle((0, 0, d.textlength(s, font=f) + 4, 14), fill=(0, 0, 0))
            d.text((2, 0), s, fill=(255, 235, 120), font=f)
            im.paste(t, (c * (px + 3), y))
        y += h + 3
    write(im, path)
    return path, tokens(*im.size)


def read_names(words, die):
    """{name: (time, x, y, w, h)} from words like: red car@2.0=40,600,120,70"""
    out = {}
    for q in words:
        try:
            name, rest = q.rsplit("@", 1)
            t, box = rest.split("=")
            out[name.strip()] = (float(t), *(float(z) for z in box.split(",")))
            assert len(out[name.strip()]) == 5 and min(out[name.strip()][3:]) >= 4
        except (ValueError, AssertionError):
            die(
                f"{q!r}: write a thing as NAME@TIME=x,y,w,h, like 'red car@2.0=40,600,120,70' (source pixels)"
            )
    return out


def things(v, s, e, named, path):
    from .review import scan

    i0, i1 = v.at(s), v.at(e - 1e-6) + 1
    k = min(1.0, 640 / max(v.W, v.H)) if max(v.W, v.H) > 640 else 1.0
    way = scan(v, i0, i1)["way"]
    Ts = follow_all(v, i0, i1, named, k, way)
    Ps = {n: on_ground(way, T) for n, T in Ts.items()}
    fps, short = v.fps, min(v.W, v.H)
    said = []
    for n, T in Ts.items():
        said += odd(n, T, Ps[n], v.pts[i0:i1], fps, short)
    return strips(v, i0, Ts, path), said, pairs(named, Ts, Ps, v.pts[i0:i1], fps, short)
