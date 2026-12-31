"""Every source frame compared with the one before it: cuts, flashes, blips, stalls, repeats."""

import itertools
import math
import os

import numpy as np

from .motion import camera, flow
from .util import clock, compass, side_by_side

FPS_SCAN_LONG = 320  # long edge of the scan copy, in px
BLK = 8  # scan block, in scan px


def blocks(x, prev):
    """one frame on the scan grid: (its colour planes, change against prev per block, colour per block, sharpness)"""
    h, w = x.shape[:2]
    gh, gw = h // BLK, w // BLK
    p = x.transpose(2, 0, 1).copy()  # planes side by side: many times faster than colour by colour
    y = p.sum(0, dtype=np.int16)
    sharp = (np.abs(y[:, 1:] - y[:, :-1]).mean() + np.abs(y[1:] - y[:-1]).mean()) / 3
    t = p.reshape(3, gh, BLK, w).sum(2, dtype=np.uint16).reshape(3, gh, gw, BLK).sum(3, dtype=np.uint16)
    t = (t // BLK**2).astype(np.uint8).transpose(1, 2, 0)
    if prev is None:
        return p, np.zeros((gh, gw), np.float16), t, sharp
    d = np.maximum(p, prev) - np.minimum(p, prev)
    d = np.maximum(np.maximum(d[0], d[1]), d[2])
    b = d.reshape(gh, BLK, w).sum(1, dtype=np.uint16).reshape(gh, gw, BLK).sum(2, dtype=np.uint16)
    return p, (b / BLK**2).astype(np.float16), t, sharp


def scan(v):
    """every source frame, compared with the one before it, on a grid. cached."""
    cache = os.path.join(v.outdir(), "scan4.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        v.sharp, v.path_cam = z["S"], z["C"]
        return z["B"], z["T"]
    s = FPS_SCAN_LONG / max(v.W, v.H)
    w, h = max(BLK, round(v.W * s / BLK) * BLK), max(BLK, round(v.H * s / BLK) * BLK)
    B, T, S, prev = [], [], [], None
    gap = max(
        1, round(max(0.25, v.dur / 500) / v.dt)
    )  # four looks a second at the camera, fewer in a long video

    def looks():
        """hands each look at the camera on while the scan runs"""
        nonlocal prev
        for i, a in v.stream(0, v.n, w, h):
            prev, b, t, sharp = blocks(a, prev)
            B.append(b)
            T.append(t)
            S.append(sharp)
            if i % gap == 0:
                yield i, a[::2, ::2] @ np.array([0.299, 0.587, 0.114], np.float32)

    path = camera_path(looks())
    B, T = np.array(B), np.array(T)
    v.sharp = np.array(S, np.float32)
    v.path_cam = path
    np.savez(cache, B=B, T=T, S=v.sharp, C=v.path_cam)
    return B, T


def camera_path(looks):
    """how the background moved, look by look: frame number, x and y in widths of the picture, zoom, turn in degrees, share of
    the picture that agrees (0 = no telling)"""

    def one(before, now):
        (_i, a), (j, b) = before, now
        vec, ok, _, _ = flow(a, b, 8, 7)
        M, share, _ = camera(vec, ok, 8)
        h, w = a.shape
        c = np.array([w / 2, h / 2, 1])
        dx, dy = (M @ c - c[:2]) / w
        if share < 0.35 or ok.sum() < 12:
            return j, 0.0, 0.0, 1.0, 0.0, 0.0
        turn = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        return j, dx, dy, math.hypot(M[0, 0], M[1, 0]), turn, share * min(1, ok.sum() / 40)

    rows = side_by_side(
        one, itertools.pairwise(looks), 1
    )  # one beside the reading: more only wait for each other
    return np.array(rows, np.float64).reshape(-1, 6)


def camera_verdict(v, a, b, cuts=()):
    """one line on whether the camera holds still, shakes or travels between two times"""
    C = v.path_cam
    t = v.pts[np.clip(C[:, 0].astype(int), 0, v.n - 1)] if len(C) else np.zeros(0)
    m = (t > a) & (t <= b)
    C, t = C[m], t[m]
    if len(C) < 2:
        return "camera: too short to tell"
    seen = C[:, 5] > 0
    for q in cuts:  # a cut is no camera move
        seen &= ~((t >= q) & (t < q + (t[1] - t[0]) + v.dt))
    step = np.where(seen[:, None], C[:, 1:5], [0, 0, 1, 0])
    xy = step[:, :2].cumsum(0) * 100
    zoom, turn = step[:, 2].cumprod(), step[:, 3].cumsum()
    span = max(np.ptp(np.r_[0, xy[:, 0]]), np.ptp(np.r_[0, xy[:, 1]]))
    end = math.hypot(*xy[-1])
    legs = []  # stretches in which it travels one way
    k = 0
    fast = 100 * np.hypot(*step[:, :2].T) / np.maximum(np.diff(np.r_[t[0] - (t[1] - t[0]), t]), 1e-6)
    while k < len(t):
        if fast[k] > 6:
            q = k
            while k < len(t) and fast[k] > 4:
                k += 1
            d = xy[k - 1] - (xy[q - 1] if q else 0)
            if math.hypot(*d) > 8:
                # the picture slides one way when the camera turns the other way
                legs.append(
                    f"{clock(max(a, t[q] - (t[1] - t[0])))}-{clock(t[k - 1])} {compass(*-d)} {math.hypot(*d):.0f}%"
                )
        else:
            k += 1
    word = (
        "holds still"
        if span < 1.2 and abs(zoom - 1).max() < 0.03 and abs(turn).max() < 1.5
        else "small shake or drift, as in a hand held still"
        if span < 5 and abs(zoom - 1).max() < 0.1
        else "moves a little, more than a hand held still"
        if span < 9 and abs(zoom - 1).max() < 0.15
        else "moves"
    )
    line = f"camera: {word}. background wanders over {span:.0f}% of the picture width, ends {end:.0f}% from where it began"
    if abs(zoom - 1).max() > 0.08:
        line += f", zoom x{zoom.min():.2f} to x{zoom.max():.2f}"
    if abs(turn).max() > 4:
        line += f", turns up to {abs(turn).max():.0f} deg"
    if legs:
        line += ". it turns or travels: " + ", ".join(legs[:8])
    if seen.mean() < 0.5:
        line += f" (only {seen.mean() * 100:.0f}% of the time could be measured: something large covers the background)"
    return line


def quick_scan(v, a, b):
    """a coarser scan for long videos: about six frames a second, only what `stills` needs. (frame numbers, B, T, sharpness)"""
    step = max(1, round(1 / 6 / v.dt))
    i0, i1 = v.at(a), v.at(b - 1e-3) + 1
    s = FPS_SCAN_LONG / max(v.W, v.H)
    w, h = max(BLK, round(v.W * s / BLK) * BLK), max(BLK, round(v.H * s / BLK) * BLK)
    ids, B, T, S, prev = [], [], [], [], None
    for i, x in v.stream(i0, i1, w, h, step=step):
        prev, b, t, sharp = blocks(x, prev)
        B.append(b)
        T.append(t)
        S.append(sharp)
        ids.append(i)
    return np.array(ids), np.array(B), np.array(T), np.array(S, np.float32)


def stills(v, ids, B, T, sharp, most=24, cuts=None):
    """one sharp frame for every settled moment in a scan: things held up, put down, taken away, and every new scene.
    cuts: frames where a scene starts, when they are known already.
    returns [(frame, first frame, last frame of the moment, scene number)] and the frames where a scene starts"""
    n = len(ids)
    if n < 4:
        return [(int(ids[0]), int(ids[0]), int(ids[-1]), 1)], [int(ids[0])]
    dt = float(np.median(np.diff(v.pts[ids])))
    B = B.astype(np.float32)
    whole = (B > 8).mean((1, 2))
    mean = B.mean((1, 2))
    r = max(2, round(0.4 / dt))
    # a new scene: nearly everything changes at once, and the picture is a different one afterwards
    calm = running_median(mean[:, None], r)[:, 0]
    far_on = lambda k: float(np.abs(T[min(n - 1, k + r)].astype(np.float32) - T[max(0, k - r)]).mean())
    mixed = np.zeros(n, bool)  # looks that may lie inside a dissolve
    if cuts is None:
        cuts = [
            k
            for k in range(1, n)
            if whole[k] > 0.5
            and mean[k] > max(9, 3 * calm[k] + 4)
            and mean[k] >= mean[max(0, k - 2) : k + 3].max()
        ]
        cuts = [k for k in cuts if far_on(k) > 14]
    else:
        cuts = sorted({min(n - 1, int(np.searchsorted(ids, c))) for c in cuts} - {0})
        for a, b in zip([0, *cuts], [*cuts, n]):
            if b - a > 8:
                mixed[a : a + 3] = a > 0
                mixed[b - 3 : b] = b < n
    scene = np.searchsorted(cuts, np.arange(n), "right")
    top = np.sort(B.reshape(n, -1), 1)
    act = top[:, -max(4, top.shape[1] // 12) :].mean(1)  # the liveliest twelfth of the picture
    act[0] = act[1]
    for k in cuts:
        act[k] = act[min(n - 1, k + 1)]
    r = max(1, round(0.12 / dt))
    s = np.convolve(np.pad(act, r, mode="edge"), np.ones(2 * r + 1) / (2 * r + 1), "valid")
    # valleys of the motion curve
    far = max(2, round(0.25 / dt))
    low = [k for k in range(n) if s[k] <= s[max(0, k - far) : k + far + 1].min() + 1e-6]
    low = [k for k in low if not mixed[k]]
    low = [k for j, k in enumerate(low) if j == 0 or k - low[j - 1] > far // 2]
    for c in range(len(cuts) + 1):  # no scene without a picture
        if not any(scene[k] == c for k in low):
            m = np.flatnonzero((scene == c) & ~mixed)
            low.append(int(m[s[m].argmin()]))
    size = max(4, T[0, ..., 0].size // 25)

    def new(p, q):
        if scene[p] != scene[q]:
            return 1e3
        return float(np.sort(np.abs(T[p].astype(np.float32) - T[q]).max(2).ravel())[-size:].mean())

    got = set()
    for k in low:
        near = [
            q
            for q in range(max(0, k - far), min(n, k + far + 1))
            if s[q] < s[k] * 1.3 + 0.6 and scene[q] == scene[k] and not mixed[q]
        ]
        got.add(max(near or [k], key=lambda q: sharp[q]))
    got = sorted(got)
    # neighbours that show the same thing are one moment: the most alike pair first, the sharper frame stays
    d = [new(p, q) for p, q in zip(got, got[1:])]
    even = (ids[-1] - ids[0]) / max(1, most)

    def cost(k):
        """what is lost when pair k becomes one; more when that leaves a long stretch without a picture"""
        if d[k] <= 16 or d[k] >= 1e3:
            return d[k]
        a, b = ids[got[k - 1]] if k else ids[0], ids[got[k + 2]] if k + 2 < len(got) else ids[-1]
        return 16 + (d[k] - 16) * min(4.0, max(0.25, (b - a) / (3 * even)))

    c = [cost(k) for k in range(len(d))]
    while d:
        k = int(np.argmin(c))
        if d[k] > 16 and (len(got) <= most or d[k] >= 1e3):
            break
        gone = k if sharp[got[k]] < sharp[got[k + 1]] else k + 1
        got.pop(gone)
        d.pop(k)
        c.pop(k)
        j = gone - 1  # only the pair around the one taken out is new
        if 0 <= j < len(got) - 1:
            d[j] = new(got[j], got[j + 1])
        for q in range(max(0, j - 1), min(len(d), j + 2)):
            c[q] = cost(q)
    edge = [0]
    for p, q in zip(got, got[1:]):
        c = [k for k in cuts if p < k <= q]
        edge.append(c[0] if c else p + int(s[p:q].argmax()))
    edge.append(n - 1)
    out = [
        (int(ids[k]), int(ids[edge[j]]), int(ids[edge[j + 1]]), int(scene[k]) + 1) for j, k in enumerate(got)
    ]
    return out, [int(ids[0])] + [int(ids[k]) for k in cuts]


def settled(v, a, b, most):
    """stills between two times, from the full scan or, in a long video, a quick one"""
    if v.dur > 90 and not os.path.exists(os.path.join(v.outdir(), "scan4.npz")):
        from .scenes import CACHE, long_scan

        if not os.path.exists(os.path.join(v.outdir(), CACHE)):  # `index` has not looked yet
            return stills(v, *quick_scan(v, a, b), most)
        z = long_scan(v)
        i0, i1 = np.searchsorted(z["ids"], (v.at(a), v.at(b - 1e-3) + 1))
        if i1 - i0 > 3:
            part = [z[k][i0:i1] for k in ("ids", "B", "T", "S")]
            return stills(v, *part, most, cuts=[c for c in z["cuts"] if part[0][0] < c <= part[0][-1]])
    B, T = scan(v)
    i0, i1 = v.at(a), v.at(b - 1e-3) + 1
    return stills(v, np.arange(i0, i1), B[i0:i1], T[i0:i1], v.sharp[i0:i1], most)


def running_median(x, r):
    """running median along axis 0, window 2r+1, in chunks"""
    p = np.concatenate([x[:1].repeat(r, 0), x, x[-1:].repeat(r, 0)])
    out = np.empty(x.shape, np.float32)
    for a in range(0, len(x), 2000):
        b = min(len(x), a + 2000)
        out[a:b] = np.median(np.lib.stride_tricks.sliding_window_view(p[a : b + 2 * r], 2 * r + 1, 0), -1)
    return out


def components(mask, reach=2):
    """connected components of a small 2D mask. reach 2 bridges one-block holes"""
    todo = set(zip(*np.nonzero(mask)))
    out = []
    while todo:
        st = [todo.pop()]
        c = []
        while st:
            y, x = st.pop()
            c.append((y, x))
            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    q = (y + dy, x + dx)
                    if q in todo:
                        todo.remove(q)
                        st.append(q)
        out.append(np.array(c))
    return out


def events(v, B, T):
    """list of dicts: kind, i (first changed frame), j (last), score, box (source px), note"""
    n = len(B)
    B = B.astype(np.float32)
    Tf = T.astype(np.float32)
    g = B.mean((1, 2))
    frac = (B > 8).mean((1, 2))
    r = max(3, int(round(0.4 / v.dt)))
    gm = running_median(g[:, None], r)[:, 0]
    diff = lambda a, b: float(np.abs(Tf[a] - Tf[b]).mean())
    ev, taken = [], np.zeros(n, bool)
    half = max(2, int(round(0.4 / v.dt)))
    i = 1
    while i < n:
        if frac[i] > 0.5 and g[i] > max(9, 4 * gm[i] + 4) and not taken[i]:
            jump = diff(i, i - 1)
            back = None
            for k in range(1, half):
                if (
                    i + k < n
                    and diff(i + k, i - 1) < 0.3 * jump
                    and max(diff(m, i - 1) for m in range(i, i + k)) > 0.6 * jump
                ):
                    back = k
                    break
            lum = Tf[i].mean() - Tf[i - 1].mean()
            if back:
                ev.append(
                    dict(
                        kind="flash",
                        i=i,
                        j=i + back - 1,
                        score=1000 + jump,
                        box=None,
                        note=f"whole picture changes for {back} frame{'s' * (back > 1)} ({back * v.dt * 1000:.0f} ms), then goes back",
                    )
                )
                taken[i : i + back + 1] = True
                i += back + 1
                continue
            taken[i] = True
            if ev and ev[-1]["kind"] == "cut" and i - ev[-1]["j"] <= 2:
                ev[-1]["j"] = i
                ev[-1]["score"] = max(ev[-1]["score"], 900 + jump)
                ev[-1]["note"] = f"fast transition or shake over {i - ev[-1]['i'] + 1} frames"
                i += 1
                continue
            ev.append(
                dict(
                    kind="cut",
                    i=i,
                    j=i,
                    score=900 + jump,
                    box=None,
                    note=f"brightness {lum:+.0f}" if abs(lum) > 25 else "",
                )
            )
        i += 1
    # local: a patch that suddenly changes far more than it, or the frame, has been changing
    bm = running_median(B, r)
    X = np.clip(B - 3 * bm - 2.5 * gm[:, None, None] - 5, 0, None)
    X[taken] = 0
    sx, sy = v.W / B.shape[2], v.H / B.shape[1]
    live = []
    for i in np.nonzero(X.max((1, 2)) > 0)[0]:
        for c in components(X[i] > 0):
            pk = float(X[i][c[:, 0], c[:, 1]].max())
            sc = pk * math.sqrt(len(c))
            y0, x0 = c.min(0)
            y1, x1 = c.max(0) + 1
            hit = None
            for e in live:
                if (
                    v.pts[i] - v.pts[e["j"]] <= max(0.15, 2.5 * v.dt)
                    and x0 <= e["b"][2] + 2
                    and e["b"][0] <= x1 + 2
                    and y0 <= e["b"][3] + 2
                    and e["b"][1] <= y1 + 2
                ):
                    hit = e
                    break
            if hit:
                hit["j"] = int(i)
                hit["b"] = [
                    min(hit["b"][0], x0),
                    min(hit["b"][1], y0),
                    max(hit["b"][2], x1),
                    max(hit["b"][3], y1),
                ]
                if sc > hit["score"]:
                    hit["score"] = sc
                    hit["pk"] = int(i)
                    hit["pb"] = [x0, y0, x1, y1]
            else:
                live.append(
                    dict(
                        kind="local",
                        i=int(i),
                        j=int(i),
                        pk=int(i),
                        pb=[x0, y0, x1, y1],
                        score=sc,
                        b=[x0, y0, x1, y1],
                    )
                )
    for e in live:
        if e["score"] < 14:
            continue
        x0, y0, x1, y1 = e["b"]
        reg = lambda k: Tf[k, y0:y1, x0:x1]
        pre = max(0, e["i"] - 1)
        seen = max(float(np.abs(reg(k) - reg(pre)).mean()) for k in range(e["i"], min(n, e["j"] + 1)))
        stay, up = 0, False  # reached its peak, then came back to how it was
        for k in range(e["i"], min(n, e["i"] + half + 1)):
            q = np.abs(reg(k) - reg(pre)).mean()
            if q > 0.6 * seen:
                up = True
            elif up and q < 0.25 * seen:
                stay = k - e["i"]
                break
        e["box"] = [
            int(x0 * sx),
            int(y0 * sy),
            int(math.ceil((x1 - x0) * sx)),
            int(math.ceil((y1 - y0) * sy)),
        ]
        if stay:
            e["kind"] = "blip"
            e["note"] = (
                f"there for {stay} frame{'s' * (stay > 1)} ({stay * v.dt * 1000:.0f} ms), then back as it was"
            )
            e["score"] *= 1.6
        else:
            e["note"] = (
                f"goes on for {(v.pts[e['j']] - v.pts[e['i']]) * 1000 + v.dt * 1000:.0f} ms"
                if e["j"] > e["i"]
                else "one step, then stays"
            )
        ev.append(e)
    # sustained activity and stillness
    gs = np.convolve(g, np.ones(5) / 5, "same")
    base = np.median(gs)

    def spans(m, mind, kind, note):
        k = 0
        while k < n:
            if m[k]:
                a = k
                while k < n and m[k]:
                    k += 1
                if v.pts[k - 1] - v.pts[a] >= mind:
                    ev.append(dict(kind=kind, i=a, j=k - 1, score=0, box=None, note=note(a, k)))
            else:
                k += 1

    spans(
        gs > max(3 * base, base + 3),
        0.2,
        "busy",
        lambda a, b: f"motion {g[a:b].mean() / max(base, 0.05):.0f}x the clip's usual",
    )
    spans(repeats(v, B), 0.5, "still", lambda a, b: "nothing moves")
    lum = Tf.mean((1, 2, 3))
    spans(lum < 10, 0.1, "black", lambda a, b: "black screen")
    # slow change: far from half a second ago with no jump on the way
    lag = max(4, int(round(0.7 / v.dt)))
    slow = np.zeros(n, bool)
    for k in range(lag, n):
        slow[k] = not taken[k - lag : k + 1].any() and abs(lum[k] - lum[k - lag]) > 30
    spans(
        slow,
        0.05,
        "fade",
        lambda a, b: f"brightness drifts {lum[min(b, n - 1)] - lum[max(0, a - lag)]:+.0f} with no cut",
    )
    return sorted(ev, key=lambda e: (e["i"], -e["score"])), g


def repeats(v, B):
    """True where a frame repeats the one before, allowing for codec noise in lively footage"""
    top = B.astype(np.float32).max((1, 2))
    r = max(3, int(round(0.7 / v.dt)))
    p = np.pad(top, r, mode="edge")
    ref = np.concatenate(
        [
            np.percentile(
                np.lib.stride_tricks.sliding_window_view(p[a : min(len(top), a + 4000) + 2 * r], 2 * r + 1),
                80,
                1,
            )
            for a in range(0, len(top), 4000)
        ]
    )
    q = top < np.clip(0.08 * ref, 1.0, 4.0)
    q[0] = False
    return q


def steps(v, B):
    """(time, strength) of every frame that changes suddenly compared with the frames around it"""
    B = B.astype(np.float32)
    r = max(3, int(round(0.25 / v.dt)))
    top = np.sort(B.reshape(len(B), -1), 1)[:, -max(4, B[0].size // 60) :].mean(1)
    med = running_median(top[:, None], r)[:, 0]
    x = np.clip(top - 2 * med - 4, 0, None)
    out = []
    for i in range(1, len(x)):
        if x[i] > 0 and x[i] >= x[max(0, i - 2) : i + 3].max():
            out.append((v.pts[i], float(x[i])))
    return out


def stalls(v, B, g, ev=(), every=1.0):
    """short stalls: everything stops dead for 2+ frame steps while something was moving just before and after.
    (last moving frame, last repeated frame, size of the next step against normal ones, how abruptly it stopped 0-1).
    every: frames of this file to one of the video inside, in a recording of a screen, where some repeats are normal"""
    q = repeats(v, B)
    r, k = [], 1
    Bf = B.astype(np.float32)
    top = Bf.max((1, 2))
    amt = np.where(Bf > 1.5, Bf, 0).sum((1, 2))

    def act(y, a, b):
        near = range(max(1, a), min(b, v.n))
        if every > 1.1:
            near = [i for i in near if not q[i]]
        return float(np.median(y[near])) if len(near) else 0.0

    n5, n6, n7 = (round(n * every) for n in (5, 6, 7))
    while k < v.n:
        if q[k]:
            s = k
            while k < v.n and q[k]:
                k += 1
            if k - s >= 2 * every and k < v.n and act(top, s - n5, s) > 3 and act(top, k, k + n6) > 3:
                normal = max(act(amt, s - n7, s), act(amt, k + 1, k + n7)) + 1
                cut = any(x["kind"] in ("cut", "flash") and x["i"] == k for x in ev)
                r.append(
                    (
                        s - 1,
                        k - 1,
                        -1 if cut else float(amt[k]) / normal,
                        min(1.0, float(amt[s - 1]) / (act(amt, s - n7, s - 1) + 1)),
                    )
                )
        else:
            k += 1
    # or nearly everything stops at once, while a clock, a cloud or some dust goes on, and then jumps to where it should be
    longest, k = max(3, round(0.7 / v.dt)), 1
    while k < v.n - 2:
        usual = act(amt, k - n7, k)
        s = k
        while usual > 60 and k < v.n and k - s <= longest and amt[k] < 0.15 * usual and not q[k]:
            k += 1
        if 3 * every <= k - s <= longest and k < v.n:
            after = act(amt, k + 1, k + n7)
            cut = any(x["kind"] in ("cut", "flash") and abs(x["i"] - k) < 2 for x in ev)
            jump = float(amt[k]) / (max(usual, after) + 1)
            if not cut and after > 0.3 * usual and jump > 1.5 and amt[s - 1] > 0.6 * usual:
                r.append((s - 1, k - 1, max(2.0, jump), 1.0))
        k = max(k, s + 1)
    return sorted(r)


def stall_text(v, f):
    p, q, j, ab = f
    how = "stops dead" if ab > 0.6 else "slows down, then stops"
    return f"{clock(v.pts[p])} {how} for {q - p} frames ({(q - p) * v.dt * 1000:.0f} ms), then " + (
        f"JUMPS on ({j:.1f}x a normal step" + (": frames were probably frozen or lost)" if ab > 0.6 else ")")
        if j > 1.9
        else "the picture cuts or jumps"
        if j < 0
        else "carries on smoothly" + (" (a pause)" if ab <= 0.6 else "")
    )
