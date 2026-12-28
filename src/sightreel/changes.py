"""Every source frame compared with the one before it: cuts, flashes, blips, stalls, repeats."""

import math
import os

import numpy as np

from .util import clock

FPS_SCAN_LONG = 320  # long edge of the scan copy, in px
BLK = 8  # scan block, in scan px


def scan(v):
    """every source frame, compared with the one before it, on a grid. cached."""
    cache = os.path.join(v.outdir(), "scan3.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        v.sharp = z["S"]
        return z["B"], z["T"]
    s = FPS_SCAN_LONG / max(v.W, v.H)
    w, h = max(BLK, round(v.W * s / BLK) * BLK), max(BLK, round(v.H * s / BLK) * BLK)
    gw, gh = w // BLK, h // BLK
    B, T, S, prev = [], [], [], None
    for i, a in v.stream(0, v.n, w, h):
        a16 = a.astype(np.int16)
        y = a16.sum(2)
        S.append((np.abs(y[:, 1:] - y[:, :-1]).mean() + np.abs(y[1:] - y[:-1]).mean()) / 3)
        T.append(a.reshape(gh, BLK, gw, BLK, 3).mean((1, 3)).astype(np.uint8))
        B.append(
            np.zeros((gh, gw), np.float16)
            if prev is None
            else np.abs(a16 - prev).max(2).reshape(gh, BLK, gw, BLK).mean((1, 3)).astype(np.float16)
        )
        prev = a16
    B, T = np.array(B), np.array(T)
    v.sharp = np.array(S, np.float32)
    np.savez(cache, B=B, T=T, S=v.sharp)
    return B, T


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


def stalls(v, B, g, ev=()):
    """short stalls: everything stops dead for 2+ frame steps while something was moving just before and after.
    (last moving frame, last repeated frame, size of the next step against normal ones, how abruptly it stopped 0-1)"""
    q = repeats(v, B)
    r, k = [], 1
    Bf = B.astype(np.float32)
    top = Bf.max((1, 2))
    amt = np.where(Bf > 1.5, Bf, 0).sum((1, 2))
    act = lambda y, a, b: float(np.median(y[max(1, a) : b])) if min(b, v.n) > max(1, a) else 0.0
    while k < v.n:
        if q[k]:
            s = k
            while k < v.n and q[k]:
                k += 1
            if k - s >= 2 and k < v.n and act(top, s - 5, s) > 3 and act(top, k, k + 6) > 3:
                normal = max(act(amt, s - 7, s), act(amt, k + 1, k + 7)) + 1
                cut = any(x["kind"] in ("cut", "flash") and x["i"] == k for x in ev)
                r.append(
                    (
                        s - 1,
                        k - 1,
                        -1 if cut else float(amt[k]) / normal,
                        min(1.0, float(amt[s - 1]) / (act(amt, s - 7, s - 1) + 1)),
                    )
                )
        else:
            k += 1
    return r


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
