"""The sounds in a recording one by one: exact times, shape, likely names, repeats, close-ups."""

import math

import numpy as np
from PIL import Image, ImageDraw

from .audio import HOPS_PER_SECOND, NFFT, SR, load
from .names import RATE, event_scores
from .util import font, turbo

FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
BANDS = (("low", 40, 250), ("lower mid", 250, 1000), ("upper mid", 1000, 4000), ("high", 4000, 11000))


def background(S, a, b, reach=3.0):
    """power spectrum of what goes on all the time around a..b, so that only the new sound is measured"""
    i = slice(max(0, int((a - reach) * HOPS_PER_SECOND)), int((b + reach) * HOPS_PER_SECOND) + 1)
    P = S.S[i] ** 2
    live = P[P.sum(1) > 1e-7]  # gated recordings are digitally silent between sounds
    if len(live) < 20 or len(live) < 0.5 * len(P):
        return np.full(P.shape[1], 1e-9)
    k = np.ones(5) / 5
    P = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, live[:: max(1, len(live) // 400)])
    return np.percentile(P, 15, 0) * 1.3 + 1e-9


def edges(x, a, b):
    """where the sound in a..b really starts and ends, to a few ms, and how fast it rises and dies away"""
    p, q = max(0, int((a - 0.6) * SR)), min(len(x), int((b + 0.5) * SR))
    e = np.convolve(x[p:q].astype(np.float64) ** 2, np.ones(66) / 66, "same") + 1e-12  # 3 ms
    i, j = int(a * SR) - p, int(b * SR) - p
    i0, j1 = max(0, i - int(0.05 * SR)), min(len(e), j + int(0.05 * SR))
    if j1 - i0 < 200:
        return a, b, 0.0, 0.0
    pk = i0 + int(e[i0:j1].argmax())
    calm = np.percentile(e[: max(1, i0)], 80) if i0 > 400 else 0.0
    thr = max(calm * 5, e[pk] * 1e-3)
    on = np.flatnonzero(e[i0 : pk + 1] > thr)
    s = i0 + (int(on[0]) if len(on) else 0)
    slow = np.convolve(e, np.ones(441) / 441, "same")  # 20 ms: the end is softer than the start
    up = np.flatnonzero(slow[pk:j1] > max(calm * 2.5, slow[pk] * 1e-4))
    t = pk + (int(up[-1]) if len(up) else 0)
    down = np.flatnonzero(slow[pk:] < max(slow[pk] * 1e-2, calm * 1.5))
    top = max(e[pk] * 0.25, thr)
    rise = np.flatnonzero(e[s : pk + 1] >= top)
    return (
        (p + s) / SR,
        max((p + t) / SR, (p + s) / SR + 0.005),
        float(rise[0] / SR if len(rise) else 0.0),
        float(down[0] / SR if len(down) else (len(e) - pk) / SR),
    )


def peaks(p, clear=12, least=0.04):
    """[(Hz, share of the energy)] of the narrow peaks in a power spectrum, strongest first"""
    tot, q, out = p.sum() + 1e-12, p.copy(), []
    for _ in range(6 if least else 16):
        k = int(q[3:-3].argmax()) + 3
        lo, hi = max(0, k - 3), k + 4
        around = np.median(p[max(0, k - 25) : k + 26])
        s = float(q[lo:hi].sum() / tot)
        if p[k] < clear * around or s < least:
            if least:
                break
            q[lo:hi] = 0
            continue
        y0, y1, y2 = np.log(p[k - 1 : k + 2] + 1e-15)
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)
        out.append((float((k + np.clip(d, -0.5, 0.5)) * SR / NFFT), s))
        q[lo:hi] = 0
    return out


def shape(S, a, b, bg):
    """the few numbers that tell families of sound apart"""
    i, j = int(a * HOPS_PER_SECOND), int(b * HOPS_PER_SECOND) + 2
    p = np.maximum(S.S[i:j] ** 2 - 1.5 * bg, 0).mean(0)
    hum = p[FREQ < 250].sum() < 0.6 * p.sum()  # then a low hum can be kept out of the timing
    a1, b1, rise, ring = edges(np.diff(S.x, prepend=0) if hum else S.x, a, b)
    i, j = int(a1 * HOPS_PER_SECOND), int(b1 * HOPS_PER_SECOND) + 2
    P = np.maximum(S.S[i:j] ** 2 - 1.5 * bg, 0)
    p = P.mean(0) + 1e-15
    tot = p[FREQ >= 40].sum()
    o = dict(start=a1, stop=b1, rise=rise, ring=ring)
    o["bands"] = [float(p[(FREQ >= lo) & (FREQ < hi)].sum() / tot) for _, lo, hi in BANDS]
    o["mid"] = float(FREQ[min(len(p) - 1, int(np.searchsorted(np.cumsum(p), p.sum() / 2)))])
    o["peaks"] = peaks(p)
    # thin level lines that last, also when they are far weaker than the noise around them: horns, hum, beeps
    o["lines"] = sorted(f for f, _ in peaks(p, 4, 0) if f > 200) if j - i > 40 else []
    # tones: how much of the energy sits in narrow peaks, moment by moment
    e = P.sum(1)
    loud = np.flatnonzero(e > 0.03 * e.max())
    loud = loud[:: max(1, len(loud) // 40)]
    pk = [peaks(P[k]) for k in loud]
    o["tonal"] = float(np.average([min(1, sum(s for _, s in q)) for q in pk], weights=e[loud] ** 0.5 + 1e-15))
    hz = np.array([q[0][0] for q in pk if q])
    o["glide"] = float(12 * np.log2(np.percentile(hz, 90) / np.percentile(hz, 10))) if len(hz) > 5 else 0.0
    h = harmonic(S.x, a1, b1)
    o["pitch"], o["voiced"] = h
    d = 10 * np.log10(e[: max(1, j - i - 2)] + 1e-12)
    o["wobble"] = float(np.std(d[d > d.max() - 30])) if len(d) > 8 else 0.0
    return o


def harmonic(x, a, b):
    """(pitch in Hz, share of the time with a clear pitch 60-1500 Hz) by autocorrelation"""
    w = int(0.046 * SR)
    win, got = np.hanning(w), []
    r0 = np.fft.irfft(np.abs(np.fft.rfft(win, 2 * w)) ** 2)[:w]
    ts = np.arange(a + 0.023, max(b - 0.023, a + 0.024), max(0.02, (b - a) / 100))
    en = []
    for t in ts:
        s = int(t * SR) - w // 2
        if s < 0 or s + w > len(x):
            continue
        y = (x[s : s + w] - x[s : s + w].mean()) * win
        r = np.fft.irfft(np.abs(np.fft.rfft(y, 2 * w)) ** 2)[:w]
        if r[0] <= 1e-9:
            continue
        r = r / r[0] / (r0 / r0[0] + 1e-9)
        m = r[SR // 1500 : SR // 60]
        k = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > 0.9 * m.max())) + 1
        en.append(float((y**2).sum()))
        if not len(k) or m.max() <= 0.6:
            got.append(np.nan)
            continue
        y0, y1, y2 = m[k[0] - 1 : k[0] + 2]  # between two samples
        got.append(SR / (k[0] + SR // 1500 + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)))
    if not got:
        return 0.0, 0.0
    g, en = np.array(got), np.array(en)
    g = g[en > 0.02 * en.max()]
    ok = ~np.isnan(g)
    return (float(np.median(g[ok])) if ok.any() else 0.0), float(ok.mean())


def family(o):
    """a plain word for the shape. it says how the sound is built, not what made it"""
    n, dur = o["hits"], o["stop"] - o["start"]
    low, lomid, himid, high = o["bands"]
    dull = low + lomid
    if n >= 4 and n / max(dur, 0.1) > 1.2:
        return ("a run of taps" if o["tonal"] < 0.45 else "a run of ringing taps") + (
            ", crackly" if n / dur > 9 and not o["even"] else ""
        )
    if dur > 0.18 and o["voiced"] > 0.5 and o["tonal"] > 0.3:
        return "a tone with harmonics: voice, animal, horn, motor or instrument"
    if o["ring"] < 0.35 and dur < 0.7:
        if o["tonal"] > 0.5 and (o["peaks"] and o["peaks"][0][0] > 700):
            return "a short ringing strike: glass, metal, china, a drop or a beep"
        if dull > 0.8:
            return "a dull thump or knock"
        if o["rise"] < 0.02:
            return "a sharp click, clap, snap or tap"
        return "a short scuff or puff"
    if o["tonal"] > 0.45:
        return "a held or ringing tone"
    if dull > 0.85:
        return "a rumble"
    return (
        "steady noise: water, wind, motor, hiss"
        if o["wobble"] < 4.5
        else "uneven noise: rustling, rubbing, splashing, crackling"
    )


def heard(S, a, b, most=24):
    """every sound that stands out between a and b, with exact times, shape and names"""
    out = S.events(a, b, most)
    for o in out:
        bg = background(S, o["a"], o["b"])
        o.update(shape(S, o["a"], o["b"], bg))
        h = strong([q for q in taps(S) if o["a"] - 0.03 <= q["t"] < o["b"]])
        g = np.diff([q["t"] for q in h])
        o["hits"] = len(h)
        o["even"] = len(h) >= 4 and even(g)
        o["gap"] = float(np.median(g)) if len(g) else 0.0
        o["family"] = family(o)
    long = sorted(out, key=lambda o: o["start"] - o["stop"])
    same = lambda o, q: (
        min(o["stop"], q["stop"]) - max(o["start"], q["start"]) > 0.8 * (q["stop"] - q["start"])
    )
    out = [o for o in out if not any(same(o, q) and q is not o for q in long[: long.index(o)])]
    if not out:
        return out
    for k, o in enumerate(out):
        o["n"] = k + 1
    x = load(S.path, RATE, S.part)
    spans = [(o["start"], o["stop"]) for o in out]
    clean = x.copy()
    for p, q in spans:  # a long sound: its first minute
        i, j = max(0, int((p - 3) * RATE)), int((min(q, p + 60) + 3) * RATE)
        near = [(c - i / RATE, d - i / RATE) for c, d in spans if d > p - 3 and c < q + 3]
        clean[i:j] = denoise(x[i:j], near)
    whole = event_scores(x, clean, spans)
    for k, o in enumerate(out):
        o["scores"] = o["parts"] = None
        o["speech"] = sum(max(0, min(q, o["stop"]) - max(p, o["start"])) for p, q in S.speech or [])
        o["speech"] /= o["stop"] - o["start"]
        if whole is None:
            continue
        o["parts"] = [(o["start"], o["stop"], whole[k])]
        if o["stop"] - o["start"] > 2.5:
            o["parts"] = pieces(x, clean, o["start"], o["stop"])
        o["scores"] = whole[k]
        for p in [o["scores"]] + [p[2] for p in o["parts"]]:
            if o["speech"] > 0.4:
                p[0] = max(p[0], 0.9)  # the speech detector is surer than this network
    return out


def pieces(x, clean, a, b, step=1.2, most=40):
    """a long sound cut where it starts to resemble something else: [(start, end, scores)]"""
    n = int(np.clip(round((b - a) / step), 2, most))
    t = np.linspace(a, b, n + 1)
    V = event_scores(x, clean, list(zip(t, t[1:])))
    out = [[t[k], t[k + 1], V[k], 1] for k in range(n)]
    like = lambda p, q: float((np.sqrt(p) @ np.sqrt(q)) / np.sqrt(p.sum() * q.sum() + 1e-9))
    while len(out) > 1:
        c = [like(p[2], q[2]) for p, q in zip(out, out[1:])]
        k = int(np.argmax(c))
        if c[k] < 0.82 and len(out) <= 8:
            break
        p, q = out[k], out.pop(k + 1)
        out[k] = [p[0], q[1], (p[2] * p[3] + q[2] * q[3]) / (p[3] + q[3]), p[3] + q[3]]
    return [(p, q, v) for p, q, v, _ in out]


def taps(S):
    """every sharp start of a sound, also faint and fast ones: [{t, db, up, v}], v = its tone colour in 24 bands"""
    if getattr(S, "_taps", None) is not None:
        return S._taps
    n, hop = 512, 110  # 23 ms seen every 5 ms
    x = np.pad(S.x, (n // 2, n))
    k = 1 + (len(x) - n) // hop
    e = np.geomspace(90, 10000, 25)
    f = np.fft.rfftfreq(n, 1 / SR)
    B = np.array([(f >= lo) & (f < hi) for lo, hi in zip(e, e[1:])], np.float32)
    win, E = np.hanning(n).astype(np.float32), np.empty((k, 24), np.float32)
    for a in range(0, k, 8000):
        q = np.lib.stride_tricks.sliding_window_view(x[a * hop : (min(k, a + 8000) - 1) * hop + n], n)[::hop]
        E[a : a + 8000] = (np.abs(np.fft.rfft(q * win, axis=1)) ** 2).astype(np.float32) @ B.T
    E = E[:, B.sum(1) > 0]
    r = int(4 / 0.005)  # the calm level of each band within 4 s to either side
    steps = range(0, k, r // 4)
    calm = np.array([np.percentile(E[max(0, a - r) : a + r], 30, 0) for a in steps])
    calm = np.maximum(calm[np.minimum(np.arange(k) // (r // 4), len(calm) - 1)] * 2, 1e-5)
    G = np.log10(1 + E / calm)
    up = np.zeros(k)
    up[3:] = np.maximum(0, G[3:] - G[:-3]).mean(1)
    near, thr = np.lib.stride_tricks.sliding_window_view(np.pad(up, 60, mode="edge"), 121), np.empty(k)
    for a in range(0, k, 20000):  # 0.3 s to either side says what counts as a hit here
        q = near[a : a + 20000]
        mid = np.median(q, 1)
        shaky = np.median(np.abs(q - mid[:, None]), 1)
        thr[a : a + 20000] = np.maximum(0.25, np.maximum(mid + np.maximum(0.1, 5 * shaky), 0.35 * q.max(1)))
    out = []
    w = 9  # 45 ms
    for i in np.flatnonzero(up > thr):
        if up[i] < up[max(0, i - w) : i + w + 1].max() or (out and i - out[-1]["i"] <= w):
            continue
        v = np.maximum(E[i : i + 10].mean(0) - E[max(0, i - 8) : max(1, i - 3)].mean(0), 0)
        db = float(10 * np.log10(E[i : i + 8].sum(1).max() + 1e-12))
        if out and i - out[-1]["i"] < 18 and db < out[-1]["db"] - 9:
            continue  # the tail of the hit before it
        c = max(0, i * hop - 500)
        y = np.convolve(np.abs(S.x[c : i * hop + 400]), np.ones(48) / 48, "valid")
        d = y[96:] - y[:-96] if len(y) > 200 else np.zeros(1)
        t = (c + int(d.argmax()) + 72) / SR if d.max() > 0 else i * hop / SR
        out.append(dict(i=int(i), t=float(t), db=db, up=float(up[i]), v=np.log10(v + calm[i])))
    S._taps = out
    return out


def strong(h, under=18):
    """hits that count: not far weaker than the strongest of the group"""
    top = max((q["db"] for q in h), default=0)
    return [q for q in h if q["db"] > top - under]


def alike(S, a, b):
    """groups of hits that sound the same: [times]"""
    h = [q for q in taps(S) if a <= q["t"] < b]
    if len(h) < 3:
        return []
    V, top = np.array([q["v"] for q in h]), np.array([q["db"] for q in h])
    V = V - V.mean(1, keepdims=True)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-6
    C = V @ V.T
    left, out = set(range(len(h))), []
    while left:
        ix = np.array(sorted(left))
        ok = (C[np.ix_(ix, ix)] > 0.85) & (np.abs(top[ix][:, None] - top[ix][None]) < 14)
        grp = ix[ok[int(ok.sum(1).argmax())]]
        if len(grp) < 3:
            break
        left -= set(grp.tolist())
        run = [h[grp[0]]["t"]]  # a long pause starts a new run
        for i in grp[1:]:
            if h[i]["t"] - run[-1] > 2.5:
                out.append(run)
                run = []
            run.append(h[i]["t"])
        out.append(run)
    return sorted((r for r in out if len(r) >= 3), key=lambda r: (-len(r), r[0]))


def even(g):
    """are these gaps between hits all about the same"""
    q = (0, 100) if len(g) < 8 else (10, 90)
    return bool(np.percentile(g, q[1]) < 1.3 * np.percentile(g, q[0]))


def rhythm(t):
    """how the hits at times t follow each other, in words"""
    g = np.diff(t)
    if len(g) < 2:
        return ""
    m = np.median(g)
    step = np.percentile(g, 20)
    n = np.round(g / step)
    if len(g) >= 4 and 1 < n.max() <= 4 and np.abs(g / step - n).max() < 0.15:
        step = (t[-1] - t[0]) / n.sum()
        return (
            f"on an even beat of {step:.2f} s ({1 / step:.1f} a second) with {int(n.sum()) - len(g)} left out"
        )
    if even(g):
        c = max(1, len(g) // 4)
        r = g[-c:].mean() / g[:c].mean()
        way = ", getting faster" if r < 0.85 else ", slowing down" if r > 1.18 else ""
        return f"evenly spaced, {m:.2f} s apart ({1 / m:.1f} a second){way}"
    if len(g) >= 4 and np.mean(np.diff(g) < 0) > 0.7 and g[-1] < 0.6 * g[0]:
        return f"closer and closer together, {g[0]:.2f} s then {g[-1]:.2f} s: like something bouncing to rest"
    return f"uneven, {g.min():.2f} to {g.max():.2f} s apart"


def denoise(x, spans):
    """the steady background taken down by up to 20 dB, measured between the spans"""
    n, h = 512, 128
    w = np.hanning(n + 1)[:-1].astype(np.float32)
    p = np.pad(x, n)
    k = (len(p) - n) // h
    t = np.arange(k) * h / RATE - n / 2 / RATE
    calm = np.ones(k, bool)
    for a, b in spans:
        calm &= (t < a - 0.05) | (t > b + 0.05)
    F = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(p, n)[::h][:k] * w, axis=1)
    P = np.abs(F).astype(np.float32) ** 2
    noise = P[calm].mean(0) if calm.sum() > 20 else np.percentile(P, 10, 0)
    P[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3
    g = np.sqrt(np.maximum(1 - 1.5 * noise / np.maximum(P, 1e-20), 0.01))
    y = np.fft.irfft(F * g, n) * w
    out = np.zeros(k * h + n)
    for i in range(k):
        out[i * h : i * h + n] += y[i]
    return (out / 1.5)[n : n + len(x)].astype(np.float32)


def closeups(S, ev, w=1400, cols=4):
    """one spectrogram per sound, each with its own time axis and brightness, the background taken out"""
    ev = ev[:16]
    cols = min(cols, max(1, len(ev)))
    rows = math.ceil(len(ev) / cols)
    W, H, pad = min(340, w // cols), 236, 30
    im = Image.new("RGB", (W * cols, H * rows), (16, 16, 20))
    d, f = ImageDraw.Draw(im), font(12)
    n = 512  # 23 ms: a fair middle between sharp times and sharp pitches
    win = np.hanning(n)
    lo, hi = 80, 10500
    ys = np.geomspace(hi, lo, H - 52)
    fq = np.fft.rfftfreq(2048, 1 / SR)
    for k, o in enumerate(ev):
        x0, y0 = (k % cols) * W, (k // cols) * H
        span = float(np.clip((o["stop"] - o["start"]) + 0.2, 0.6, 3.0))
        t0 = max(0, o["start"] - 0.1)
        cw = W - pad - 8
        at = ((t0 + (np.arange(cw) + 0.5) / cw * span) * SR).astype(int)
        x = np.pad(S.x, n)
        seg = np.stack([x[min(q + n // 2, len(x) - n) :][:n] for q in at]) * win
        M = np.abs(np.fft.rfft(seg, 2048, axis=1))
        ix = np.clip(np.searchsorted(fq, ys), 1, len(fq) - 1)
        z = 20 * np.log10(M[:, ix] + 1e-6).T
        bg = background(S, o["a"], o["b"])
        base = 10 * np.log10(np.interp(ys, FREQ, bg)) - 6  # the shorter window catches half as much
        z = np.where(z > base[:, None] + 5, z, -199)
        own = (at >= (o["start"] - 0.01) * SR) & (at <= (o["stop"] + 0.02) * SR)
        top = z[:, own].max()  # a louder neighbour doesn't dim it
        z = np.clip((z - top + 48) / 48, 0, 1)
        col = turbo(z) * np.clip(z * 5, 0, 1)[..., None]
        im.paste(Image.fromarray(col.astype(np.uint8)), (x0 + pad, y0 + 34))
        d.text(
            (x0 + pad, y0 + 3),
            f"#{o['n']}  {o['start']:.2f}-{o['stop']:.2f} s  {o['db']:.0f} dB",
            font=f,
            fill=(255, 225, 90),
        )
        for hz, s in ((100, "100"), (300, "300"), (1000, "1k"), (3000, "3k"), (8000, "8k")):
            y = y0 + 34 + math.log(hi / hz) / math.log(hi / lo) * (H - 52)
            d.line((x0 + pad - 3, y, x0 + pad, y), fill=(170, 170, 180))
            d.text((x0 + pad - 4, y), s, font=font(10), fill=(170, 170, 180), anchor="rm")
        st = next(s for s in (0.1, 0.2, 0.5, 1) if span / s <= 7)
        for m in range(math.ceil(t0 / st), int((t0 + span) / st) + 1):
            x_ = x0 + pad + (m * st - t0) / span * cw
            d.line((x_, y0 + 29, x_, y0 + 33), fill=(255, 225, 90))
            d.text((x_, y0 + 23), f"{m * st:.1f}", font=font(10), fill=(255, 225, 90), anchor="mm")
    return im
