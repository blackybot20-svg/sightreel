"""What a sound tells beyond its name: heights, levels, speeds and rates, each from one plain law of physics."""

import math

import numpy as np

G, AIR = 9.81, 343.0  # m/s2; speed of sound at 20 C in m/s


def stft(x, sr, n, hop, pad=1):
    """power spectra: array of times x frequencies, the times of the middles, the frequencies"""
    x = np.pad(np.asarray(x, np.float32), (n // 2, n))
    k = 1 + (len(x) - n - n // 2) // hop
    w, out = np.hanning(n).astype(np.float32), []
    v = np.lib.stride_tricks.sliding_window_view(x, n)[::hop][: max(1, k)]
    for a in range(0, len(v), 2000):
        out.append((np.abs(np.fft.rfft(v[a : a + 2000] * w, n * pad, axis=1)) ** 2).astype(np.float32))
    P = np.concatenate(out)
    return P, np.arange(len(P)) * hop / sr, np.fft.rfftfreq(n * pad, 1 / sr)


def smooth(y, k, axis=0):
    """running mean over k values, the ends held"""
    k = max(1, int(k) | 1)
    y = np.moveaxis(np.asarray(y, np.float64), axis, 0)
    p = np.concatenate([np.repeat(y[:1], k // 2 + 1, 0), y, np.repeat(y[-1:], k // 2, 0)])
    c = np.cumsum(p, 0)
    return np.moveaxis((c[k:] - c[:-k]) / k, 0, axis)


# ---------------------------------------------------------------- hits


def strikes(x, sr, least=0.35):
    """sharp starts, timed to about 1 ms, also weak ones close together: times, levels in dB, how clear each is"""
    n, hop = int(0.006 * sr), max(1, sr // 1000)
    P, _, f = stft(x, sr, n, hop, 2)
    e = [150, 600, 1500, 3500, 7000, 11000]
    E = np.stack([P[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in zip(e, e[1:])], 1)
    step, r = 250, 2000  # the calm level of each band within 2 s to either side
    at = range(0, len(E), step)
    calm = np.array([np.percentile(E[max(0, a - r) : a + r], 40, 0) for a in at])[np.arange(len(E)) // step]
    L = np.log10(1 + E / (3 * calm + 1e-7))
    L = smooth(L, 3)
    up = np.zeros(len(L))
    up[4:] = np.sort(np.maximum(0, L[4:] - L[:-4]), 1)[:, -2:].sum(1) / 4  # a ring may live in two bands only
    near = np.lib.stride_tricks.sliding_window_view(np.pad(up, 6), 13).max(1)
    wide = smooth(up, 41)
    t, db, clear = [], [], []
    tot = E.sum(1)
    for i in np.flatnonzero((up >= near) & (up > np.maximum(0.08, least * 0.4)) & (up > 2.2 * wide)):
        a = max(0, (i - 7) * hop)
        y = np.convolve(np.abs(x[a : (i + 6) * hop]), np.ones(hop) / hop, "valid")
        d = y[hop:] - y[:-hop] if len(y) > 2 * hop else np.zeros(1)
        t.append((a + int(d.argmax()) + hop) / sr if d.max() > 0 else i * hop / sr)
        before = tot[max(0, i - 9) : max(1, i - 3)].mean()
        db.append(10 * np.log10(max(tot[i : i + 8].max() - before, 1e-12)))
        clear.append(up[i])
    return np.array(t), np.array(db), np.array(clear)


def chain(t, db):
    """hits whose gaps shrink by one constant ratio, as a thing bouncing to rest does: (evidence, indexes) or None"""
    n, best = len(t), (0.0, None)
    if n < 4:
        return None
    rate = np.array([((t > q - 1) & (t < q + 1)).sum() / 2 for q in t])  # hits a second around each one
    for i in range(n - 3):
        if rate[i] > 22:  # rain, crackling: a chain can be found in anything
            continue
        for j in range(i + 1, n):
            g1 = t[j] - t[i]
            if g1 > 1.7:
                break
            if g1 < 0.04 or db[j] > db[i] + 8:
                continue
            a, b = np.searchsorted(t, (t[j] + 0.3 * g1, t[j] + 0.97 * g1))
            for k in range(a, b):
                ix, tols, r = [i, j, k], [], (t[k] - t[j]) / g1
                while True:
                    g = t[ix[-1]] - t[ix[-2]]
                    want = t[ix[-1]] + g * r
                    tol = max(0.0025, (0.09 if len(ix) == 3 else 0.06) * g * r)
                    if g * r < 0.012:
                        break
                    p, q = np.searchsorted(t, (want - tol, want + tol))
                    if p == q:
                        break
                    m = p + int(np.abs(t[p:q] - want).argmin())
                    if db[m] > db[ix[-1]] + 9:
                        break
                    tols.append(tol)
                    ix.append(m)
                    gaps = np.diff(t[ix])
                    r = float(np.exp(np.polyfit(np.arange(len(gaps)), np.log(gaps), 1)[0]))
                    r = min(r, 0.98)
                if len(ix) < 4 or t[ix[-1]] - t[ix[-2]] > 0.8 * g1:
                    continue
                # how unlikely is it that hits of other things fell on every expected time
                p, q = np.searchsorted(t, (t[ix[0]] - 0.5, t[ix[-1]] + 0.5))
                other = 1 + (q - p - len(ix)) / (t[ix[-1]] - t[ix[0]] + 1)
                score = -sum(math.log(1 - math.exp(-2 * w * other) + 0.02) for w in tols)
                # each impact is weaker than the one before, and the gaps keep one trend
                score -= 0.5 * sum(max(0.0, db[q] - db[p] - 2) for p, q in zip(ix, ix[1:]))
                gaps = np.log(np.diff(t[ix]))
                if len(gaps) >= 4:
                    s = np.polyfit(np.arange(1, len(gaps)), gaps[1:], 1)
                    score -= 25 * max(0.0, abs(gaps[0] - s[1]) - 0.05)
                score -= 0.2 * sum(
                    db[m] > np.interp(t[m], t[ix], db[ix]) - 6 for m in range(ix[0], ix[-1]) if m not in ix
                )
                inside = [m for m in range(ix[0], ix[-1]) if m not in ix]
                louder = sum(db[m] > np.interp(t[m], t[ix], db[ix]) + 3 for m in inside)
                score -= 1.5 * louder
                if score > best[0]:
                    best = (score, ix)
    return best if best[1] else None


def bounce(t, e_spread=0.02):
    """from the times of 4 or more bounces: dict with the bounce factor, heights and the moment of release"""
    gaps = np.diff(t)
    k = np.arange(len(gaps))
    dt = 0.0012  # each hit is timed this well
    w = gaps / (dt * 1.5)
    s, c = np.polyfit(k, np.log(gaps), 1, w=np.minimum(w, 60))
    each = gaps[1:] / gaps[:-1]
    # the first impact is the fastest, and the factor changes slowly with speed: the early ratios count most
    m = min(len(each), 4)
    sig = np.sqrt((dt * 1.6 / gaps[1 : m + 1]) ** 2 + e_spread**2)
    e0 = float(np.average(each[:m], weights=1 / sig**2))
    off = float(
        np.sqrt(1 / (1 / sig**2).sum() + e_spread**2 / 2 + (np.std(each[:m]) ** 2 / m if m > 1 else 0))
    )
    up = G * gaps**2 / 8
    h = lambda e: float(up[0] / e**2)
    fall = lambda q: math.sqrt(2 * q / G)
    lo, hi = h(min(1.0, e0 + 1.6 * off)), h(max(0.2, e0 - 1.6 * off))
    return dict(
        e=e0,
        off=off,
        each=each,
        up=up,
        drop=h(e0),
        lo=lo,
        hi=hi,
        release=t[0] - fall(h(e0)),
        early=t[0] - fall(hi),
        late=t[0] - fall(lo),
        rest=float(t[-1] + gaps[-1] * each[-1] / max(0.03, 1 - min(each[-1], 0.97))),
        steady=float(np.std(np.log(gaps) - (s * k + c))),
    )


# ---------------------------------------------------------------- filling

OCT = 48  # steps an octave for things that slide in pitch


def bright(x, sr, lo, hi, n, hop, floor=0.0):
    """log spectrum on an even pitch scale, each moment and each pitch measured against its surroundings, so that a
    band that moves stands out and one that stays doesn't: array, times, pitches"""
    P, t, f = stft(x, sr, n, hop, 2)
    g = lo * 2 ** (np.arange(int(OCT * math.log2(hi / lo)) + 1) / OCT)
    c = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P.astype(np.float64), 1)], 1)
    at = lambda q: np.clip(np.searchsorted(f, q), 0, len(f))
    a, b = at(g * 2 ** (-1 / 24)), at(g * 2 ** (1 / 24))
    b = np.maximum(b, a + 1)
    Z = np.log((c[:, np.minimum(b, c.shape[1] - 1)] - c[:, a]) / (b - a) + floor + 1e-12)
    Z = Z - smooth(Z, OCT, 1)
    return Z, t, g


def rising(Z, t, g, least=1.12):
    """the straight-in-1/f line that gathers most: a column of air that shrinks at an even pace. returns
    (score, f at the start, f at the end, score of the best line that falls instead)"""
    n = len(t)
    step = max(1, n // 60)
    Z = Z[: n // step * step].reshape(-1, step, Z.shape[1]).mean(1)
    Z = np.clip(Z - Z.mean(0), -1.5, 2.5)
    m, k = len(Z), Z.shape[1]
    u = (np.arange(m) + 0.5) / m
    third = int(round(OCT * math.log2(3)))
    best = {1: (-9, 0, 0), -1: (-9, 0, 0)}
    ends = np.arange(0, k, 4)
    for i in ends:
        for way, js in (
            (1, ends[ends > i + OCT * math.log2(least)]),
            (-1, ends[ends < i - OCT * math.log2(least)]),
        ):
            if not len(js):
                continue
            inv = (1 / g[i]) * (1 - u) + (1 / g[js])[:, None] * u
            q = np.round(OCT * np.log2(1 / inv / g[0])).astype(int)
            s = Z[np.arange(m), np.clip(q, 0, k - 1)].mean(1)
            q3 = q + third
            s3 = np.where(q3 < k, Z[np.arange(m), np.clip(q3, 0, k - 1)], 0).mean(1)
            s = s + 0.35 * np.clip(s3, -0.2, 1)
            w = int(s.argmax())
            if s[w] > best[way][0]:
                best[way] = (float(s[w]), float(g[i]), float(g[js[w]]))
    return best[1] + (best[-1][0],)


def ridge(Z, g, guess, wide=0.3):
    """the pitch of the moving band at every moment, kept within `wide` octaves of a first guess"""
    Z = smooth(Z - Z.mean(0), 5)
    n, k = Z.shape
    line = OCT * np.log2(guess / g[0])
    off = np.abs(np.arange(k)[None] - line[:, None])
    S = np.where(off < wide * OCT, np.clip(Z, -1.5, 2.5), -9)
    cost, back = S[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        c = np.stack([np.roll(cost, d) - (0.15 * abs(d) + (0.25 * -d if d < 0 else 0)) for d in range(-2, 4)])
        c[:, :3] = np.maximum(c[:, :3], -1e6)
        w = c.argmax(0)
        back[i] = np.arange(k) - (w - 2)
        cost = c[w, np.arange(k)] + S[i]
    p = np.zeros(n, int)
    p[-1] = int(cost.argmax())
    for i in range(n - 1, 0, -1):
        p[i - 1] = np.clip(back[i, p[i]], 0, k - 1)
    return g[0] * 2 ** (smooth(p.astype(float), 9) / OCT)


def filling(x, sr, a, b, lo=180, hi=7000):
    """the stretch inside a..b where a resonance climbs as a filling vessel's does: dict or None"""
    n = 2048 if sr > 15000 else 1024
    hop = sr // 60
    i = int(a * sr)
    Z, t, g = bright(x[i : int(b * sr)], sr, lo, min(hi, sr * 0.45), n, hop)
    # where it pours: well louder than the calm of this stretch
    P, _, f = stft(x[i : int(b * sr)], sr, n, hop)
    e = smooth(10 * np.log10(P[:, f > 1000].sum(1) + 1e-9), 9)[: len(Z)]
    calm, busy = np.percentile(e, (8, 75))
    live = e > calm + 0.4 * (busy - calm) if busy - calm > 8 else np.ones(len(e), bool)
    dur, rows = b - a, []
    size = dur
    while size > 0.9:
        for s in np.arange(0, dur - size + 1e-6, max(size / 4, 0.25)):
            p, q = int(s * 60), int((s + size) * 60)
            if q - p < 40:
                continue
            up, f0, f1, down = rising(Z[p:q], t[p:q], g)
            r = math.log2(f1 / f0) if f0 else 0
            rows.append(
                dict(
                    a=a + s,
                    b=a + s + size,
                    up=up,
                    down=down,
                    f0=f0,
                    f1=f1,
                    p=p,
                    q=q,
                    s=(up - max(down, 0.1)) * math.sqrt(size) * min(1, r / 0.5),
                )
            )
        size /= 1.5
    rows = [r for r in rows if live[r["p"] : r["q"]].mean() > 0.5]
    if not rows:
        return None
    o = max(rows, key=lambda o: o["s"])
    # follow it on both sides for as long as it pours
    p, q = o["p"], o["q"]
    u = (np.arange(len(Z)) - p) / (q - p)
    while p > 0 and live[max(0, p - 12) : p].any():
        p -= 1
    while q < len(Z) and live[q : q + 12].any():
        q += 1
    line = 1 / np.clip((1 - u) / o["f0"] + u / o["f1"], 1 / g[-1], 1 / g[0])
    o.update(p=p, q=q, t=a + t[p:q])
    Z = Z[p:q]
    o["f"] = ridge(Z, g, line[p:q])
    # only where the band is really there: between pours the line is a guess
    k = np.round(OCT * np.log2(o["f"] / g[0])).astype(int)
    M = smooth(Z - Z.mean(0), 5)
    clear = smooth(M[np.arange(len(k)), np.clip(k, 0, len(g) - 1)], 9) > 0.5
    clear &= live[o["p"] : o["q"]]
    on, best = 0, (0, len(k))
    run = [i for i in np.flatnonzero(clear)]
    cut = [0] + [i + 1 for i in range(len(run) - 1) if run[i + 1] - run[i] > 24] + [len(run)]
    for i, j in zip(cut, cut[1:]):
        if j - i > on:
            on, best = j - i, (run[i], run[j - 1] + 1)
    o["t"], o["f"] = o["t"][slice(*best)], o["f"][slice(*best)]
    o["share"] = on / max(1, best[1] - best[0])
    return o


# ---------------------------------------------------------------- turning


def upright(A, half):
    """log spectrum measured against its own floor within `half` bins, so that lines stand up"""
    L = np.log(A + 1e-14)
    k = np.arange(0, L.shape[1], max(1, half // 3))
    p = np.pad(L, ((0, 0), (half, half)), mode="reflect")
    floor = np.stack([np.median(p[:, i : i + 2 * half + 1 : max(1, half // 12)], 1) for i in k], 1)
    out = np.empty_like(L)
    for i in range(len(L)):
        out[i] = L[i] - np.interp(np.arange(L.shape[1]), k, floor[i])
    return out


def comb(U, f, base, top, most=14):
    """how well each base rate explains the lines of U: on its multiples high, half way between them low"""
    df, out = f[1] - f[0], np.zeros((len(U), len(base)))
    U = np.clip(U, -0.5, 4)
    U = np.maximum(U, np.maximum(np.roll(U, 1, 1), np.roll(U, -1, 1)) * 0.8)
    for j, b in enumerate(base):
        k = np.arange(1, max(2, min(most, int(top / b))) + 1)
        w = 1 / np.sqrt(k)
        q = lambda m: U[:, np.clip(np.round(m * b / df).astype(int), 0, U.shape[1] - 1)]
        out[:, j] = (q(k) @ w - q(k - 0.5) @ w) / w.sum() * min(1, len(k) / 4) ** 0.5
    return out


def follow(C, stiff):
    """best path through scores (times x values) that moves by few steps at a time"""
    n, k = C.shape
    cost, back, r = C[0].copy(), np.zeros((n, k), int), 4
    for i in range(1, n):
        p = np.pad(cost, r, constant_values=-1e9)
        w = np.stack([p[r + d : r + d + k] - stiff * abs(d) for d in range(-r, r + 1)])
        m = w.argmax(0)
        back[i] = np.arange(k) + m - r
        cost = w[m, np.arange(k)] + C[i]
    q = np.zeros(n, int)
    q[-1] = int(cost.argmax())
    for i in range(n - 1, 0, -1):
        q[i - 1] = back[i, q[i]]
    return q


def beats(x, sr, lo=0.4, hi=60.0):
    """repeated knocks: for each of four bands the rate a second at which it swells, how clear and how deep"""
    out, fs = [], 400
    hop = sr // fs
    P, t, f = stft(x, sr, max(64, 2 * hop), hop)
    for a, b in ((60, 400), (400, 1500), (1500, 4000), (4000, 10000)):
        if b > sr / 2 * 1.05:
            continue
        e = np.sqrt(P[:, (f >= a) & (f < b)].sum(1))
        e = e / (smooth(e, int(fs * 2)) + 1e-9)
        n = len(e)
        m = 2 ** int(math.log2(max(256, min(n, fs * 12))))
        w = np.hanning(m)
        seg = [
            np.abs(np.fft.rfft((e[i : i + m] - e[i : i + m].mean()) * w, 4 * m)) ** 2
            for i in range(0, n - m + 1, m // 2)
        ]
        if not seg:
            continue
        E, q = np.mean(seg, 0)[None], np.fft.rfftfreq(4 * m, 1 / fs)
        U = upright(E, int(8 / q[1]))
        base = np.geomspace(max(lo, 2.5 * fs / m), hi, 900)
        s = comb(U, q, base, 150, 10)[0]
        k = int(s.argmax())
        r = float(base[k])
        near = (q > r * 0.985) & (q < r * 1.015)
        if near.any():
            r = float(q[near][E[0][near].argmax()])
        on = [float(E[0][int(round(j * r / q[1]))]) for j in range(1, 6) if j * r < q[-1]]
        out.append(
            dict(
                band=(a, b),
                rate=r,
                clear=float(s[k]),
                deep=float(2 * math.sqrt(sum(on)) / (w.sum()) * 1.41),
                U=U[0],
                q=q,
            )
        )
    return out


def turning(x, sr, lo=14.0, hi=420.0):
    """the base rate of an engine, motor or fan at every moment from its stack of level lines, then everything
    measured against it: dict"""
    n, hop = 8192 if sr > 15000 else 4096, int(0.08 * sr)
    P, t, f = stft(x, sr, n, hop)
    keep = P.sum(1) > np.median(P.sum(1)) * 1e-3
    P, t = P[keep], t[keep]
    m = int(f.searchsorted(3200))
    U = upright(smooth(P[:, :m], 3), 14)
    base = np.geomspace(lo, hi, int(48 * math.log2(hi / lo)))
    C = comb(U, f, base, 3000)
    q = follow(C, 0.35)
    f0 = base[q]
    clear = float(C[np.arange(len(q)), q].mean())
    f0 = smooth(f0, 5)
    # finer: the multiples up to the 14th tell the base rate to a fraction of a percent
    fine = np.linspace(0.975, 1.025, 41)
    got = []
    for i in range(len(t)):
        a, b = max(0, i - 2), i + 3
        row = U[a:b].mean(0)[None]
        got.append(f0[i] * fine[int(comb(row, f, f0[i] * fine, 3000)[0].argmax())])
    f0 = smooth(np.array(got), 5)
    o = orders(x, sr, t, f0)
    if (
        o is not None and uneven(o) > 9 and np.median(f0) * 2 < hi
    ):  # every other tone hardly there: half the true rate
        f0 = f0 * 2
        o = orders(x, sr, t, f0)
    return dict(t=t, f=f0, clear=clear, orders=o)


def uneven(o):
    """how many dB the even multiples of the base rate stand over the odd ones, typically"""
    q, d = o
    at = lambda k: float(d[np.abs(q - k) < 0.08].max(initial=-200))
    return float(np.median([at(k) for k in (2, 4, 6)]) - np.median([at(k) for k in (1, 3, 5)]))


def whole(x, sr, lo=2.5, hi=200.0):
    """how often the whole waveform comes back, by laying it over itself: (rate a second, 0-1 how alike, share of the
    windows that agree). For an engine this is one full cycle, for a rotor one blade or one turn"""
    n, got = int(0.9 * sr), []
    y = smooth(x, sr // 2400)
    y = y - smooth(y, sr // 25)
    for a in range(0, max(1, len(y) - n + 1), n // 2):
        z = y[a : a + n]
        r = np.fft.irfft(np.abs(np.fft.rfft(z, 2 * len(z))) ** 2)[: len(z) * 2 // 3]
        r = r / (r[0] + 1e-12) * len(z) / (len(z) - np.arange(len(r)))
        i, j = int(sr / hi), min(len(r) - 1, int(sr / lo))
        q = np.arange(i, j)
        up = q[(r[q] >= r[q - 1]) & (r[q] > r[q + 1])]
        if len(up):
            k = up[r[up] > 0.93 * r[up].max()][0]
            got.append((sr / k, r[k]))
    if not got:
        return 0.0, 0.0, 0.0
    f, r = np.array(got).T
    m = float(np.median(f))
    return m, float(np.median(r)), float(np.mean(np.abs(f / m - 1) < 0.06))


def orders(x, sr, t, f0, per=64, cycles=32):
    """spectrum against multiples of the base rate, the speed changes taken out: (multiples, level in dB)"""
    s = np.arange(len(x)) / sr
    turn = np.cumsum(np.interp(s, t, f0)) / sr
    m = per * cycles
    top = per * float(np.median(f0)) / 2.2
    x = smooth(x, max(1, int(sr / top / 2)))  # nothing above what the new grid can hold
    y = np.interp(np.arange(0, turn[-1], 1 / per), turn, x)
    if len(y) < m:
        return None
    w = np.hanning(m)
    E = np.mean([np.abs(np.fft.rfft(y[i : i + m] * w)) ** 2 for i in range(0, len(y) - m + 1, m // 2)], 0)
    return np.arange(len(E)) / cycles, 10 * np.log10(E + 1e-14)


def lines(o, upto=6.05, least=8.0):
    """[(multiple, dB over its surroundings, dB)] of the lines in an order spectrum"""
    q, d = o
    out, k = [], int(np.searchsorted(q, upto))
    for i in range(3, k):
        if d[i] < d[max(0, i - 4) : i + 5].max():
            continue
        calm = np.median(d[max(0, i - 12) : i + 13])
        if d[i] - calm > least:
            out.append((float(q[i]), float(d[i] - calm), float(d[i])))
    return out


def swing(table, band, rate):
    """how far the loudness of a band swings at one repetition rate, 0 to 1"""
    if band not in table:
        return 0.0
    q, E, w = table[band]
    k = int(rate / q[1])
    r = 1 + int(0.006 * k)
    return min(1.0, float(2.8 * math.sqrt(E[max(0, k - r) : k + r + 2].max()) / w))


def knocks(x, sr, o, lo=0.12, hi=12.0):
    """repeated knocks against the base rate, speed changes taken out: for each band (multiple of the base rate,
    how clear, how deep), as `beats` gives them against the clock"""
    out, table, fs = [], {}, 1500
    hop = sr // fs
    P, t, f = stft(x, sr, 64, hop)
    turn = np.cumsum(np.interp(t, o["t"], o["f"])) * hop / sr
    per = 32
    grid = np.arange(0, turn[-1], 1 / per)
    m = 2 ** int(math.log2(max(256, min(len(grid), per * 256))))
    for a, b in ((1000, 2500), (2500, 5000), (5000, 10000)):
        if b > sr / 2 * 1.05:
            continue
        e = np.sqrt(P[:, (f >= a) & (f < b)].sum(1))
        e = np.interp(grid, turn, smooth(e, max(1, int(fs / max(np.median(o["f"]) * per, 1)))))
        e = e / (smooth(e, per * 20) + 1e-9)
        if len(e) < m:
            continue
        w = np.hanning(m)
        s = [
            np.abs(np.fft.rfft((e[i : i + m] - e[i : i + m].mean()) * w, 2 * m)) ** 2
            for i in range(0, len(e) - m + 1, m // 2)
        ]
        E = np.mean(s, 0)
        q = np.fft.rfftfreq(2 * m, 1 / per)
        U = upright(E[None], max(6, int(0.4 / q[1])))
        table[a, b] = (q, E, w.sum())
        base = np.geomspace(max(lo, 5 * per / m), hi, 1400)
        for _ in range(3):
            c = comb(U, q, base, per / 2.1, 8)[0]
            k = int(c.argmax())
            if c[k] < 1.2:
                break
            r = float(base[k])
            deep = swing(table, (a, b), r)
            out.append(dict(band=(a, b), rate=r, clear=float(c[k]), deep=deep))
            for j in range(1, int(per / 2 / r) + 1):  # what is left once this one is taken out
                i = int(round(j * r / q[1]))
                w_ = 3 + int(0.004 * i)
                U[0, max(0, i - w_) : i + w_ + 1] = 0
    # the same rate in several bands is one thing
    best = []
    for k in sorted(out, key=lambda k: -k["clear"]):
        # its multiples are the same thing seen again
        n = lambda b: k["rate"] / b["rate"] - max(1, round(k["rate"] / b["rate"]))
        if (
            k["clear"] > 1.5
            and k["deep"] > 0.06
            and all(abs(n(b)) > 0.015 * k["rate"] / b["rate"] for b in best)
        ):
            best.append(k)
    return best, table


# ---------------------------------------------------------------- driving past


def past(x, sr, lo=250, hi=6000, fast=95.0):
    """speed of something that drives or flies past at an even pace, from the fall of all its tones: every speed,
    moment and distance is tried, and the one that lines the tones up best wins"""
    n, hop = 4096 if sr > 15000 else 2048, int(0.12 * sr)
    P, t, f = stft(x, sr, n, hop)
    oct_ = 96
    g = lo * 2 ** (np.arange(int(oct_ * math.log2(min(hi, sr * 0.45) / lo))) / oct_)
    L = np.log(np.stack([np.interp(g, f, p) for p in P]) + 1e-12)
    Z = np.clip(L - smooth(L, oct_ // 6, 1), -1, 3)
    Z = (Z - Z.mean(1, keepdims=True)) * np.hanning(Z.shape[1])
    m = min(160, Z.shape[1] // 2)
    F = np.fft.rfft(Z, axis=1)[:, 1:m]
    F = (F / (np.sqrt((np.abs(F) ** 2).sum(1, keepdims=True)) + 1e-9)).astype(np.complex64)
    w = (2j * np.pi * np.arange(1, m) / Z.shape[1] * oct_).astype(np.complex64)
    loud = smooth(np.sqrt(P[:, (f > lo) & (f < hi)].sum(1)), 5)

    def score(F, v, tc, d, own=0.0):
        """how well the tones line up, 0 to 1, for arrays of speeds, moments of passing and nearest distances.
        own = octaves a second by which the source itself slides (an engine that speeds up)"""
        out = []
        for a in range(0, len(v), 200):
            q = v[a : a + 200, None] * (t[None] - tc[a : a + 200, None])
            away = v[a : a + 200, None] * q / np.sqrt(d[a : a + 200, None] ** 2 + q**2)
            s = np.log2(1 + away / AIR) - np.broadcast_to(own, v.shape)[a : a + 200, None] * (
                t[None] - t.mean()
            )
            s = s.astype(np.float32)  # octaves too low by; put back up
            A = np.einsum("tm,ctm->cm", F, np.exp(-s[..., None] * w)) / len(t)
            out.append((np.abs(A) ** 2).sum(1))
        return np.concatenate(out)

    k = int(loud.argmax())
    tcs = np.clip(t[k] + np.linspace(-1.5, 1.5, 9), t[0] + 0.3, t[-1] - 0.3)
    grid = np.meshgrid(np.geomspace(3, fast, 20), tcs, np.geomspace(1.5, 60, 5), indexing="ij")
    V, T, D = (q.ravel() for q in grid)
    S = score(F, V, T, D)
    # played backwards the tones would rise, which nothing driving past does: that shows what luck gives
    luck = float(score(F[::-1], V, t[0] + t[-1] - T, D).max())
    i = int(S.argmax())
    v, tc, d, best = float(V[i]), float(T[i]), float(D[i]), float(S[i])
    still = float(score(F, np.zeros(1), np.array([tc]), np.ones(1))[0])
    own = 0.0
    for r in (0.15, 0.08, 0.03, 0.012):
        q = np.arange(-2.0, 3)
        g_ = np.meshgrid(
            v * (1 + r * q), tc + 3 * r * q, d * (1 + 4 * r) ** q, own + r * q * 0.07, indexing="ij"
        )
        g_ = [z.ravel() for z in g_]
        s = score(F, *g_)
        i = int(s.argmax())
        v, tc, d, own, best = *(float(z[i]) for z in g_), float(s[i])
    # speeds that fit nearly as well, with the others free
    vv = v * np.linspace(0.6, 1.6, 21)
    g_ = np.meshgrid(
        vv,
        tc + np.array([-0.2, 0, 0.2]),
        d * 1.5 ** np.arange(-2.0, 3),
        own + 0.008 * np.arange(-3.0, 4),
        indexing="ij",
    )
    s = score(F, *(z.ravel() for z in g_)).reshape(21, -1).max(1)
    ok = vv[s > best - 0.12 * max(best - max(still, luck), 1e-3)]
    base = max(still, luck)
    return dict(
        v=v,
        tc=tc,
        d=d,
        own=own,
        lo=float(min(ok.min(), v * 0.95)),
        hi=float(max(ok.max(), v * 1.05)),
        gain=(best - base) / (base + 1e-9),
        best=best,
        still=still,
        luck=luck,
        t=t,
        g=g,
        Z=Z,
    )


# ---------------------------------------------------------------- beats, hum, rooms, what is underneath


def ticking(t, db, lo=0.045, hi=6.0):
    """the even beat among the hits at times t: dict with the period, how even it is, how many beats are heard, and
    whether every second one comes early or late (tick and tock). None when nothing is even"""
    t, db = np.asarray(t), np.asarray(db)
    if len(t) < 4:
        return None
    ok = db > np.percentile(db, 90) - 20
    t, db = t[ok], db[ok]
    w = np.clip((db - np.percentile(db, 90) + 26) / 26, 0.1, 1)
    long, tries = t[-1] - t[0], []
    if long < 4 * lo:
        return None
    P = np.geomspace(lo, min(hi, long / 2.5), 8000)
    z = np.concatenate(
        [
            np.abs((np.exp(2j * np.pi * t[None] / P[a : a + 500, None]) * w).sum(1))
            for a in range(0, len(P), 500)
        ]
    )
    top = np.flatnonzero((z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:])) + 1
    for k in top[np.argsort(-z[top])][:14]:
        tries += [P[k] * m for m in (0.5, 1, 2, 3)]
    best = None
    for p in tries:
        o = fit_beat(t, w, p, long) if lo <= p <= long / 2.5 else None
        if o and (best is None or o["clear"] > best["clear"]):
            best = o
    return best


def fit_beat(t, w, p, long):
    """the beat of about period p that fits the hits t best. clear = 1: every beat has its hit and every hit its beat"""
    lone = np.ones(len(t), bool)  # an echo or a second click right after a stronger hit is part of it
    for i in range(1, len(t)):
        j = i - 1
        while j >= 0 and t[i] - t[j] < min(0.3 * p, 0.25):
            if w[j] > w[i] - 0.05:
                lone[i] = False
                break
            j -= 1
    t, w = t[lone], w[lone]
    if len(t) < 4:
        return None
    ph = np.angle((np.exp(2j * np.pi * t / p) * w).sum()) / (2 * np.pi) * p
    t0 = ph
    for _ in range(4):
        k = np.round((t - t0) / p)
        good = np.abs(t - t0 - k * p) < 0.15 * p
        if len(np.unique(k[good])) < 4:
            return None
        p, t0 = np.polyfit(k[good], t[good], 1, w=w[good])
        if p <= 0:
            return None
    k = np.round((t - t0) / p).astype(int)
    off = t - t0 - k * p
    good = np.abs(off) < 0.15 * p
    kk, oo = k[good], off[good]
    heard, of = len(np.unique(kk)), int(kk.max() - kk.min()) + 1
    mine = w[good].sum() / w.sum()
    even_ = kk % 2 == 0
    split = float(np.median(oo[even_]) - np.median(oo[~even_])) if even_.any() and (~even_).any() else 0.0
    err = float(np.std(oo) / p * 3.5 / math.sqrt(len(kk)) / max(3, of))
    # by luck three hits in ten lie this near to a beat
    clear = (
        max(0.0, (mine - 0.3) / 0.7)
        * max(0.0, (heard / of - 0.3) / 0.7)
        * min(1, of / 6)
        * math.sqrt(min(1, of * p / long + 0.2))
    )
    clear *= 1 - min(1, float(np.std(oo) / p) / 0.087) ** 2  # 0.087: spread evenly over the window
    return dict(
        period=float(p),
        err=max(err, 3e-5),
        heard=heard,
        of=of,
        other=int((~good).sum()),
        jitter=float(np.std(oo)),
        split=split,
        clear=float(clear),
        times=t[good],
    )


def mains(x, sr):
    """hum from the power line: (nominal 50 or 60, exact Hz, dB over the noise, dB over the other grid) or None"""
    sr2 = 1500
    y = smooth(x, sr // sr2)[:: sr // sr2]
    r = sr / (sr // sr2)
    n = min(len(y), int(r * 30))
    if n < r * 2:
        return None
    w = np.hanning(n)
    E = np.mean(
        [np.abs(np.fft.rfft(y[i : i + n] * w, 4 * n)) ** 2 for i in range(0, len(y) - n + 1, max(1, n // 2))],
        0,
    )
    f = np.fft.rfftfreq(4 * n, 1 / r)
    wide = max(0.06, 2.5 / (n / r))
    best = []
    for base in (50, 60):
        cand = base * np.linspace(0.994, 1.006, 61)
        rows = []
        for m in range(1, 11):
            if m * base > 600 or (m * base) % 300 == 0:
                continue  # 300 and 600 belong to both
            near = (np.abs(f - m * base) < 12) & (np.abs(f - m * base) > 0.006 * m * base + 2 * wide)
            calm = np.median(E[near]) + 1e-20
            v = 10 * np.log10(np.interp(m * cand, f, E) / calm)
            rows.append(np.clip(v, 0, 30) + 0.05 * v)  # past 30 dB only the shape of the peak counts
        R = np.array(rows)
        s = np.sort(R, 0)[-4:].sum(0)
        k = int(s.argmax())
        best.append((float(s[k]) / 4, float(cand[k]), base, int((R[:, k] > 10).sum())))
    best.sort(reverse=True)
    return best[0][2], best[0][1], best[0][0], best[0][0] - best[1][0], best[0][3]


def fading(x, sr, t):
    """how a room lets a sharp sound die away after each strong hit at times t: [(time, seconds for 60 dB, dB used)]"""
    n = max(1, sr // 200)
    P, _, f = stft(x, sr, 512, n)
    e = P[:, (f > 500) & (f < 5000)].sum(1) + 1e-14
    out = []
    for k, a in enumerate(t):
        i = int(a * sr / n)
        i += int(e[i : i + 8].argmax())
        j = min(len(e), int((t[k + 1] if k + 1 < len(t) else 1e9) * sr / n) - 3, i + 1000)
        calm = np.percentile(e[max(0, i - 600) : i + 1000], 8) + 1e-12
        y = 10 * np.log10(smooth(e[i:j], 5) / calm + 1e-9) if j > i + 12 else np.zeros(1)
        stop = np.flatnonzero(y < 8)
        y = y[5 : stop[0] if len(stop) else len(y)]  # the first 25 ms are the hit itself
        if len(y) < 8 or y[0] - y[-1] < 12:
            continue
        s, c = np.polyfit(np.arange(len(y)) * n / sr, y, 1)
        if s < 0 and np.std(y - (c + s * np.arange(len(y)) * n / sr)) < 4:
            out.append((float(a), float(-60 / s), float(y[0] - y[-1])))
    return out


def echo(x, sr, t, lo=0.11, hi=2.5):
    """a copy of every sharp sound that comes back later: (delay in s, how clear, hits that show it) or None"""
    n = sr // 1000
    P, _, f = stft(x, sr, 128, n)
    e = np.sqrt(P[:, (f > 400) & (f < 8000)].sum(1))
    L = np.log(e + np.percentile(e, 20) + 1e-9)
    rows = []
    m = int(hi * 1000)
    for a in t:
        i = int(a * 1000)
        y = L[i : i + m]
        if len(y) < 200:
            continue
        y = np.pad(y, (0, m - len(y)), constant_values=np.nan)
        for b in t:  # the next clap is no echo of this one
            if b > a:
                y[max(0, int((b - a) * 1000) - 15) : max(0, int((b - a) * 1000) + 60)] = np.nan
        rows.append(y - smooth(np.nan_to_num(y, nan=np.nanmedian(y)), 121))
    if len(rows) < 2:
        return None
    M = smooth(np.nan_to_num(np.array(rows)), 5, 1)
    s = np.median(M, 0) if len(M) > 2 else M.min(0)
    a = int(lo * 1000)
    k = a + int(s[a:].argmax())
    here = int(s[:40].argmax())  # where the hit itself shows on this scale
    away = np.abs(np.arange(len(s)) - k) > 30
    away[:a] = False
    noise = np.percentile(s[away], 99.5) + 1e-6
    return float((k - here) / 1000), float(s[k] / noise), int((M[:, k] > noise).sum()), len(M)


def underneath(x, sr, share=25):
    """what goes on all the time under the louder things: the sound with everything above the usual background taken
    down to it, its level lines and how loud each band is. (sound, frequencies, power, how
    undisturbed each moment is, seconds between the moments)"""
    n, hop = 2048, 512
    p = np.pad(np.asarray(x, np.float32), n)
    w = np.hanning(n + 1)[:-1].astype(np.float32)
    F = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(p, n)[::hop] * w, axis=1)
    A = np.abs(F) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    k = np.ones(9) / 9
    B = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, A)
    live = B.sum(1) > 1e-9
    r = int(6 * sr / hop)  # the calm level of each pitch within 6 s to either side
    at = range(0, len(B), r // 3)
    C = np.array(
        [
            np.percentile(B[max(0, a - r) : a + r][live[max(0, a - r) : a + r]], share, 0)
            if live[max(0, a - r) : a + r].sum() > 5
            else B[a]
            for a in at
        ]
    )
    C = C[np.minimum(np.arange(len(B)) // (r // 3), len(C) - 1)] * 1.25
    g = np.minimum(1, np.sqrt(1.6 * C / np.maximum(B, 1e-20)))
    calm = (g > 0.75).mean(1)  # moment by moment
    y = np.fft.irfft(F * g, n) * w
    out = np.zeros(len(p) + n)
    for i in range(len(y)):
        out[i * hop : i * hop + n] += y[i]
    return (out / 1.5)[n : n + len(x)].astype(np.float32), f, np.median(C, 0), calm[2:], hop / sr
