"""Patterns that editing and encoding faults leave in the sound. Each lead is something to look at, not a verdict."""

import math
import re

import numpy as np

from .audio import HOP, HOPS_PER_SECOND, NFFT, SR, pitch
from .util import calm, clock


def roll(y, r):
    """every window of 2r+1 values, one row per value"""
    return np.lib.stride_tricks.sliding_window_view(np.pad(y, r, mode="edge"), 2 * r + 1)


def gain_steps(snd):
    """gain step: every steady band moves by the same amount at the same moment"""
    fr = HOPS_PER_SECOND
    m = snd.mel
    n = len(m)
    flo = m.max() - 75
    out = []
    W = int(0.09 * fr)
    y = np.maximum(m, m.max() - 105)
    loose = []
    cs = np.concatenate([np.zeros((1, m.shape[1])), np.cumsum(y, 0)])
    c2 = np.concatenate([np.zeros((1, m.shape[1])), np.cumsum(y**2, 0)])
    gain = np.zeros(n)

    def ms_(p, q):
        u = (cs[q] - cs[p]) / (q - p)
        return u, np.sqrt(np.maximum((c2[q] - c2[p]) / (q - p) - u * u, 0))

    for i in range(W + 2, n - W - 3):
        (a, sa), (b, sb) = ms_(i - 1 - W, i - 1), ms_(i + 3, i + 3 + W)
        ok = (np.maximum(a, b) > flo + 14) & (np.minimum(a, b) > m.max() - 100) & (sa < 2) & (sb < 2)
        if ok.sum() < 5:
            continue
        d = (b - a)[ok]
        md = np.median(d)
        sp = np.percentile(d, 80) - np.percentile(d, 20)
        if abs(md) > 5 and sp < max(1.2, 0.13 * abs(md)):
            gain[i] = md
        elif abs(md) > 7 and sp < 0.35 * abs(md) and ok.sum() >= 8:
            loose.append((i, md, sp))
    for (
        i,
        d1,
        _,
    ) in loose:  # weaker evidence counts when an equal step the other way follows or came before
        for j, d2, _ in loose:
            if 0.15 * fr < abs(j - i) < 3 * fr and abs(d1 + d2) < 2 and not gain[max(0, i - 4) : i + 5].any():
                gain[i] = d1
                break
    i = 0
    while i < n:
        if gain[i]:
            j = i
            while j < n and (gain[j : j + 4] != 0).any():
                j += 1
            k = i + int(np.abs(gain[i:j]).argmax())
            out.append(
                dict(
                    t=(k + 1) / fr,
                    what=f"whole mix steps {gain[k]:+.0f} dB at once",
                    s=20 + abs(gain[k]) * 2,
                )
            )
            i = j
        else:
            i += 1
    return out


def pitch_steps(snd):
    """pitch step: the pattern of tones moves up or down as one"""
    fr = HOPS_PER_SECOND
    m = snd.mel
    n = len(m)
    out = []
    f = 110 * 2 ** (np.arange(0, 5 * 36) / 36)
    fb = f / (SR / NFFT)
    i0 = fb.astype(int)
    w = (fb - i0).astype(np.float32)
    X = np.log(snd.S + 1e-3)
    Q = X[:, i0] * (1 - w) + X[:, i0 + 1] * w
    Q = Q - np.stack([np.convolve(q, np.ones(25) / 25, "same") for q in Q])
    W = int(0.28 * fr)
    g = int(0.03 * fr) + 1
    cs = np.concatenate([np.zeros((1, Q.shape[1])), np.cumsum(Q, 0)])
    st = max(1, int(0.012 * fr))
    hit = []
    at = np.arange(W + g, n - W - g, st)
    for i in np.array_split(at, len(at) // 4000 + 1) if len(at) else []:  # all at once, a part at a time
        a = np.maximum((cs[i - g] - cs[i - g - W]) / W, 0)
        b = np.maximum((cs[i + g + W] - cs[i + g]) / W, 0)
        on = (a.std(1) >= 0.12) & (b.std(1) >= 0.12)
        i, a, b = i[on], a[on], b[on]
        if not len(i):
            continue

        def alike(z):
            """how well the pattern before fits the one after, moved by z thirds of a semitone"""
            p, q = a[:, max(0, -z) : a.shape[1] - max(0, z)], b[:, max(0, z) : b.shape[1] - max(0, -z)]
            p, q = p - p.mean(1, keepdims=True), q - q.mean(1, keepdims=True)
            c = (p * q).sum(1) / np.sqrt((p * p).sum(1)) / np.sqrt((q * q).sum(1))
            return np.clip(np.nan_to_num(c, nan=-1), -1, 1)

        r0 = np.max([alike(z) for z in (-1, 0, 1)], 0)
        far = [z for z in range(-24, 25) if abs(z) > 3]
        R = np.array([alike(z) for z in far])
        k, r = R.argmax(0), R.max(0)
        for j in np.flatnonzero((r > 0.62) & (r - r0 > 0.3)):
            hit.append((float(r[j] - r0[j]), float(i[j] / fr), far[k[j]] / 3))
    for z in sorted(hit, reverse=True):
        if all(abs(z[1] - o["t"]) > 0.3 for o in out if "tones shift" in o["what"]):
            out.append(dict(t=z[1], what=f"all tones shift {z[2]:+.1f} semitones together", s=30 * z[0]))
    return out


def dropouts(snd):
    """cut to nothing and back, short"""
    out = []
    z = np.abs(snd.x) < 1e-4
    e = np.flatnonzero(np.diff(np.concatenate([[0], z.view(np.int8), [0]])))
    for p, q in zip(e[::2], e[1::2]):
        d = (q - p) / SR
        if 0.012 < d < 1.5 and p > SR * 0.05 and q < len(snd.x) - SR * 0.05:
            k0, k1 = int(p / HOP), int(q / HOP)
            lv = max(
                snd.db[max(0, k0 - 12) : max(1, k0 - 1)].mean(),
                snd.db[k1 + 2 : k1 + 13].mean() if k1 + 13 < len(snd.db) else -99,
            )
            if lv > -50:
                out.append(
                    dict(
                        t=p / SR,
                        what=f"sound cuts to nothing for {d * 1000:.0f} ms, was {lv:.0f} dB around it",
                        s=30 + lv / 2 + 20,
                    )
                )
    return out


def clicks(snd):
    """clicks: one sample step far beyond its surroundings"""
    out = []
    d2 = np.abs(np.diff(snd.x, 2))
    k = 256
    r = np.sqrt((d2[: len(d2) // k * k].reshape(-1, k) ** 2).mean(1)) + 1e-5
    pk = d2[: len(d2) // k * k].reshape(-1, k).max(1)
    nb = np.array([np.median(r[max(0, i - 4) : i + 5]) for i in range(len(r))])
    c = [i for i in np.nonzero((pk > 14 * nb) & (pk > 0.02))[0]]
    lt = -1
    for i in c:
        if i * k / SR - lt > 0.05 and r[min(len(r) - 1, i + 2)] < 3 * nb[i] and r[max(0, i - 2)] < 3 * nb[i]:
            out.append(
                dict(
                    t=i * k / SR,
                    what=f"click: sample step {pk[i] / nb[i]:.0f}x its surroundings",
                    s=min(30, pk[i] / nb[i]) * 0.8,
                )
            )
        lt = i * k / SR
    return out


def blocks(snd):
    """block-shaped sound: comes on hard, stays level, stops hard. beeps, bursts, pasted sounds"""
    fr = HOPS_PER_SECOND
    m = snd.mel
    n = len(m)
    flo = m.max() - 75
    out = []
    Gm = np.stack([m[:, z : z + 4].max(1) for z in range(0, m.shape[1], 4)], 1)
    hits = {}
    for z in range(Gm.shape[1]):
        y = np.maximum(Gm[:, z], flo + 8)
        up = y[4:] - y[:-4]
        for i in np.nonzero((up[1:-1] > 11) & (up[1:-1] >= up[:-2]) & (up[1:-1] > up[2:]))[0] + 1:
            s0 = i + 4
            top = y[s0 : s0 + 3].mean()
            e0 = s0
            while e0 < n - 5 and e0 - s0 < 0.45 * fr and abs(y[e0] - top) < 3.5:
                e0 += 1
            if (e0 - s0) / fr > 0.03 and e0 < n - 5 and y[min(n - 1, e0 + 3)] < top - 10:
                hits.setdefault(int(round((i + 2) / 3)), []).append((e0 - i - 2, z))
    for q in sorted(hits):
        h = hits[q] + hits.get(q + 1, [])
        L_ = np.array([x[0] for x in h])
        med = np.median(L_)
        same = int((np.abs(L_ - med) <= 3).sum())
        t = q * 3 / fr
        if (
            len(h) <= 2 and med / fr > 0.06
            if snd.in_speech(t)
            else same >= 3 or len(h) == same and med / fr > 0.045
        ) and all(abs(t - o["t"]) > 0.06 for o in out if "block" in o["what"]):
            out.append(
                dict(
                    t=t,
                    what=f"block-shaped sound: on hard, level for {med / fr * 1000:.0f} ms, off hard ({same} bands, around {snd.mf[int(np.median([x[1] for x in h])) * 4]:.0f} Hz)",
                    s=12 + 5 * same - 8 * snd.in_speech(t),
                )
            )
    return out


def whistles(snd):
    """a steady whistle: one narrow line that holds its pitch and level, comes on hard and stops hard, even under a voice"""
    fr = HOPS_PER_SECOND
    m = snd.mel
    n = len(m)
    out = []
    b0, b1 = int(700 / SR * NFFT), int(9000 / SR * NFFT)
    X = 20 * np.log10(snd.S[:, b0 - 8 : b1 + 8] + 1e-4)
    mid = X[:, 8:-8]
    side = np.maximum(
        np.stack([X[:, 8 + z : X.shape[1] - 8 + z] for z in (-8, -7, -6, -5)]).mean(0),
        np.stack([X[:, 8 + z : X.shape[1] - 8 + z] for z in (5, 6, 7, 8)]).mean(0),
    )
    on = (mid - side > 12) & (mid > mid.max() - 45) & (mid >= X[:, 7:-9]) & (mid >= X[:, 9:-7])
    for z in np.nonzero(on.sum(0) > 0.045 * fr)[0]:
        q = on[:, z]
        e = np.flatnonzero(np.diff(np.concatenate([[0], q.view(np.int8), [0]])))
        for p0, p1 in zip(e[::2], e[1::2]):
            if 0.045 * fr <= p1 - p0 <= 0.5 * fr and p0 > 4 and p1 < n - 6:
                y = mid[p0:p1, z]
                core = y[2:-2] if len(y) > 7 else y
                if (
                    core.std() < 2.2
                    and y.max() - mid[p0 - 4 : p0 - 1, z].max() > 11
                    and y.max() - mid[p1 + 2 : p1 + 5, z].max() > 11
                    and all(abs(p0 / fr - o["t"]) > 0.05 for o in out if "whistle" in o["what"])
                ):
                    out.append(
                        dict(
                            t=p0 / fr,
                            what=f"steady whistle or beep: {(z + b0) * SR / NFFT:.0f} Hz, level for {(p1 - p0) / fr * 1000:.0f} ms, on and off hard",
                            s=34 + min(20, y.max() - side[p0:p1, z].mean() - 12),
                        )
                    )
    return out


def voice_jumps(snd):
    """the voice jumps in pitch in the middle of talking"""
    out = []
    if snd.speech:
        p = pitch(snd.x, snd.speech)
        idx = np.nonzero(~np.isnan(p))[0]
        last = -9
        for q in range(12, len(idx) - 12):
            i, j = idx[q - 1], idx[q]
            if j - i > 12 or idx[q] - idx[q - 12] > 40 or idx[q + 11] - idx[q] > 40:
                continue
            a_, b_ = np.median(p[idx[q - 12 : q]]), np.median(p[idx[q : q + 12]])
            st_ = 12 * math.log2(b_ / a_)
            near = 12 * math.log2(np.median(p[idx[q : q + 4]]) / np.median(p[idx[q - 4 : q]]))
            if 3 < abs(near) < 9 and abs(st_) > 3 and j * 0.01 - last > 0.25:
                out.append(
                    dict(
                        t=j * 0.01,
                        what=f"voice pitch jumps {near:+.1f} semitones ({a_:.0f} to {b_:.0f} Hz)",
                        s=8 + 2 * abs(near),
                    )
                )
                last = j * 0.01
    return out


def muffled(snd):
    """highs vanish while the rest goes on"""
    fr = HOPS_PER_SECOND
    m = np.maximum(snd.mel, snd.mel.max() - 90)
    n = len(m)
    out = []
    hi, lo = m[:, snd.mf > 2200], m[:, (snd.mf > 120) & (snd.mf < 700)]
    w = int(0.3 * fr)
    H = np.sort(hi, 1)[:, -6:].mean(1)
    Lw = lo.max(1)
    roll = lambda y, r: np.lib.stride_tricks.sliding_window_view(np.pad(y, r, mode="edge"), 2 * r + 1)
    P9 = np.percentile(roll(H, w // 2), 90, 1)
    ref = np.median(P9)
    low = (P9 < ref - 14) & (np.percentile(roll(Lw, w // 2), 90, 1) > np.percentile(Lw, 50) - 8)
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            a, b = max(0, i - w // 2), min(n - 1, j + w // 2)
            if (b - a) / fr > 0.4:
                # a filter takes the highs away in an instant and leaves the lows alone; the end of a word takes both
                def edge(c0, sgn):
                    best = 0, c0
                    for c in range(max(8, c0 - w // 2 - 4), min(n - 9, c0 + w // 2 + 5)):
                        dh = sgn * (H[c + 2 : c + 7].mean() - H[c - 6 : c - 1].mean())
                        dl = abs(
                            np.sort(lo[c + 2 : c + 7].mean(0))[-6:].mean()
                            - np.sort(lo[c - 6 : c - 1].mean(0))[-6:].mean()
                        )
                        if dl < 4 and dh > best[0]:
                            best = dh, c
                    return best

                (e0, c0), (e1, c1) = edge(a, -1), edge(b, 1)
                if min(e0, e1) > 9 and e0 + e1 > 26 and c1 - c0 > 0.35 * fr:
                    out.append(
                        dict(
                            t=c0 / fr,
                            what=f"muffled: highs drop about {ref - np.median(P9[i:j]):.0f} dB until {clock(c1 / fr)} while the lows go on (a pause in the voice looks the same; compare with the audio picture)",
                            s=14 + 0.2 * min(40, e0 + e1 - 20),
                        )
                    )
            i = j
        else:
            i += 1
    return out


def hiss(snd):
    """hiss: the quietest moments of the high bands stay up for a while"""
    fr = HOPS_PER_SECOND
    m = np.maximum(snd.mel, snd.mel.max() - 90)
    n = len(m)
    out = []
    r = int(0.12 * fr)
    fl = np.percentile(roll(m[:, snd.mf > 3500].mean(1), r), 15, 1)
    bs = np.median(fl)
    on = fl > bs + 12
    i = 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            hb = m[:, snd.mf > 3500]
            lv = hb.mean(1)
            core = lv[i + 3 : j - 3]
            e_in = max(
                (
                    lv[min(n - 1, c + 4)] - lv[max(0, c - 4)]
                    for c in range(max(4, i - r - 4), min(n - 5, i + 6))
                ),
                default=0,
            )
            e_out = max(
                (
                    lv[max(0, c - 4)] - lv[min(n - 1, c + 4)]
                    for c in range(max(4, j - 6), min(n - 5, j + r + 4))
                ),
                default=0,
            )
            if (
                (j - i) / fr > 0.25
                and len(core) > 8
                and core.std() < 2.2
                and hb[i + 3 : j - 3].mean(0).std() < 9
                and min(e_in, e_out) > 9
            ):
                out.append(
                    dict(
                        t=max(0, i - r * 0.3) / fr,
                        what=f"noise floor up by {np.median(fl[i:j]) - bs:.0f} dB in the highs until {clock(min(n, j + r * 0.3) / fr)}: hiss, or steady noise",
                        s=30 + min(25, np.median(fl[i:j]) - bs - 10) * (0.4 if snd.in_speech(i / fr) else 1),
                    )
                )
            i = j
        else:
            i += 1
    return out


def late_start(snd):
    """the track starts late, or in the middle of a note"""
    x = snd.x
    out = []
    z = np.nonzero(np.abs(x) > 2e-4)[0]
    if (
        len(z)
        and 0.05 < z[0] / SR < 1.5
        and snd.db[int(z[0] / HOP) + 4 : int(z[0] / HOP) + 10].mean() > np.median(snd.db) - 12
    ):
        out.append(
            dict(
                t=0.0,
                what=f"dead silence for the first {z[0] / SR * 1000:.0f} ms, then sound at full level: the whole track may be late by that much",
                s=42,
            )
        )
    return out


def stutters(snd):
    """a short piece plays again and again"""
    x = snd.x
    out = []
    wl, st = int(0.13 * SR), int(0.03 * SR)
    l0, l1 = int(0.06 * SR), int(0.26 * SR)
    hits = []
    for p in range(0, len(x) - wl - l1, st):
        y = x[p : p + wl]
        e = float((y * y).sum())
        if e < 1e-4 * wl:
            continue
        z = x[p : p + wl + l1]
        nf_ = 1 << int(np.ceil(np.log2(len(z) + wl)))
        c = np.fft.irfft(np.fft.rfft(z, nf_) * np.conj(np.fft.rfft(y, nf_)))[:l1]
        cs = np.concatenate([[0], np.cumsum(z.astype(np.float64) ** 2)])
        en = cs[wl : wl + l1] - cs[:l1]
        r = c / np.sqrt(e * np.maximum(en, 1e-9))
        k = l0 + int(r[l0:].argmax())
        q = np.abs(r[l0:]).copy()
        k = l0 + int(np.argmax(r[l0:] > 0.97)) if (r[l0:] > 0.97).any() else k
        k = max(range(k, min(l1, k + 60)), key=lambda z: r[z])  # the shortest repeat, not its double
        for mul in range(1, 6):
            q[max(0, mul * k - l0 - 60) : max(0, mul * k - l0 + 60)] = 0
        side = q.max()
        if r[k] > 0.985 and side < 0.95:
            u, w_ = (
                np.diff(y, 2),
                np.diff(x[p + k : p + k + wl], 2),
            )  # a held chord matches itself too, but not in its finest detail
            if float(u @ w_) / (float(np.sqrt((u @ u) * (w_ @ w_))) + 1e-12) > 0.985:
                hits.append((p / SR, k / SR, float(side), float(10 * np.log10(e / wl))))
    while hits:
        t0, L_ = hits[0][:2]
        g = [h for h in hits if abs(h[1] - L_) < 0.003 and h[0] - t0 < 1.5]
        if len(g) >= 5 and L_ > 0.085:
            out.append(
                dict(
                    t=t0,
                    what=f"stutter: a {L_ * 1000:.0f} ms piece of sound repeats until about {clock(g[-1][0] + 0.13 + L_)}",
                    s=60,
                )
            )
        hits = [h for h in hits if h[0] > g[-1][0] + 0.05]
    return out


def echoes(snd):
    """an echo: the sound matches itself a fixed time later"""
    x = snd.x
    out = []
    W2 = int(0.75 * SR)
    st = int(0.15 * SR)
    E = []
    for p in range(0, len(x) - W2, st):
        f = np.fft.rfft(x[p : p + W2] * np.hanning(W2), 2 * W2)
        mag = np.abs(f)
        sm_ = np.convolve(mag, np.ones(61) / 61, "same") + 1e-6
        c = np.fft.irfft((mag / sm_) ** 2)
        a_, b_ = int(0.1 * SR), int(0.45 * SR)
        q = c[a_:b_]
        k = int(q.argmax())
        E.append((p / SR, (k + a_) / SR, float(q[k] / (q.std() + 1e-9)), float(q[k] / c[0])))
    for t_, l_, z_, a_ in E:
        same = [e for e in E if abs(e[1] - l_) < 0.002 and abs(e[0] - t_) < 1.6 and e[2] > 9]
        if (
            z_ > 14
            and len(same) >= 4
            and all(not o["what"].startswith("echo") or abs(o["t"] - t_) > 1.6 for o in out)
        ):
            out.append(
                dict(
                    t=t_ + 0.1,
                    what=f"echo: the sound repeats itself {l_ * 1000:.0f} ms later, roughly until {clock(same[-1][0] + 0.75)}",
                    s=28 + 2 * min(10, z_ - 9),
                )
            )
    return out


DETECTORS = (
    gain_steps,
    pitch_steps,
    dropouts,
    clicks,
    blocks,
    whistles,
    voice_jumps,
    muffled,
    hiss,
    late_start,
    stutters,
    echoes,
)


def sound_faults(snd):
    """all leads in the sound, strongest first"""
    out = [lead for find in DETECTORS for lead in find(snd)]
    # one step alone is usually music or speech; a step with an equal step back is a treated stretch
    for key in ("whole mix steps", "all tones shift"):
        P = [(o, float(re.search(r"[+-][\d.]+", o["what"])[0])) for o in out if key in o["what"]]
        for o, d in P:
            mate = [
                p
                for p, e in P
                if 0.15 < p["t"] - o["t"] < 3.5 and abs(d + e) <= (1.6 if "mix" in key else 0.4)
            ]
            if mate:
                m_ = min(mate, key=lambda p: p["t"])
                o["what"] += f", and back at {clock(m_['t'])}"
                o["s"] += 25
            elif not any(
                0.15 < o["t"] - p["t"] < 3.5 and abs(d + e) <= (1.6 if "mix" in key else 0.4) for p, e in P
            ):
                o["s"] *= 0.45
    return calm(out)
