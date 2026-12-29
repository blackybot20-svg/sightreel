"""Loudness, hits, silences, voice pitch, spectrogram and sound faults."""

import math
import os
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .names import RATE, named, scores
from .util import clock, die, font

SR, HOP, NFFT = 22050, 256, 1024
HOPS_PER_SECOND = SR / HOP
NOTES = "C C# D D# E F F# G G# A A# B".split()
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "silero_vad_16k_sequence.onnx")


def load(path, sr=SR, part=None):
    """the sound as mono floats. part = (start, end, length of the file) decodes only that stretch of a long file; the rest
    stays silent, so that every time keeps its place"""
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            *(["-ss", f"{part[0]:.4f}", "-t", f"{part[1] - part[0]:.4f}"] if part else []),
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if p.returncode or not p.stdout:
        die("no readable audio track in this file" + (" at that time" if part else ""))
    x = np.frombuffer(p.stdout, np.float32)
    if not part:
        return x
    a = round(part[0] * sr)
    out = np.zeros(max(round(part[2] * sr), a + len(x)), np.float32)
    out[a : a + len(x)] = x
    return out


def lufs(path):
    e = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    ).stderr.decode(errors="replace")
    tail = e[e.rfind("Summary:") :]
    f = lambda k: (re.search(k + r":\s*(-?[\d.]+|-inf)", tail) or [None, "?"])[1]
    return f("I"), f("LRA"), f("Peak")


def spectrogram(x, first=0, last=None):
    """magnitudes for every hop, or only for hops first to last and zeros elsewhere"""
    x = np.pad(x, NFFT // 2)
    k = 1 + (len(x) - NFFT) // HOP
    win = np.hanning(NFFT).astype(np.float32)
    out = np.zeros((k, NFFT // 2 + 1), np.float32)
    k = min(k, last or k)
    for a in range(first, k, 4000):
        b = min(k, a + 4000)
        ix = np.arange(NFFT)[None] + HOP * np.arange(a, b)[:, None]
        out[a:b] = np.abs(np.fft.rfft(x[ix] * win, axis=1))
    return out


def mel_bank(n=80, lo=40, hi=10000):
    m = lambda f: 2595 * np.log10(1 + f / 700)
    e = 700 * (10 ** (np.linspace(m(lo), m(hi), n + 2) / 2595) - 1)
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    M = np.array(
        [
            np.clip(
                np.minimum((f - e[i]) / (e[i + 1] - e[i]), (e[i + 2] - f) / (e[i + 2] - e[i + 1])), 0, None
            )
            for i in range(n)
        ],
        np.float32,
    )
    return M / np.maximum(M.sum(1, keepdims=True), 1e-6), e[1:-1]


def rms_db(x, sr=SR, hop=HOP, win=1024):
    c = np.concatenate([[0], np.cumsum(x.astype(np.float64) ** 2)])
    k = 1 + len(x) // hop
    a = np.clip(np.arange(k) * hop - win // 2, 0, len(x))
    b = np.clip(a + win, 0, len(x))
    return 10 * np.log10((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-10)


def speech_spans(path, part=None):
    """speech spans from the bundled Silero model; None when onnxruntime is missing. part as in load"""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    x = load(path, 16000, part)
    t0 = 0.0
    if part:
        t0 = int(part[0] * 16000) / 16000
        x = x[int(part[0] * 16000) : round(part[1] * 16000)]
    n = math.ceil(len(x) / 512)
    p = np.pad(x, (64, n * 512 - len(x)))
    fr = np.lib.stride_tricks.sliding_window_view(p, 576)[::512][:n].astype(np.float32)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1  # small nets: more threads only wait for each other on a busy machine
    o.log_severity_level = 3
    s = ort.InferenceSession(MODEL, o, providers=["CPUExecutionProvider"])
    z = np.zeros((1, 1, 128), np.float32)
    pr = s.run(None, {"input": fr, "h": z, "c": z})[0].ravel()
    out, on, st = [], False, 0
    for i, q in enumerate(pr):
        t = i * 0.032
        if not on and q > 0.5:
            on, st, last = True, t, t
        elif on:
            if q > 0.35:
                last = t
            elif t - last > 0.22:
                out.append([st, last + 0.032])
                on = False
    if on:
        out.append([st, last + 0.032])
    return [[max(0, t0 + a - 0.04), t0 + b + 0.04] for a, b in out if b - a > 0.1]


def pitch(x, spans):
    """f0 every 10 ms inside the spans, by autocorrelation. nan = unvoiced"""
    hop = 0.01
    n = int(len(x) / SR / hop) + 1
    f0 = np.full(n, np.nan)
    w = int(0.045 * SR)
    win = np.hanning(w)
    lo, hi = int(SR / 420), int(SR / 75)
    ww = np.fft.irfft(np.abs(np.fft.rfft(win, 2 * w)) ** 2)[: hi + 2]
    for a, b in spans:
        for k in range(int(a / hop), min(n, int(b / hop))):
            s = int(k * hop * SR) - w // 2
            if s < 0 or s + w > len(x):
                continue
            y = x[s : s + w]
            y = (y - y.mean()) * win
            r = np.fft.irfft(np.abs(np.fft.rfft(y, 2 * w)) ** 2)[: hi + 2]
            if r[0] < 1e-3:
                continue
            r = r / r[0] / (ww / ww[0])
            m = r[lo:hi]
            pk = m.max()
            if pk < 0.55:
                continue
            c = np.nonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > 0.88 * pk))[0]
            if len(c):
                f0[k] = SR / (c[0] + 1 + lo)
    return f0


def note(f):
    k = int(round(69 + 12 * math.log2(f / 440)))
    return f"{NOTES[k % 12]}{k // 12 - 1}"


def apart(db, p, q):
    """cut p..q where the loudness falls 25 dB between two peaks at least 0.4 s apart: two sounds, not one"""
    y, w = db[p:q], int(0.4 * HOPS_PER_SECOND)
    if len(y) < w:
        return [[p, q]]
    before, after = np.maximum.accumulate(y), np.maximum.accumulate(y[::-1])[::-1]
    k = int((np.minimum(before, after) - y).argmax())
    far = (k + int(y[k:].argmax())) - int(y[: k + 1].argmax()) >= w
    if min(before[k], after[k]) - y[k] < 25 or not far:
        return [[p, q]]
    top = k + int(y[k:].argmax())
    k += int(np.flatnonzero(y[k : top + 1] <= y[k] + 4)[-1])  # just before the second one starts
    return apart(db, p, p + k) + apart(db, p + k, q)


class Sound:
    def __init__(self, path, part=None):
        """part = (start, end, length of the file): only that stretch of a long file is looked at"""
        self.path, self.part = path, part
        self.x = load(path, SR, part)
        self.dur = len(self.x) / SR
        lo, hi = (int(q * HOPS_PER_SECOND) for q in part[:2]) if part else (0, None)
        self.M, self.mf = mel_bank()
        self.S = spectrogram(self.x, lo, hi)
        self.mel = np.full((len(self.S), len(self.mf)), -80, np.float32)
        self.mel[lo:hi] = 20 * np.log10(self.S[lo:hi] @ self.M.T + 1e-4)
        self.db = rms_db(self.x)
        self.usual = float(np.percentile(self.db[lo:hi], 95))
        self.speech = speech_spans(path, part)
        self.onsets = self._onsets()

    def like(self, a, b, top=12, low=0.3):
        """[(name, best score, spans)] of what is heard between a and b. None without onnxruntime"""
        i = max(0, a - 1)
        sc, labels = scores(load(self.path, RATE, self.part)[int(i * RATE) : int((b + 1) * RATE)])
        if sc is None:
            return None
        return [
            (n, p, [(c + i, d + i) for c, d in sp]) for n, p, sp in named(sc, labels, a - i, b - i, top, low)
        ]

    def events(self, a, b, most=24):
        """stretches of sound that stand out: from the quiet within 8 s, and shorter ones on top of long ones"""
        smooth = lambda y: np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, "valid")
        f, db, rows = np.fft.rfftfreq(NFFT, 1 / SR), smooth(self.db), []
        for lo, hi in zip((80, 300, 1000, 3000), (300, 1000, 3000, 10000)):
            q = self.S[:, (f >= lo) & (f < hi)]  # band by band: a low hum must not hide a faint click
            rows.append(smooth(10 * np.log10(np.einsum("ij,ij->i", q, q) / NFFT**2 * 5.3 + 1e-10)))
        rows = [r[: len(db)] for r in [db, *rows]]
        out = []
        for reach in (8, 1.5):
            for s, e, top, up in self._above(rows, reach):
                s, e = max(a, s), min(b, e)
                if e - s < 0.04:
                    continue
                over = [o for o in out if o["a"] < e and o["b"] > s]
                if not over:
                    out.append(dict(a=s, b=e, db=top, up=up))
                elif all(o["b"] - o["a"] > max(2.5, 1.7 * (e - s)) for o in over) and self._rises(
                    db, s, e, over[0]
                ):
                    out.append(dict(a=s, b=e, db=top, up=up))
        best = sorted(out, key=lambda o: -(o["up"] + 4 * min(2.0, o["b"] - o["a"])))[:most]
        return sorted(best, key=lambda o: o["a"])

    def _rises(self, db, s, e, o):
        """is s..e a sound of its own inside the longer sound o, not just the start or the end of it"""
        k = lambda t: int(t * HOPS_PER_SECOND)
        before = db[max(k(o["a"]), k(s - 0.6)) : k(s - 0.05)]
        return s - o["a"] > 0.3 and len(before) > 8 and db[k(s) : k(e) + 1].max() > np.median(before) + 9

    def _above(self, rows, reach):
        """[(start, end, loudest dB, dB over the quiet)] where the loudness of all or of one band rises clearly
        over its quiet within reach seconds, until it is back"""
        r, over, up, clear = int(reach * HOPS_PER_SECOND), 0, 0, False
        for k, y in enumerate(rows):
            low = np.pad(y, r, mode="reflect" if len(y) > 1 else "edge")
            calm = np.percentile(np.lib.stride_tricks.sliding_window_view(low, 2 * r + 1)[::8, ::4], 15, 1)
            calm = np.maximum(np.pad(calm.repeat(8), (0, 8), mode="edge")[: len(y)], -75 if k == 0 else -82)
            up = np.maximum(up, y - calm)
            w = int(0.6 * HOPS_PER_SECOND)  # right beside a loud sound, what is 42 dB weaker is its tail
            loud = np.lib.stride_tricks.sliding_window_view(np.pad(y, w, mode="edge"), 2 * w + 1).max(1)
            calm = np.maximum(calm, loud - 42)
            clear |= y - calm > (7 if k == 0 else 10)  # one band alone wavers more
            over = np.maximum(over, y - calm - (0 if k == 0 else 1.5))
        t = np.flatnonzero(np.diff(np.concatenate([[0], (over > 5.5).view(np.int8), [0]])))
        sp, sure = [], np.cumsum(np.concatenate([[0], clear]))
        for p, q in zip(t[::2], t[1::2]):
            if sure[q] == sure[p]:  # never clearly over the quiet
                continue
            if sp and (p - sp[-1][1]) / HOPS_PER_SECOND < 0.22:
                sp[-1][1] = q
            else:
                sp.append([p, q])
        sp = [z for p, q in sp for z in apart(rows[0], p, q)]
        return [
            (p / HOPS_PER_SECOND, q / HOPS_PER_SECOND, float(self.db[p:q].max()), float(up[p:q].max()))
            for p, q in sp
        ]

    def in_speech(self, t):
        return any(a - 0.03 <= t <= b for a, b in self.speech or [])

    def _onsets(self):
        m = np.maximum(self.mel, self.mel.max() - 75)
        lag = 2
        d = np.zeros_like(m)
        d[lag:] = np.maximum(0, m[lag:] - m[:-lag])
        bands = {
            "all": d.mean(1),
            "low": d[:, self.mf < 160].mean(1) * 0.55,
            "high": d[:, self.mf > 5000].mean(1) * 0.6,
        }
        fx = np.max(list(bands.values()), 0)
        r = int(0.35 * SR / HOP)
        p = np.pad(fx, r, mode="edge")
        W = np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1)
        thr = np.median(W, 1) + 1.0 * W.std(1) + 1.6
        out, g = [], int(0.05 * SR / HOP)
        f = np.fft.rfftfreq(NFFT, 1 / SR)
        for i in range(1, len(fx) - 1):
            if fx[i] < thr[i] or fx[i] < fx[max(0, i - g) : i + g + 1].max():
                continue
            post = (self.S[i : i + 6] ** 2).mean(0)
            pre = (self.S[max(0, i - 8) : max(1, i - 2)] ** 2).mean(0)
            new = np.maximum(post - pre, 0)
            tot = new.sum() + 1e-9
            low, high = new[f < 160].sum() / tot, new[f > 4000].sum() / tot
            pk = f[new.argmax()]
            near = new[np.abs(f - pk) < 45].sum() / tot
            if (
                i + 5 < len(self.db)
                and self.db[i + 3 : i + 10].mean() < self.db[max(0, i - 9) : max(1, i - 2)].mean() - 5
            ):
                continue  # the hard end of a sound, not a hit
            j = i
            top = self.db[i : i + 10].max()
            while j < len(self.db) - 1 and self.db[j] > top - 12:
                j += 1
            jump = top - self.db[max(0, i - 8) : max(1, i - 1)].mean()
            kind = (
                "low thud"
                if low > 0.55
                else (
                    "tone " + note(pk)
                    if near > 0.5 and pk > 160
                    else "bright hiss/click"
                    if high > 0.5
                    else "mid hit"
                )
            )
            c0 = max(0, i * HOP - 600)
            w_ = np.abs(self.x[c0 : i * HOP + 500])
            en = np.convolve(w_, np.ones(48) / 48, "valid")
            up = en[96:] - en[:-96]
            tt = (
                (c0 + int(up.argmax()) + 72) / SR if len(up) > 200 and up.max() > 1e-4 else i * HOP / SR
            )  # to about 3 ms
            out.append(
                dict(
                    t=float(tt),
                    hz=float(pk),
                    s=float(fx[i]),
                    jump=float(jump),
                    top=float(top),
                    kind=kind,
                    dur=(j - i) * HOP / SR,
                    speech=self.in_speech(i * HOP / SR),
                    low=float(low),
                )
            )
        return out

    def silences(self, a, b, mind=0.12):
        thr = max(-60, min(-42, self.usual - 32))
        q = self.db < thr
        out, k, n = [], int(a * SR / HOP), min(len(q), int(b * SR / HOP))
        while k < n:
            if q[k]:
                s = k
                while k < n and q[k]:
                    k += 1
                if (k - s) * HOP / SR >= mind:
                    out.append((s * HOP / SR, k * HOP / SR))
            else:
                k += 1
        return out, thr

    def tempo(self, a, b):
        """(bpm, strength 0-1) of the strongest regular pulse, or None"""
        if b - a < 4:
            return None
        m = np.maximum(self.mel, self.mel.max() - 70)[int(a * SR / HOP) : int(b * SR / HOP)]
        fx = np.maximum(0, m[1:] - m[:-1]).mean(1)
        fx = fx - np.convolve(fx, np.ones(43) / 43, "same")
        fx = np.maximum(fx, 0)
        fx -= fx.mean()
        n = len(fx)
        r = np.fft.irfft(np.abs(np.fft.rfft(fx, 2 * n)) ** 2)[:n] / (n - np.arange(n))
        r /= r[0] + 1e-9
        L = np.arange(int(60 / 200 * SR / HOP), min(n // 2, int(60 / 50 * SR / HOP)))
        if len(L) < 5:
            return None
        k = L[np.argmax(r[L])]
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        kk = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9)
        return 60 * SR / HOP / kk, float(r[k])

    def picture(self, a, b, w=1400, h=392, marks=()):
        """loudness, spectrogram and voice pitch on one time axis"""
        im = Image.new("RGB", (w, h), (16, 16, 20))
        d = ImageDraw.Draw(im)
        f = font(13)
        L = 58
        pw = w - L - 6
        X = lambda t: L + (t - a) / (b - a) * pw
        y0, y1 = 22, 22 + int((h - 40) * 0.27)
        s0, s1 = y1 + 8, h - 18
        c = np.linspace(a, b, pw) * SR / HOP
        i0 = np.clip(c.astype(int), 0, len(self.db) - 1)
        step = max(1, int(math.ceil((b - a) * SR / HOP / pw)))
        for s, e in self.speech or []:
            if e > a and s < b:
                d.rectangle((X(max(a, s)), y0, X(min(b, e)), y1), fill=(24, 58, 44))
        for k in range(pw):
            v = self.db[i0[k] : i0[k] + step].max()
            y = y1 - np.clip((v + 60) / 60, 0, 1) * (y1 - y0)
            d.line((L + k, y1, L + k, y), fill=(120, 190, 255))
        for v in (0, -20, -40):
            y = y1 - (v + 60) / 60 * (y1 - y0)
            d.line((L, y, w - 6, y), fill=(60, 60, 70))
            d.text((L - 4, y), f"{v}dB", font=f, fill=(170, 170, 180), anchor="rm")
        m = (
            np.stack([self.mel[min(i, len(self.mel) - 1) : i + step].max(0) for i in i0])
            if step > 1
            else self.mel[np.clip(i0, 0, len(self.mel) - 1)]
        )
        z = np.clip((m - (self.mel.max() - 75)) / 75, 0, 1).T[::-1]
        col = np.stack(
            [
                np.clip(z * 2.2 - 0.35, 0, 1),
                np.clip(z * 2.4 - 1.1, 0, 1),
                np.clip(
                    0.25 * (z > 0.05)
                    + np.where(z < 0.5, z * 1.3, 1.3 - z * 1.3)
                    + np.clip(z * 4 - 3.2, 0, 1),
                    0,
                    1,
                ),
            ],
            -1,
        )
        im.paste(Image.fromarray((col * 255).astype(np.uint8)).resize((pw, s1 - s0), Image.BILINEAR), (L, s0))
        Y = lambda hz: s1 - np.interp(hz, self.mf, np.arange(len(self.mf))) / (len(self.mf) - 1) * (s1 - s0)
        for hz, t in ((100, "100Hz"), (400, "400"), (1000, "1k"), (3000, "3k"), (8000, "8k")):
            d.line((L - 3, Y(hz), L, Y(hz)), fill=(170, 170, 180))
            d.text((L - 5, Y(hz)), t, font=f, fill=(170, 170, 180), anchor="rm")
        sp = [(max(a, s), min(b, e)) for s, e in self.speech or [] if e > a and s < b]
        if sp and b - a <= 60:
            p = pitch(self.x, sp)
            for k in np.nonzero(~np.isnan(p))[0]:
                if a <= k * 0.01 < b:
                    x, y = X(k * 0.01), Y(p[k])
                    d.rectangle((x, y - 1, x + 1, y + 1), fill=(90, 255, 190))
        big = sorted(
            [o for o in self.onsets if a <= o["t"] < b and not (o["speech"] and o["low"] < 0.55)],
            key=lambda o: -o["s"],
        )[:25]
        for o in big:
            x = X(o["t"])
            d.polygon([(x - 5, y0 - 1), (x + 5, y0 - 1), (x, y0 + 8)], fill=(255, 170, 60))
        for t in marks:
            if a <= t < b:
                d.line((X(t), y0, X(t), s1), fill=(255, 80, 200))
        st = next(s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 300, 1e9) if (b - a) / s <= pw / 62)
        t = math.ceil(a / st - 1e-9) * st
        while t < b:
            x = X(t)
            d.line((x, 16, x, 21), fill=(255, 225, 90))
            d.text(
                (x, 8),
                f"{t:.2f}".rstrip("0").rstrip(".") if t < 60 else clock(t)[: -4 if st >= 1 else -2],
                font=f,
                fill=(255, 225, 90),
                anchor="mm",
            )
            t += st
        d.text(
            (L, h - 8),
            "top: loudness, green = speech, orange = hit | bottom: spectrogram, mint dots = voice pitch"
            + (" | pink = cut" if len(marks) else ""),
            font=font(11),
            fill=(150, 150, 160),
            anchor="lm",
        )
        return im
