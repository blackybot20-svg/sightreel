"""Loudness, hits, silences, voice pitch, spectrogram and sound faults."""

import math
import os
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .util import clock, die, font

SR, HOP, NFFT = 22050, 256, 1024
HOPS_PER_SECOND = SR / HOP
NOTES = "C C# D D# E F F# G G# A A# B".split()
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "silero_vad_16k_sequence.onnx")


def load(path, sr=SR):
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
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
        die("no readable audio track in this file")
    return np.frombuffer(p.stdout, np.float32)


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


def spectrogram(x):
    x = np.pad(x, NFFT // 2)
    k = 1 + (len(x) - NFFT) // HOP
    win = np.hanning(NFFT).astype(np.float32)
    out = np.empty((k, NFFT // 2 + 1), np.float32)
    for a in range(0, k, 4000):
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


def speech_spans(path):
    """speech spans from the bundled Silero model; None when onnxruntime is missing"""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    x = load(path, 16000)
    n = math.ceil(len(x) / 512)
    p = np.pad(x, (64, n * 512 - len(x)))
    fr = np.lib.stride_tricks.sliding_window_view(p, 576)[::512][:n].astype(np.float32)
    o = ort.SessionOptions()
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
    return [[max(0, a - 0.04), b + 0.04] for a, b in out if b - a > 0.1]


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


class Sound:
    def __init__(self, path):
        self.path = path
        self.x = load(path)
        self.dur = len(self.x) / SR
        self.S = spectrogram(self.x)
        self.M, self.mf = mel_bank()
        self.mel = 20 * np.log10(self.S @ self.M.T + 1e-4)
        self.db = rms_db(self.x)
        self.speech = speech_spans(path)
        self.onsets = self._onsets()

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
        E = self.S**2
        f = np.fft.rfftfreq(NFFT, 1 / SR)
        for i in range(1, len(fx) - 1):
            if fx[i] < thr[i] or fx[i] < fx[max(0, i - g) : i + g + 1].max():
                continue
            post, pre = E[i : i + 6].mean(0), E[max(0, i - 8) : max(1, i - 2)].mean(0)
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
                    kind=kind,
                    dur=(j - i) * HOP / SR,
                    speech=self.in_speech(i * HOP / SR),
                    low=float(low),
                )
            )
        return out

    def silences(self, a, b, mind=0.12):
        ref = np.percentile(self.db, 95)
        thr = max(-60, min(-42, ref - 32))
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
                f"{t:.2f}".rstrip("0").rstrip(".") if t < 60 else clock(t)[:-4],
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
