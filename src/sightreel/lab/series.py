"""Any number that changes over time: its rhythm, jumps, peaks, and the law it follows, each with how sure it is."""

import numpy as np


def _even(t, y, dt=None):
    dt = dt or float(np.median(np.diff(t)))
    u = np.arange(t[0], t[-1] + dt / 2, dt)
    return u, np.interp(u, t, y), dt


class Series:
    def __init__(self, t, y, unit="", name=""):
        t, y = np.asarray(t, float), np.asarray(y, float)
        ok = np.isfinite(t) & np.isfinite(y)
        self.t, self.y, self.unit, self.name = t[ok], y[ok], unit, name

    def __len__(self):
        return len(self.t)

    def __repr__(self):
        if not len(self):
            return "Series(empty)"
        return (
            f"Series({self.name or 'value'}: {len(self)} values, {self.t[0]:.2f}-{self.t[-1]:.2f}s,"
            f" from {self.y.min():.4g} to {self.y.max():.4g} {self.unit})"
        )

    def between(self, a, b):
        k = (self.t >= a - 1e-3) & (self.t <= b + 1e-3)
        return Series(self.t[k], self.y[k], self.unit, self.name)

    def at(self, t):
        return float(np.interp(t, self.t, self.y)) if np.ndim(t) == 0 else np.interp(t, self.t, self.y)

    def smooth(self, seconds):
        """a running straight-line fit: takes out jitter, keeps slopes"""
        r = seconds / 2
        out = np.empty(len(self.y))
        a, b = np.searchsorted(self.t, self.t - r - 1e-9), np.searchsorted(self.t, self.t + r + 1e-9)
        for i in range(len(out)):
            p, q = self.t[a[i] : b[i]] - self.t[i], self.y[a[i] : b[i]]
            m, v = p.mean(), ((p - p.mean()) ** 2).sum()
            out[i] = q.mean() - (((p - m) * q).sum() / v * m if v > 1e-12 else 0)
        return Series(self.t, out, self.unit, self.name)

    def rate(self, seconds=0.12):
        """how fast it changes, per second"""
        s = self.smooth(max(seconds, 2.5 * np.median(np.diff(self.t))))
        return Series(self.t, np.gradient(s.y, s.t), self.unit + "/s", "rate of " + self.name)

    def noise(self):
        """the jitter from one value to the next, as one standard deviation"""
        d = self.y[2:] - 2 * self.y[1:-1] + self.y[:-2]
        return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6)) if len(d) else 0.0

    def period(self, lo=None, hi=None):
        """dict(seconds, plus_minus, strength 0-1, count of cycles), or None when it does not repeat"""
        u, y, dt = _even(self.t, self.y)
        n = len(y)
        if n < 8:
            return None
        k = np.polyfit(u - u[0], y, 1)
        y = y - np.polyval(k, u - u[0])
        w = max(3, int(n / 2)) | 1
        y = y - np.convolve(np.pad(y, w // 2, mode="edge"), np.ones(w) / w, "valid")[:n]
        if y.std() < 1e-9:
            return None
        r = np.fft.irfft(np.abs(np.fft.rfft(y, 2 * n)) ** 2)[:n] / (n - np.arange(n))
        r /= r[0]
        a, b = int(max(2, (lo or 2 * dt) / dt)), int(min(n * 0.55, (hi or 1e9) / dt))
        top = [
            i for i in range(max(a, 1), min(b, n - 1)) if r[i] >= r[i - 1] and r[i] > r[i + 1] and r[i] > 0.25
        ]
        if not top:
            return None
        best = max(r[i] for i in top)
        i = next(i for i in top if r[i] > 0.85 * best)  # the shortest that explains it, not a multiple
        # the last clear multiple tells the length best
        p = i + 0.5 * (r[i - 1] - r[i + 1]) / (r[i - 1] - 2 * r[i] + r[i + 1] - 1e-12)
        k = 1
        while (k + 1) * p < 0.7 * n:
            c = int(round((k + 1) * p))
            z = np.arange(max(1, c - max(1, i // 4)), min(n - 1, c + max(1, i // 4) + 1))
            if not len(z) or r[z].max() < 0.3:
                break
            j = z[r[z].argmax()]
            if 0 < j < n - 1:
                j = j + 0.5 * (r[j - 1] - r[j + 1]) / (r[j - 1] - 2 * r[j] + r[j + 1] - 1e-12)
            p, k = j / (k + 1), k + 1
        return dict(
            seconds=round(p * dt, 4),
            plus_minus=round(0.5 * dt / k, 4),
            strength=round(float(r[i]), 2),
            cycles=round((self.t[-1] - self.t[0]) / (p * dt), 2),
        )

    def spectrum(self):
        """(Hz, size) of what it does fast: shaking, vibration, flicker"""
        u, y, dt = _even(self.t, self.y)
        y = (y - np.polyval(np.polyfit(u, y, 1), u)) * np.hanning(len(y))
        n = 4 * len(y)
        return np.fft.rfftfreq(n, dt), np.abs(np.fft.rfft(y, n)) * 4 / len(y)

    def peaks(self, least=None, gap=0.0, low=False):
        """[(time, value, how far it stands out)], also low=True for dips. least: how far it must stand out"""
        y = -self.y if low else self.y
        n = len(y)
        if n < 3:
            return []
        least = max(6 * self.noise(), 0.12 * np.ptp(np.percentile(y, [2, 98]))) if least is None else least
        out = []
        for i in range(n):
            if (i and y[i] <= y[i - 1]) or (i < n - 1 and y[i] < y[i + 1]):
                continue
            left = right = y[i]
            j = i
            while j > 0 and y[j - 1] <= y[i]:
                j -= 1
                left = min(left, y[j])
            j = i
            while j < n - 1 and y[j + 1] <= y[i]:
                j += 1
                right = min(right, y[j])
            sides = [q for q, edge in ((left, i == 0), (right, i == n - 1)) if not edge]
            up = y[i] - max(sides) if sides else 0
            if up >= least:
                t = self.t[i]
                if 0 < i < n - 1:
                    a, b, c = y[i - 1 : i + 2]
                    if a - 2 * b + c < 0:
                        t += 0.5 * (a - c) / (a - 2 * b + c) * (self.t[i + 1] - self.t[i - 1]) / 2
                out.append((round(float(t), 4), float(self.y[i]), float(up)))
        keep = []
        for p in sorted(out, key=lambda p: -p[2]):
            if all(abs(p[0] - q[0]) >= gap for q in keep):
                keep.append(p)
        return sorted(keep)

    def dips(self, least=None, gap=0.0):
        return self.peaks(least, gap, low=True)

    def steps(self, least=None, seconds=0.25):
        """[(time, from, to)] where it changes to another level and stays"""
        y, t = self.y, self.t
        if len(y) < 5:
            return []
        n = max(2, int(round(seconds / np.median(np.diff(t)))))
        if len(y) < 2 * n + 1:
            return []
        lv = np.lib.stride_tricks.sliding_window_view(y, n)
        a, b = np.median(lv[:-n], 1), np.median(lv[n:], 1)  # the level just before and just after
        d = b - a
        least = max(6 * self.noise(), 0.2 * np.ptp(np.percentile(y, [2, 98]))) if least is None else least
        out, i = [], 0
        while i < len(d):
            if abs(d[i]) < least:
                i += 1
                continue
            j = i
            while j + 1 < len(d) and abs(d[j + 1]) >= least and d[j + 1] * d[i] > 0:
                j += 1
            k = i + int(np.argmax(np.abs(d[i : j + 1])))
            z = slice(max(0, k), min(len(y), k + 2 * n))
            half = (a[k] + b[k]) / 2
            up = np.nonzero((y[z] > half) == (b[k] > a[k]))[0]
            m = z.start + (int(up[0]) if len(up) else n)
            out.append((round(float(t[min(m, len(t) - 1)]), 4), float(a[k]), float(b[k])))
            i = j + 1
        return out

    def above(self, level, least=0.0):
        """[(from, to)] while it is over the level, for at least so many seconds"""
        on = self.y > level
        out, i = [], 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                if self.t[j] - self.t[i] >= least:
                    out.append((round(float(self.t[i]), 4), round(float(self.t[j]), 4)))
                i = j
            i += 1
        return out

    def fit(self, kind):
        """the law it follows, each number as (value, plus or minus). kind: line, fall (constant acceleration), decay (to a
        rest value), swing (damped oscillation). 'miss' is the typical distance from the law, 'noise' the jitter of the
        data: a miss far above the noise means that this law is wrong"""
        t, y = self.t - self.t[0], self.y
        if kind in ("line", "fall"):
            d = 1 if kind == "line" else 2
            names = [("start", 1, 0), ("speed", 1, 1), ("acceleration", 2, 2)][: d + 1]
            A = np.vander(t, d + 1, increasing=True)
            w = np.ones(len(t))
            for _ in range(12):
                c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
                r = y - A @ c
                s = 1.4826 * np.median(np.abs(r)) + 1e-9
                w = np.sqrt(1 / np.maximum(1, np.abs(r) / (2 * s)))
            rough = self.chunks(r)
            C = np.linalg.inv((A * w[:, None] ** 2).T @ A) * max(r.std(), 1e-12) ** 2 * rough
            return dict(
                {n: (float(c[k] * m), float(np.sqrt(C[k, k]) * m)) for n, m, k in names},
                miss=float(np.sqrt(np.mean((r * w) ** 2))),
                noise=self.noise(),
            )
        from scipy.optimize import curve_fit

        span = max(t[-1], 1e-6)
        if kind == "decay":
            law = lambda t, a, b, k: b + a * np.exp(-t / np.abs(k))
            tries = [(y[0] - y[-1], y[-1], span * q) for q in (0.1, 0.3, 1, 3)]
            names = ["drop", "rest", "seconds"]
        elif kind == "swing":
            p = self.period()
            hz, a = self.spectrum()
            f = 1 / p["seconds"] if p else hz[1:][a[1:].argmax()]
            law = lambda t, a, k, f, q, b: b + a * np.exp(-t * k) * np.cos(2 * np.pi * f * t + q)
            amp = np.ptp(y) / 2
            tries = [(amp, k / span, f, q, y.mean()) for k in (0.1, 1, 3) for q in (0, 1.6, 3.1, 4.7)]
            names = ["size", "fading_per_s", "hz", "phase", "rest"]
        else:
            raise ValueError("line, fall, decay or swing")
        best = None
        for p0 in tries:
            try:
                c, C = curve_fit(law, t, y, p0, maxfev=4000)
            except RuntimeError:
                continue
            m = np.sqrt(np.mean((law(t, *c) - y) ** 2))
            if best is None or m < best[0]:
                best = (m, c, np.sqrt(np.abs(np.diag(C)) * self.chunks(y - law(t, *c))))
        if best is None:
            return None
        return dict(
            {n: (float(a), float(b)) for n, a, b in zip(names, best[1], best[2])},
            miss=float(best[0]),
            noise=self.noise(),
        )

    @staticmethod
    def chunks(r):
        """misses that hang together over time count as fewer independent ones"""
        if len(r) < 6 or r.std() < 1e-12:
            return 1.0
        z = r - r.mean()
        c = 1.0
        for k in range(1, len(z) // 3):
            q = float((z[k:] * z[:-k]).sum() / (z**2).sum())
            if q < 0.1:
                break
            c += 2 * q
        return c


def line_up(a, b, most=None):
    """how much later b runs than a, from two Series that should show the same thing (a cut and a beat, two cameras, a jump
    and its sound): dict(seconds, plus_minus, likeness 0-1, next_best). Trust it only when likeness is well above next_best"""
    dt = min(np.median(np.diff(a.t)), np.median(np.diff(b.t)))
    z = lambda s: (lambda u, y, _: (u, (y - np.median(y)) / (y.std() + 1e-9)))(*_even(s.t, s.y, dt))
    (u, x), (v, y) = z(a), z(b)
    most = most or 0.8 * max(u[-1] - u[0], v[-1] - v[0])
    n = len(x) + len(y)
    c = np.fft.irfft(np.conj(np.fft.rfft(x - x.mean(), n)) * np.fft.rfft(y - y.mean(), n), n)
    p = np.fft.irfft(np.conj(np.fft.rfft((x - x.mean()) ** 2, n)) * np.fft.rfft(np.ones(len(y)), n), n)
    q = np.fft.irfft(np.conj(np.fft.rfft(np.ones(len(x)), n)) * np.fft.rfft((y - y.mean()) ** 2, n), n)
    k = np.arange(n)
    k = np.where(k > n // 2, k - n, k)
    shared = np.minimum(len(x), len(y) - k) - np.maximum(0, -k)
    late = k * dt + (v[0] - u[0])
    r = c / np.sqrt(np.maximum(p * q, 1e-9))
    r[(shared < 0.3 * min(len(x), len(y))) | (np.abs(late) > most)] = -1
    i = int(r.argmax())
    far = np.abs(late - late[i]) > max(5 * dt, 0.15)
    s0, s1, s2 = r[(i - 1) % n], r[i], r[(i + 1) % n]
    f = 0.5 * (s0 - s2) / (s0 - 2 * s1 + s2 - 1e-12) if min(s0, s2) > -1 else 0
    return dict(
        seconds=round(float(late[i] + f * dt), 4),
        plus_minus=round(float(dt / 2), 4),
        likeness=round(float(r[i]), 2),
        next_best=round(float(max(r[far].max(), 0)) if far.any() else 0.0, 2),
    )
