"""One thing over time: where it is, how big, how it is turned, and the usual questions about it."""

import numpy as np

from .series import Series


class Track:
    """x, y = its middle, y counts down. unit "px" is pixels of the source with the camera's own movement taken out, unless
    raw. sure: 0-1 for each moment; 0 = not seen, the place is only a guess"""

    def __init__(self, id, t, x, y, w=None, h=None, deg=None, sure=None, unit="px", film=None, box=None):
        n = len(t)
        self.id, self.unit, self.film = id, unit, film
        self.t, self.x, self.y = (np.asarray(q, float) for q in (t, x, y))
        self.w = np.asarray(w, float) if w is not None else np.full(n, np.nan)
        self.h = np.asarray(h, float) if h is not None else np.full(n, np.nan)
        self.deg = np.asarray(deg, float) if deg is not None else np.full(n, np.nan)
        self.sure = np.asarray(sure, float) if sure is not None else np.ones(n)
        self.box = box  # (n, 4) x, y, w, h as they stand in the source picture, for drawing and cropping

    def __len__(self):
        return len(self.t)

    def __repr__(self):
        far = np.hypot(np.ptp(self.x), np.ptp(self.y))
        return (
            f"Track({self.id}: {self.t[0]:.2f}-{self.t[-1]:.2f}s, about {np.nanmedian(self.w):.0f}x{np.nanmedian(self.h):.0f}"
            f" {self.unit}, from ({self.x[0]:.0f}, {self.y[0]:.0f}) to ({self.x[-1]:.0f}, {self.y[-1]:.0f}),"
            f" reaches over {far:.0f}, top speed {self.speed().y.max() if len(self) > 3 else 0:.0f}/s, seen {np.mean(self.sure > 0):.0%})"
        )

    def between(self, a, b):
        k = (self.t >= a - 1e-3) & (self.t <= b + 1e-3)
        g = lambda q: q[k]
        return Track(
            self.id,
            *map(g, (self.t, self.x, self.y, self.w, self.h, self.deg, self.sure)),
            self.unit,
            self.film,
            None if self.box is None else self.box[k],
        )

    def series(self, what):
        """x, y, w, h, deg, area, speed, or a function of the track"""
        if what == "speed":
            return self.speed()
        y = what(self) if callable(what) else self.w * self.h if what == "area" else getattr(self, what)
        return Series(
            self.t, y, "deg" if what == "deg" else self.unit, str(what) if not callable(what) else ""
        )

    def speed(self, seconds=0.12):
        a, b = (Series(self.t, q).rate(seconds).y for q in (self.x, self.y))
        return Series(self.t, np.hypot(a, b), self.unit + "/s", "speed")

    def length(self):
        """the way it went, jitter left out"""
        a, b = (Series(self.t, q).smooth(0.15).y for q in (self.x, self.y))
        return float(np.hypot(np.diff(a), np.diff(b)).sum())

    def stops(self, slow=None, least=0.2):
        """[(from, to)] while it rests"""
        s = self.speed()
        slow = slow or max(0.06 * np.percentile(s.y, 95), 4 * Series(self.t, self.x).noise() / 0.12)
        return Series(s.t, -s.y).above(-slow, least)

    def turns(self, seconds=0.12):
        """[(time, degrees)] where its way bends sharply: bounces, hits, corners"""
        a, b = (Series(self.t, q).rate(seconds).y for q in (self.x, self.y))
        n = max(1, int(round(seconds / np.median(np.diff(self.t)))))
        out = []
        for i in range(n, len(a) - n):
            p, q = np.array([a[i - n], b[i - n]]), np.array([a[i + n], b[i + n]])
            if min(np.hypot(*p), np.hypot(*q)) < 0.1 * np.percentile(np.hypot(a, b), 95) + 1e-9:
                continue
            out.append((float(self.t[i]), np.degrees(np.arctan2(p[0] * q[1] - p[1] * q[0], p @ q))))
        s = Series([o[0] for o in out], [abs(o[1]) for o in out]) if out else None
        return (
            [(t, float(dict(out)[min(dict(out), key=lambda k: abs(k - t))])) for t, _, _ in s.peaks(25, 0.15)]
            if s and len(s) > 2
            else []
        )

    def crosses(self, a, b):
        """[(time, +1 or -1)] when its middle passes the line from point a to point b. +1: from the left of a->b to the right
        as you see it in the picture"""
        a, d = np.array(a, float), np.array(b, float) - a
        side = d[0] * (self.y - a[1]) - d[1] * (self.x - a[0])
        along = ((self.x - a[0]) * d[0] + (self.y - a[1]) * d[1]) / (d @ d)
        out = []
        for i in np.nonzero(side[:-1] * side[1:] < 0)[0]:
            f = side[i] / (side[i] - side[i + 1])
            if 0 <= along[i] + f * (along[i + 1] - along[i]) <= 1:
                out.append(
                    (round(float(self.t[i] + f * (self.t[i + 1] - self.t[i])), 4), int(np.sign(side[i + 1])))
                )
        return out

    def apart(self, other):
        """the distance between the two middles over time"""
        a, b = max(self.t[0], other.t[0]), min(self.t[-1], other.t[-1])
        t = self.t[(self.t >= a) & (self.t <= b)]
        at = lambda k: (np.interp(t, k.t, k.x), np.interp(t, k.t, k.y))
        (x, y), (u, v) = at(self), at(other)
        return Series(t, np.hypot(x - u, y - v), self.unit, f"{self.id} to {other.id}")

    def on(self, plane, foot=False):
        """the same track in real sizes on a flat surface. foot: use the lowest point of the box, where it stands"""
        if self.box is None:
            raise ValueError("this track has no boxes in the picture")
        x, y = self.box[:, 0] + self.box[:, 2] / 2, self.box[:, 1] + self.box[:, 3] * (1 if foot else 0.5)
        X = plane.real(np.c_[x, y], self.t)
        return Track(
            self.id, self.t, X[:, 0], X[:, 1], None, None, None, self.sure, plane.unit, self.film, self.box
        )

    def scaled(self, per_px, unit):
        """real sizes when it moves across the view at one distance: per_px = real size / its size in pixels"""
        k = per_px
        return Track(
            self.id,
            self.t,
            self.x * k,
            self.y * k,
            self.w * k,
            self.h * k,
            self.deg,
            self.sure,
            unit,
            self.film,
            self.box,
        )
