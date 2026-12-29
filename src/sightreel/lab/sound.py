"""The sound track as numbers that line up with the picture."""

import functools

import numpy as np

from ..audio import HOPS_PER_SECOND, Sound
from .series import Series


class Ear(Sound):
    def __init__(self, v):
        super().__init__(v.path)

    @functools.cached_property
    def loud(self):
        return Series(np.arange(len(self.db)) / HOPS_PER_SECOND, self.db, "dB", "loudness")

    @property
    def hits(self):
        """times of sudden sounds, the clear ones"""
        return [round(o["t"], 3) for o in self.onsets]

    @functools.cached_property
    def attack(self):
        """how suddenly it gets louder, over all pitches: this is what a cut, a hit or a beat lines up with"""
        m = np.maximum(self.mel, self.mel.max() - 70)
        return Series(
            np.arange(1, len(m)) / HOPS_PER_SECOND, np.maximum(0, m[1:] - m[:-1]).mean(1), "", "attack"
        )

    def band(self, lo, hi):
        """loudness between two pitches in Hz"""
        from ..audio import NFFT, SR

        f = np.fft.rfftfreq(NFFT, 1 / SR)
        q = self.S[:, (f >= lo) & (f < hi)]
        return Series(
            np.arange(len(q)) / HOPS_PER_SECOND, 10 * np.log10((q**2).sum(1) + 1e-9), "dB", f"{lo}-{hi} Hz"
        )

    def samples(self, a, b):
        """(waveform, samples per second) for your own measuring"""
        from ..audio import SR

        return self.x[int(a * SR) : int(b * SR)], SR

    def heard(self, a=0.0, b=None, top=8):
        """[(name, score, [(from, to)])]"""
        got = self.like(a, b or self.dur, top) or []
        return [
            (n, round(float(p), 2), [(round(float(c), 2), round(float(d), 2)) for c, d in sp])
            for n, p, sp in got
        ]

    def beat(self, a=0.0, b=None):
        """(beats a minute, strength 0-1) of the strongest steady pulse, or None"""
        got = self.tempo(a, b or self.dur)
        return got and (round(float(got[0]), 2), round(float(got[1]), 2))
