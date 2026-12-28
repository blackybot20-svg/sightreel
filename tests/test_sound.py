import numpy as np
import pytest

from sightreel.audio import Sound
from sightreel.sound_faults import sound_faults

SR = 44100


def test_hits_are_timed_and_typed(wav):
    t = np.arange(SR * 6) / SR
    x = 1e-4 * np.random.default_rng(0).standard_normal(len(t))
    for at, hz in ((1, 60), (2, 880), (3, None), (4, 440)):
        q = np.arange(SR // 4) / SR
        s = np.sin(2 * np.pi * hz * q) if hz else np.random.default_rng(1).standard_normal(len(q)) * 0.3
        x[at * SR : at * SR + len(q)] += 0.5 * s * np.exp(-q * 14)
    big = sorted(Sound(wav(x)).onsets, key=lambda o: -o["s"])[:4]
    big.sort(key=lambda o: o["t"])
    assert [o["t"] for o in big] == pytest.approx([1, 2, 3, 4], abs=0.025)
    assert [big[i]["kind"] for i in (0, 1, 3)] == ["low thud", "tone A5", "tone A4"]


def test_stutter(wav):
    x = np.random.default_rng(5).standard_normal(SR * 5) * 0.15
    x *= np.repeat(np.random.default_rng(6).random(100), SR // 20)
    piece = int(0.12 * SR)
    x[2 * SR : 2 * SR + 5 * piece] = np.tile(x[2 * SR : 2 * SR + piece], 5)
    (lead,) = [o for o in sound_faults(Sound(wav(x))) if "stutter" in o["what"]]
    assert "120 ms" in lead["what"]
    assert lead["t"] == pytest.approx(2, abs=0.06)
