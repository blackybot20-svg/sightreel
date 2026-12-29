import numpy as np
import pytest

from sightreel.audio import Sound
from sightreel.heard import alike, heard, rhythm
from sightreel.names import known
from sightreel.sound_faults import sound_faults
from sightreel.sound_words import WORDS, match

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


def hits(times, hz=(2300,), long=6.0, noise=1e-3, loud=0.3):
    """clicks with a short ring at the given times over faint noise"""
    r = np.random.default_rng(3)
    x = noise * r.standard_normal(int(long * SR))
    q = np.arange(SR // 8) / SR
    for i, t in enumerate(times):
        s = np.sin(2 * np.pi * hz[i % len(hz)] * q) * np.exp(-q * 60)
        x[int(t * SR) : int(t * SR) + len(q)] += loud * s
    return x


def test_counts_even_faint_and_fast_hits(wav):
    for gap, n, loud in ((0.11, 12, 0.3), (0.5, 8, 0.012)):
        t = 1 + gap * np.arange(n)
        (g,) = alike(Sound(wav(hits(t, loud=loud))), 0, 9)
        assert g == pytest.approx(list(t), abs=0.02)
        assert rhythm(g).startswith("evenly spaced")
    assert "1 left out" in rhythm([1, 1.3, 1.6, 2.2, 2.5, 2.8])
    assert rhythm([1, 1.3, 2.05, 2.2, 3]).startswith("uneven")


def test_long_sound_is_one_piece_with_exact_ends(wav):
    r = np.random.default_rng(4)
    x = 1e-3 * r.standard_normal(12 * SR)
    x[3 * SR : 8 * SR] += 0.05 * r.standard_normal(5 * SR)
    (o,) = heard(Sound(wav(x)), 0, 12)
    assert (o["start"], o["stop"]) == pytest.approx((3, 8), abs=0.05)
    assert "noise" in o["family"]


def test_faint_click_under_a_hum(wav):
    t = np.arange(SR * 5) / SR
    x = hits([3], hz=(3000,), long=5, noise=1e-5, loud=0.004) + 0.02 * np.sin(2 * np.pi * 60 * t)
    ev = [o for o in heard(Sound(wav(x)), 0, 5) if abs(o["start"] - 3) < 0.05]
    assert len(ev) == 1
    assert ev[0]["peaks"][0][0] == pytest.approx(3000, abs=25)


def test_spans_never_run_backwards(wav):
    x = hits([1, 1.2, 3.5, 3.9], long=5)
    S = Sound(wav(x))
    for a, b in ((0.9, 1.1), (3.4, 3.6), (3.45, 5)):
        assert all(o["stop"] > o["start"] for o in heard(S, a, b))
        assert all(a <= p < q <= b for _, _, sp in S.like(a, b, low=0.01) or [] for p, q in sp)


def test_words_find_names():
    names = known()
    got = lambda t: [names[i] for i in match(t, names)]
    assert got("hands clapping")[:2] == ["Finger snapping", "Clapping"]
    assert "Shatter" in got("glass breaking")
    assert "Pour" in got("pouring water") and "Rain" not in got("pouring water")
    assert got("bang=Door+Slam") == ["Door", "Slam"]
    assert got("xyzzy") == []
    for key, val in WORDS.items():
        assert not set(val.split(";")) - set(names), key
