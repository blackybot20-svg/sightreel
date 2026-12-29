"""A made-up hand writes separate letters and lifts the pen between them, so ink and air are known."""

import numpy as np

from sightreel import pen_ink


def hand(seed=0):
    """(times, pen's end, lower spot, true ink): five round letters, seen from above and a little from the side"""
    r = np.random.default_rng(seed)
    x, down = [], []
    at = np.zeros(3)
    for k in range(5):
        a = np.linspace(0.6, 0.6 + 2 * np.pi * 1.1, 34)
        letter = np.c_[7 * k + 2.4 * np.cos(a), 2.6 * np.sin(a), 0 * a]
        hop = np.linspace(0, 1, 9)[1:-1, None]
        up = at + (letter[0] - at) * hop + np.c_[0 * hop, 0 * hop, 4 * np.sin(np.pi * hop)]
        x += [*up, *letter]
        down += [False] * len(up) + [True] * len(letter)
        at = letter[-1]
    tip, t = np.array(x), np.arange(len(x)) / 40
    calm = np.stack([np.convolve(np.pad(c, 20, "edge"), np.ones(41) / 41, "valid") for c in tip.T], 1)
    grip = calm + [45, -40, 60]  # the hand moves on slowly, the pen swings in it
    lean = grip - tip
    end = tip + 140 * lean / np.linalg.norm(lean, axis=1, keepdims=True)
    low = end + 0.4 * (tip - end)
    seen = lambda p: p @ np.array([[6.0, 0.5], [0.8, -5.0], [1.0, -3.0]]) + r.normal(0, 0.05, (len(p), 2))
    return t, seen(end), seen(low), np.array(down)


def test_ink_and_air_are_told_apart():
    t, end, low, down = hand()
    ink, reach, straight = pen_ink.look(t, end, low, 2.5)
    on = pen_ink.tidy(t, ink)
    assert on[down].mean() > 0.85
    assert on[~down].mean() < 0.35
    assert 1.8 < reach < 3.6
    assert np.isfinite(straight).all() and np.linalg.det(straight) > 0


def test_too_short_to_tell():
    t = np.arange(10) / 30
    assert pen_ink.look(t, np.zeros((10, 2)), np.ones((10, 2)), 2) is None


def test_specks_and_gaps_go():
    t = np.arange(12) / 40
    ink = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0], float)
    assert pen_ink.tidy(t, ink).astype(int).tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
