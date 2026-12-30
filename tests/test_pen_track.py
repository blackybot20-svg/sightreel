"""following a whole pen, and turning the path of its tip level"""

import math

import numpy as np
import pytest

from sightreel import pen_track
from sightreel.pen_path import RATE, even, on_a_line, reach_seen, upright


def line(n=240, wide=4.0):
    """loops that move on to the right, like joined-up writing"""
    t = np.linspace(0, 1, n)
    return np.stack([wide * 10 * t + 0.6 * np.sin(2 * np.pi * 9 * t + 1), 1.2 * np.cos(2 * np.pi * 9 * t)], 1)


@pytest.mark.parametrize("deg, squash", [(0, 1), (35, 0.6), (140, 0.4), (-100, 0.8)])
def test_upright_undoes_any_camera_angle(deg, squash):
    p = line()
    a = math.radians(deg)
    cam = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.diag([1, squash])
    seen = p @ cam.T
    want, got = (q @ upright(q).T for q in (p, seen))
    want, got = want - want.mean(0), got - got.mean(0)
    assert (np.abs(want - got).max(0) < 0.02 * np.ptp(want, axis=0)).all()


def test_on_a_line_takes_the_climb_out():
    p = line()
    t = np.arange(len(p)) / 60
    q = on_a_line(p + np.c_[np.zeros(len(p)), 0.4 * p[:, 0]], t)
    assert abs(np.polyfit(q[:, 0], q[:, 1], 1)[0]) < 0.05


def test_even_handles_any_frame_rate():
    t = np.sort(np.random.default_rng(1).uniform(0, 3, 90))
    x = even(t, np.stack([t, 2 * t], 1))
    assert np.allclose(np.diff(x[:, 0]), 1 / RATE)


def drawn(i, plain=False):
    """a bright stick on a dark table, and where its ends are. plain: no rings, and as bright as the table, only greener"""
    y, x = np.mgrid[0:200, 0:260].astype(float)
    a = math.radians(50 + 9 * math.sin(i / 7))
    e = np.array([90 + 14 * math.sin(i / 9), 40 + 9 * math.cos(i / 5)])
    d = np.array([math.cos(a), math.sin(a)])
    u, v = (x - e[0]) * d[0] + (y - e[1]) * d[1], -(x - e[0]) * d[1] + (y - e[1]) * d[0]
    on = 1 / (1 + np.exp(np.clip(np.maximum(np.maximum(-u, u - 80), np.abs(v) - 6) * 2.5, -40, 40)))
    ring = 60 * np.exp(-(((u - 22) / 3) ** 2)) + 40 * np.exp(-(((u - 55) / 4) ** 2))
    table = 60 + 18 * np.sin(x / 9) * np.cos(y / 13)
    if plain:
        off = np.stack([table * 1.9, table * 1.75, table * 1.8], 2)
        shine = 1 - 0.25 * (v / 6) ** 2
        pen = np.stack([60 * shine, 150 * shine, 80 * shine], 2)
        g = off * (1 - on[..., None]) + pen * on[..., None]
        return np.clip(g, 0, 255).astype(np.uint8), e, e + 70 * d
    g = table * (1 - on) + (200 - ring) * on
    return np.repeat(np.clip(g, 0, 255)[..., None], 3, 2).astype(np.uint8), e, e + 70 * d


@pytest.mark.parametrize("plain, room", [(False, 6e8), (True, 6e8), (True, 0)])
def test_track_follows_a_whole_pen(plain, room):
    n = 40
    film = [drawn(i, plain) for i in range(n)]
    t = np.arange(n) / 30
    e0, l0 = film[0][1:]
    end, low, match = pen_track.track(lambda: (f for f, _, _ in film), t, (*e0, *l0, 12), room=room)
    assert len(end) == n and match.min() > 0.9
    for got, k in ((end, 1), (low, 2)):
        want = np.array([q[k] for q in film])
        assert np.hypot(*(got - want).T).max() < 0.7


def test_background_group_leaves_out_what_moves_by_itself():
    r = np.random.default_rng(2)
    first = np.array([[20.0, 20], [200, 30], [40, 180], [220, 170], [120, 100]])
    raw = first[None] + np.cumsum(r.normal(0, 1, (50, 2)), 0)[:, None]
    raw[:, 4, 0] += 20 * np.sin(np.arange(50) / 4)
    raw -= raw[0] - first
    group = pen_track.moves_as_one(raw, [0, 1, 2, 3, 4])
    assert sorted(group) == [0, 1, 2, 3]
    back = pen_track.put_back(raw[:, 0], pen_track.still_camera(raw, group))
    assert np.abs(back - first[0]).max() < 1e-6


def test_mend_bridges_a_short_loss():
    t = np.arange(20) / 30
    p = np.stack([t * 30, t * 0], 1)
    bad, m = p.copy(), np.ones(20)
    bad[8:11] += 50
    m[8:11] = 0.3
    assert np.abs(pen_track.mend(t, bad, m) - p).max() < 1e-9


def test_reach_is_measured_where_the_tip_shows():
    t = np.arange(5) / 30
    end = np.stack([np.arange(5.0), np.zeros(5)], 1)
    low = end + [30, 40]
    (r, off), (_, side) = reach_seen(t, end, low, [(2 / 30, 2 + 75, 100), (2 / 30, 2 + 75 + 8, 100 - 6)])
    assert abs(r - 2.5) < 1e-9 and off < 1e-9 and abs(side - 10) < 1e-9
