import numpy as np
from conftest import H, W, noise, pan

from sightreel.edges import busy_box, pace
from sightreel.video import Video


def pushed(frames, a, b):
    """a grey block that crosses the lower left part between frames a and b, and rests before and after"""
    out = []
    for i, f in enumerate(frames):
        f = f.copy()
        x = 20 + 3 * min(max(i - a, 0), b - a)
        f[300:350, x : x + 40] = 235
        out.append(f)
    return out


def own(path):
    v = Video(path)
    t, E = pace(v, 0, v.n - 1)
    return v, t, E


def test_the_curve_rises_and_falls_with_the_action(clip):
    v, t, E = own(clip(pushed([noise(5)[:H, :W]] * 90, 30, 60)))
    e = E.sum((1, 2))
    busy = t[e > 0.3 * e.max()]
    assert abs(busy[0] - 1.0) < 0.15 and abs(busy[-1] - 2.0) < 0.15
    x, y, w, h = busy_box(E, v.W, v.H)
    assert x <= 40 and x + w >= 130 and y <= 300 and y + h >= 350 and w * h < 0.75 * W * H


def test_a_camera_move_is_no_action(clip):
    _, t, E = own(clip(pushed(pan(90), 30, 60)))
    e = E.sum((1, 2))
    during = (t > 1.1) & (t < 1.9)
    before = t < 0.9
    assert np.median(e[during]) > 2 * np.median(e[before])


def test_edges_prints_one_picture_of_the_asked_time(clip, sightreel):
    path = clip(pushed([noise(5)[:H, :W]] * 90, 30, 60))
    text = sightreel("edges", path, "--at", "1.5", "--around", "1")
    assert "edges 0.500-2.500" in text and text.count("IMAGE") == 1 and "hits" not in text
    assert "give --at TIME" not in text
