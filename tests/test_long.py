import re

import numpy as np
import pytest
from conftest import H, W, noise
from PIL import Image, ImageDraw

from sightreel.scenes import LaidOn, long_scan, same_places, scene_starts
from sightreel.util import font
from sightreel.video import Video


def soft(seed):
    """a blocky picture that still looks different from others when it is shrunk"""
    s = np.random.default_rng(seed).integers(30, 225, (6, 4, 3), np.uint8)
    return np.asarray(Image.fromarray(s).resize((W, H), Image.BICUBIC))


@pytest.fixture
def story(clip):
    """four scenes of three seconds: a cut, a dissolve of 0.4 s, a cut back to the first place. a word for 0.8 s in the second"""
    f = [soft(1)] * 90 + [soft(2)] * 90 + [soft(3)] * 90 + [soft(1)] * 90
    for k in range(12):
        z = (k + 1) / 13
        f[174 + k] = (soft(2) * (1 - z) + soft(3) * z).astype(np.uint8)
    im = Image.fromarray(f[120])
    ImageDraw.Draw(im).text(
        (60, 200), "VOSTA 482", font=font(30), fill="white", stroke_width=2, stroke_fill="black"
    )
    f[120:144] = [np.asarray(im)] * 24
    return clip(f)


def test_scenes_with_cut_and_dissolve(story):
    v = Video(story)
    z = long_scan(v)
    assert len(z["cuts"]) == 3
    assert np.abs(z["cuts"] - [90, 180, 270]).max() <= 4


def test_a_word_shown_for_a_moment(story):
    i, j, sure, *_ = long_scan(Video(story))["brief"][0]
    assert abs(i - 120) <= 6 and abs(j - 143) <= 6 and sure > 0.7


def test_index_prints_and_scene_option(story, sightreel):
    out = sightreel("index", story)
    assert "4 scenes" in out
    assert re.search(r"same place.*1 and 4", out)
    assert "brief.png" in out
    out = sightreel("stills", story, "--scene", "3")
    assert "lasts 6." in out and "9.0" in out
    assert "scenes go from 1 to 4" in sightreel("read", story, "--scene", "9", ok=False)


def test_a_pan_is_no_dissolve():
    wide = np.asarray(Image.fromarray(noise(5)[:22, :60]).resize((400, 22), Image.BICUBIC))
    t = np.stack([wide[:, 3 * k : 3 * k + 40] for k in range(100)])
    assert scene_starts(t, 30) == []


def test_still_letters_over_moving_noise():
    r = np.random.default_rng(2)
    x = LaidOn()
    im = Image.new("L", (320, 184))
    ImageDraw.Draw(im).text((40, 60), "HELLO 12", font=font(14), fill=255)
    mask = np.asarray(im) > 128
    for k in range(20):
        y = np.repeat(np.repeat(r.integers(80, 125, (23, 40), np.uint8), 8, 0), 8, 1)
        y = np.where(mask, 255, y) if 6 <= k < 12 else y
        x.feed(np.stack([y] * 3).astype(np.uint8))
    best = max(x.found, key=lambda f: f[2])
    assert (best[0], best[1]) == (6, 11)


def test_same_places():
    t = np.stack([soft(1)[::20, ::20], soft(2)[::20, ::20], soft(1)[::20, ::20]])
    assert [p[1:] for p in same_places(t, [1, 2, 3])] == [(1, 3)]
