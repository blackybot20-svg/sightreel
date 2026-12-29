import re

import numpy as np
import pytest
from conftest import H, W, noise
from PIL import Image


def film(seed, n=600):
    """shots of one to two seconds, each a colour that differs from left to right: frames' light, n x 2 sides x 3"""
    g = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        c = g.uniform(0.02, 0.9, (2, 3)) ** 1.5
        out += [c] * int(g.integers(20, 60))
    return np.array(out[:n])


def shown(light):
    """the film itself"""
    x = np.linspace(0, 1, W)[None, :, None]
    return [
        (255 * np.repeat(a * (1 - x) + b * x, H, 0) ** (1 / 2.2)).astype(np.uint8)
        for a, b in light.astype(np.float32)
    ]


def wall(light, strength):
    """a grey wall lit by a lamp and a little by the film, seen by a camera that answers slowly"""
    g = np.random.default_rng(5)
    grain = g.uniform(0.8, 1.0, (H // 8, W // 8, 1)).repeat(8, 0).repeat(8, 1)
    x = np.linspace(0.35, 0.65, W)[None, :, None]
    out, gain = [], 0.3
    for a, b in light:
        f = grain * (1 + strength * (a * (1 - x) + b * x))
        gain += 0.03 * (0.3 / f.mean() - gain)
        f = 255 * (gain * f) ** (1 / 2.2) + g.normal(0, 2, (H, W, 1))
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out


@pytest.fixture
def films(clip):
    return [clip(shown(film(s)), f"film{s}.mp4") for s in (1, 2, 3)]


def test_match_says_which_film_lights_the_wall(clip, films, sightreel):
    rec = clip(wall(film(2)[90:450], 0.1), "wall.mp4")
    text = sightreel("match", rec, *films)
    assert "ANSWER: film2.mp4, clear" in text
    at = re.search(r"film2\.mp4: 0\.000 here is (\S+) there", text)[1]
    assert abs(float(at) - 3) < 0.1
    assert "none of these fits" in sightreel("match", rec, films[0], films[2])


def test_match_by_picture_finds_a_mirrored_piece(clip, sightreel):
    small = [np.random.default_rng(s).integers(30, 225, (6, 4, 3), np.uint8) for s in range(6)]
    long = [f for s in small for f in [np.asarray(Image.fromarray(s).resize((W, H), Image.BICUBIC))] * 45]
    path = clip(long, "long.mp4")
    piece = clip([(f[:, ::-1] * 0.8).astype(np.uint8) for f in long[70:160]], "piece.mp4")
    text = sightreel("match", piece, path, "--picture")
    assert "mirrored" in text and "ANSWER: long.mp4" in text
    assert abs(float(re.search(r"here is (\S+) there", text)[1]) - 70 / 30) < 0.1


def test_light_tells_on_from_off(clip, sightreel):
    room = noise(1)[:H, :W] * 0.35
    lamp = np.zeros((H, W, 1))
    lamp[60:140, 200:280] = 1
    f = [
        np.clip((room * (1.5 if 60 <= k < 150 else 1)) + lamp * (230 if 60 <= k < 150 else 20), 0, 255)
        for k in range(240)
    ]
    text = sightreel("light", clip([x.astype(np.uint8) for x in f]))
    assert "light switched 2 times" in text
    assert re.search(r"2\.0\d\d ON", text) and re.search(r"5\.0\d\d OFF", text)


def test_light_reads_a_blinking_pattern(clip, sightreel):
    word = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0]  # short short long, a pause; 0.2 s each
    f = []
    for k in range(240):
        a = noise(2)[:H, :W] // 3
        a[200:230, 100:130] = 240 if word[k // 6 % 10] else 60
        f.append(a)
    path = clip(f)
    for more in ([], ["--box", "lamp=100,200,30,30"]):
        text = sightreel("light", path, *more)
        assert "no light is switched here" in text
        assert "..-/..-/..-/..-" in text
