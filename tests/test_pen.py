"""A drawn pen whose tip is out of the picture, so the true path is known."""

import re

import numpy as np
import pytest
from conftest import H, W, noise
from PIL import Image, ImageDraw, ImageFilter

from sightreel.pen import level, turned

REACH = 2.5


def written(i):
    """where the tip is in frame i: loops that walk to the right, below the picture"""
    a = 2 * np.pi * i / 22
    return np.array([-30 + 0.9 * i + 12 * np.sin(a), 560 - 22 * np.cos(a)])


def film(n=90, shake=0.0):
    """the pen leans a little as it writes; the camera can slide and turn"""
    wall = Image.fromarray(noise(11)).filter(ImageFilter.GaussianBlur(2))
    frames, places, tips = [], [], []
    for i in range(n):
        tip = written(i)
        lean = np.radians(-62 + 5 * np.sin(i / 9))
        along = np.array([np.cos(lean), np.sin(lean)])
        end, low = tip + 430 * along, tip + 430 * (1 - 1 / REACH) * along
        im = wall.copy()
        d = ImageDraw.Draw(im)
        side = np.array([-along[1], along[0]])
        d.polygon(
            [tuple(p) for p in (end + 11 * side, end - 11 * side, tip - 11 * side, tip + 11 * side)],
            fill=(25, 25, 35),
        )
        d.ellipse((*(end - 9), *(end + 9)), fill=(240, 200, 60))
        d.ellipse((*(low - 8), *(low + 8)), fill=(230, 230, 240))
        d.ellipse((*(low - 3), *(low + 3)), fill=(200, 40, 40))
        t = np.radians(shake * 0.3 * np.sin(i / 14))
        c, s, m = np.cos(t), np.sin(t), shake * np.array([i / 12, np.sin(i / 10) * 3])
        im = im.transform((W, H), Image.AFFINE, (c, s, m[0], -s, c, m[1]), Image.BICUBIC)
        frames.append(np.asarray(im))
        places.append((end, low))
        tips.append(tip)
    return frames, places[0], np.array(tips)


def box(p, r):
    return ",".join(str(int(round(q))) for q in (p[0] - r, p[1] - r, 2 * r, 2 * r))


def read(text):
    path = re.search(r"DATA (.+\.csv)", text).group(1)
    return np.genfromtxt(path, delimiter=",", names=True)


def off(got, tips):
    """how far a path is from the true one, wherever it starts"""
    e = got - tips
    e -= e.mean(0)
    return np.hypot(*e.T).max()


@pytest.mark.parametrize("shake", [0.0, 1.0], ids=["still camera", "moving camera"])
def test_pen_finds_the_hidden_path(clip, sightreel, shake):
    frames, (end, low), tips = film(shake=shake)
    still = ["--still", "10,10,60,60", "--still", "230,390,60,60", "--still", "20,150,60,60"]
    text = sightreel(
        "pen",
        clip(frames),
        "--top",
        box(end, 14),
        "--low",
        box(low, 13),
        *still,
        "--reach",
        f"2,{REACH}",
        "--turn",
        0,
    )
    d = read(text)
    assert "warning" not in text
    assert off(np.stack([d[f"x_{REACH}".replace(".", "")], d[f"y_{REACH}".replace(".", "")]], 1), tips) < 5
    assert len(re.findall(r"IMAGE .+\.png  \(~\d+ tokens\)", text)) == 2
    for path in re.findall(r"IMAGE (.+\.png)", text):
        assert max(Image.open(path).size) <= 2000


def test_pen_says_when_a_spot_leaves_the_picture(clip, sightreel):
    frames = [np.roll(noise(8), 4 * i, 1)[:H, :W].copy() for i in range(60)]
    text = sightreel("pen", clip(frames), "--top", "200,60,40,40", "--low", "60,200,40,40")
    assert "warning: top reached the edge" in text
    assert "0 good still spots" in text


def test_pen_needs_both_spots(clip, sightreel):
    text = sightreel("pen", clip([noise(8)[:H, :W]] * 20), "--top", "10,10,30,30", ok=False)
    assert text.startswith("sightreel: give --top and --low")


def test_level_undoes_a_slope():
    x = np.linspace(0, 100, 50)
    p = turned(np.stack([x, 3 * np.sin(x)], 1), 20)
    assert level(p) == pytest.approx(-20, abs=1.5)
