"""The frame you ask for is the frame you get, whatever the container does with time."""

import subprocess

import numpy as np
import pytest
from conftest import H, W

from sightreel.sheets import layout, tokens
from sightreel.video import Video

N = 150


def stamp(i):
    """the frame number drawn as ten black or white squares"""
    f = np.full((H, W, 3), 90, np.uint8)
    for b in range(10):
        f[20:50, 10 + b * 30 : 36 + b * 30] = 255 if i >> b & 1 else 0
    return f


def read_stamp(a):
    h, w = a.shape[:2]
    return sum(1 << b for b in range(10) if a[int(35 * h / H), int((23 + b * 30) * w / W)].mean() > 128)


@pytest.fixture
def stamped(clip, tmp_path):
    frames = [stamp(i) for i in range(N)]

    def make(kind):
        if kind == "b-frames":
            return clip(frames)
        if kind == "transport stream":
            return clip(frames, "t.ts")
        if kind == "variable rate":
            slow = "setpts='if(lt(N,60),N/30,2+(N-60)/12)/TB'"
            return clip(frames, "v.mkv", ["-vf", slow, "-fps_mode", "vfr"])
        flat, turned = clip(frames, "flat.mp4"), str(tmp_path / "turned.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", flat, "-c", "copy", turned]
        subprocess.run(cmd, check=True)
        return turned

    return make


@pytest.mark.parametrize("kind", ["b-frames", "variable rate", "transport stream", "rotated"])
def test_exact_frames(stamped, kind):
    v = Video(stamped(kind))
    assert v.n == N
    for wanted in ([0, 1, 47, 48, 49, 97], [149], list(range(60, 75))):
        for i, a in v.grab(wanted, v.W, v.H):
            turns = [np.rot90(a, k) for k in (1, 3)] if kind == "rotated" else [a]
            assert i in [read_stamp(t) for t in turns]


def test_variable_rate_times(stamped):
    v = Video(stamped("variable rate"))
    assert v.vfr
    assert v.at(2.0 + 5 / 12 + 0.01) == 65


def test_token_cost():
    # the worked examples in Anthropic's vision guide
    assert tokens(1456, 819) == 1560
    assert tokens(1000, 1000) == 1296


@pytest.mark.parametrize("n", [1, 7, 20, 60])
def test_sheets_stay_inside_the_budget(n):
    c, r, w, h, _ = layout(n, 1080, 1920, 1500)
    assert c * r >= n
    assert tokens(c * (w + 4), r * (h + 24)) <= 1500
