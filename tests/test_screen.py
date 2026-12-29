"""Is it a recording of a screen, where on it is the video, and at what rate does that run?"""

import os
import sys

import numpy as np
import pytest

from sightreel.screen import _in_step, outside, recording, screen_size, short_stall
from sightreel.video import Video

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tools"))
import screen_clips as clips  # noqa: E402

BOX = (0, 150, 750, 422)


@pytest.mark.parametrize("fps, rate, kind", [(24, 60, "busy"), (25, 30, "talk")])
def test_a_phone_recording(tmp_path, sightreel, fps, rate, kind):
    path = str(tmp_path / "a.mp4")
    clips.record(path, 750, 1334, BOX, clips.Film(*BOX[2:], kind), fps, rate, 3, ui=0.3)
    r = recording(Video(path))
    assert r and r["rate"] == fps
    assert clips.overlap(r["box"], BOX) > 0.97
    text = sightreel("info", path)
    assert "most likely a screen recording" in text and "--crop " + ",".join(map(str, r["box"])) in text


def test_a_freeze_in_a_recording_is_marked(tmp_path, sightreel):
    path = str(tmp_path / "Screen Recording 1.mp4")
    film = clips.Film(*BOX[2:], "busy")
    clips.record(path, 750, 1334, BOX, film, 30, 30, 3, uneven=False, ui=0, freeze=(1.6, 2.0), bar=False)
    text = sightreel("check", path)
    assert "stops dead" in text and "a recorder or a loading player can do this too" in text


def test_ordinary_clips(tmp_path):
    busy, talk = clips.Film(960, 540, "busy"), clips.Film(1080, 608, "talk")
    ground = clips.screen(1080, 1920, (0, 600, 1080, 608))

    def bars():
        for i in range(60):
            a = np.zeros((900, 1440, 3), np.uint8)
            a[180:720, 240:1200] = busy.frame(i, 24)
            yield a

    def story():
        for i in range(60):
            a = ground.copy()
            a[600:1208] = talk.frame(i, 30)
            yield a

    for name, frames, w, h, vf in (
        ("bars.mp4", bars(), 1440, 900, clips.SHAKY),
        ("story.mp4", story(), 1080, 1920, clips.SHAKY),
        ("person.mp4", (talk.frame(i // 2, 15) for i in range(60)), 1080, 608, clips.SHAKY),
    ):
        path = str(tmp_path / name)
        clips.write(path, frames, w, h, 30, vf=vf)
        assert recording(Video(path)) is None, name


def test_sizes():
    assert screen_size(1170, 2532) == "phone" and screen_size(2532, 1170) == "phone"
    assert screen_size(1178, 2556) == "phone"  # encoders round odd sizes
    assert screen_size(2880, 1800) == "computer"
    for w, h in ((1920, 1080), (1080, 1920), (1280, 720), (3840, 2160), (640, 480), (900, 1440)):
        assert not screen_size(w, h)


def test_only_the_true_rate_is_in_step():
    t = np.arange(240) / 60 + 0.004 * np.sin(np.arange(240) * 2.4)
    new = np.diff(np.floor((t + 0.01) * 24)) > 0
    part = [(t, new, np.ones(239, bool))]
    assert _in_step(24, part) > 0.97
    assert max(_in_step(r, part) for r in (20, 25, 30)) < 0.85


def test_what_is_the_recordings_own():
    class V:
        pts = np.arange(100) / 60

    rec = dict(rate=24.0, box=[0, 100, 700, 400])
    assert short_stall(V, rec, (10, 14, 1, 1))
    assert not short_stall(V, rec, (10, 30, 1, 1))
    assert outside(rec, [0, 520, 700, 20])
    assert not outside(rec, [100, 200, 50, 50])
    assert not outside(None, [0, 0, 5, 5])
