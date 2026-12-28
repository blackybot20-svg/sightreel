import numpy as np
import pytest
from conftest import H, W, noise, pan
from PIL import Image, ImageDraw, ImageFilter

from sightreel.changes import events, scan, stalls
from sightreel.faults import faults
from sightreel.motion import camera, flow
from sightreel.video import Video


def look(path):
    v = Video(path)
    B, T = scan(v)
    ev, g = events(v, B, T)
    return v, B, T, ev, g


def leads(path):
    v, B, T, ev, _ = look(path)
    return faults(v, B, T, ev)


def test_one_frame_flash(clip):
    f = [noise(1)[:H, :W].copy() for _ in range(90)]
    f[40] = 255 - f[40]
    ev = look(clip(f))[3]
    assert [(x["i"], x["j"]) for x in ev if x["kind"] == "flash"] == [(40, 40)]


def test_one_frame_blip_in_a_small_patch(clip):
    f = [noise(2)[:H, :W].copy() for _ in range(90)]
    f[50][200:240, 100:140] = (255, 0, 0)
    (blip,) = [x for x in look(clip(f))[3] if x["kind"] == "blip"]
    x, y, w, h = blip["box"]
    assert blip["i"] == 50
    assert x <= 100 <= x + w and y <= 200 <= y + h


def test_stall_while_panning(clip):
    f = pan()
    f[41:46] = [f[40]] * 5
    v, B, _, ev, g = look(clip(f))
    assert any((a, b) == (40, 45) and jump > 2.2 for a, b, jump, _ in stalls(v, B, g))


def test_camera_pan():
    a = noise(4)
    b = np.roll(np.roll(a, 5, 1), -3, 0)
    grey = lambda x: x[:H, :W].astype(np.float32).mean(2)
    vec, ok, _, _ = flow(grey(a), grey(b))
    M, share, _ = camera(vec, ok)
    move = M @ [W / 2, H / 2, 1] - [W / 2, H / 2]
    assert move == pytest.approx([5, -3], abs=0.3)
    assert share > 0.8


def test_camera_zoom_and_turn():
    im = Image.fromarray(noise(5)[:H, :W]).filter(ImageFilter.GaussianBlur(2))
    a, zoom, cx, cy = np.radians(2), 1.03, W / 2, H / 2
    c, s = np.cos(a) / zoom, np.sin(a) / zoom
    back = (c, s, cx - c * cx - s * cy, -s, c, cy + s * cx - c * cy)
    to = im.transform((W, H), Image.AFFINE, back, Image.BICUBIC)
    vec, ok, _, _ = flow(*(np.asarray(x.convert("L"), np.float32) for x in (im, to)))
    M, _, _ = camera(vec, ok)
    assert np.hypot(M[0, 0], M[1, 0]) == pytest.approx(1.03, abs=0.006)
    assert np.degrees(np.arctan2(M[1, 0], M[0, 0])) == pytest.approx(2, abs=0.4)


def test_wrong_order(clip):
    f = pan()
    f[40:46] = [f[i] for i in (43, 44, 45, 40, 41, 42)]
    assert any("wrong order: frames 40-42" in x["what"] for x in leads(clip(f)))


def test_backwards(clip):
    f = pan()
    f[30:50] = f[30:50][::-1]
    assert any("backwards" in x["what"] and (x["i"], x["k"]) == (30, 20) for x in leads(clip(f)))


def test_mirrored(clip):
    f = pan()
    f[50:58] = [x[:, ::-1] for x in f[50:58]]
    assert any("flips left-right" in x["what"] and x["i"] in (50, 58) for x in leads(clip(f)))


def test_flicker(clip):
    f = pan()
    f[30:46:2] = [(x * 0.7).astype(np.uint8) for x in f[30:46:2]]
    assert any("flicker" in x["what"] for x in leads(clip(f)))


def test_clean_pan_has_no_strong_leads(clip):
    assert not [x for x in leads(clip(pan())) if x["s"] > 20]


def test_track_follows_an_arc(clip, sightreel):
    back, thing, frames, path = noise(6)[:H, :W] // 3, noise(7)[:40, :40], [], []
    for i in range(90):
        x, y = 30 + int(2.5 * i), int(300 - 200 * np.sin(np.pi * i / 90))
        f = back.copy()
        f[y : y + 40, x : x + 40] = thing
        frames.append(f)
        path.append((x + 20, y + 20))
    text = sightreel("track", clip(frames), "--box", "30,300,40,40", "--rows", 200)
    rows = [q.split() for q in text.splitlines() if q[:9].strip().replace(".", "").isdigit()]
    assert len(rows) > 80
    for t, x, y, *_ in rows:
        assert (float(x), float(y)) == pytest.approx(path[round(float(t) * 30)], abs=3)


def test_turns_counts_and_knows_the_direction(clip, sightreel):
    frames = []
    for i in range(90):
        im = Image.new("RGB", (W, H), (20, 20, 30))
        d, a = ImageDraw.Draw(im), np.radians(-37 * i)
        x, y = 160 + 80 * np.cos(a), 240 + 80 * np.sin(a)
        d.ellipse((40, 120, 280, 360), fill=(200, 200, 210))
        d.ellipse((x - 16, y - 16, x + 16, y + 16), fill=(200, 30, 30))
        frames.append(np.asarray(im))
    text = sightreel("turns", clip(frames), "--box", "40,120,240,240")
    assert "counterclockwise 9.1" in text  # 37 degrees x 89 steps = 9.15 turns


def test_count(clip, sightreel):
    f = [noise(2)[:H, :W].copy() for _ in range(90)]
    for i in (10, 25, 31, 60):
        f[i][200:240, 100:140] = 255
    assert sightreel("count", clip(f), "--box", "100,200,40,40").startswith("4 pulses")
