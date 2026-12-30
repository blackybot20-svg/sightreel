import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sightreel import lab  # noqa: E402

W, H = 480, 270


def save(path, frames, sound=None, sr=44100):
    h, w = frames[0].shape[:2]
    cmd = f"ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r 30 -i -".split()
    if sound is not None:
        with wave.open(str(path) + ".wav", "wb") as f:
            f.setparams((1, 2, sr, 0, "NONE", ""))
            f.writeframes((np.clip(sound, -1, 1) * 30000).astype("<i2").tobytes())
        cmd += ["-i", str(path) + ".wav", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)
    return path


def scene(seed, w=W, h=H, n=160):
    r = np.random.default_rng(seed)
    im = np.full((h, w, 3), 150, np.uint8)
    for _ in range(n):
        p, q = r.integers(0, [w, h]), r.integers(8, 40, 2)
        cv2.rectangle(
            im, tuple(map(int, p)), tuple(map(int, p + q)), tuple(map(int, r.integers(30, 230, 3))), -1
        )
    return cv2.GaussianBlur(im, (0, 0), 0.8)


def take(seed, n=210):
    """a still scene in which three things wander about, never twice the same way"""
    r = np.random.default_rng(seed)
    back, out = scene(seed), []
    ph, sp = r.uniform(0, 6, (3, 4)), r.uniform(0.02, 0.06, (3, 4))
    for i in range(n):
        im = back.copy()
        for k in range(3):
            x = W / 2 + 90 * np.sin(sp[k, 0] * i + ph[k, 0]) + 60 * np.sin(sp[k, 1] * i * 1.7 + ph[k, 1])
            y = H / 2 + 50 * np.sin(sp[k, 2] * i + ph[k, 2]) + 30 * np.sin(sp[k, 3] * i * 1.7 + ph[k, 3])
            cv2.circle(
                im,
                (int(x), int(y)),
                22 + 5 * k,
                [(250, 240, 90), (30, 30, 200), (240, 60, 60)][k],
                -1,
                cv2.LINE_AA,
            )
        out.append(im)
    return out


def test_source_finds_every_shot(tmp_path):
    A, B = take(1), take(2)
    save(tmp_path / "a.mp4", A), save(tmp_path / "b.mp4", B)
    edit = []
    for film, at, speed, flip, turn, n in ((B, 1.0, 1.5, False, 4, 54), (A, 5.5, -1.0, True, -3, 60)):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, 1.35)
        for i in range(n):
            f = film[int(round((at + speed * i / 30) * 30))]
            f = cv2.warpAffine(f[:, ::-1] if flip else f, M, (W, H))
            edit.append(np.clip(f * [0.8, 0.9, 1.0] + 12, 0, 255).astype(np.uint8))
    save(tmp_path / "edit.mp4", edit)
    got = lab.source(tmp_path / "edit.mp4", [tmp_path / "a.mp4", tmp_path / "b.mp4"])
    assert [(s.film, s.mirrored) for s in got] == [("b.mp4", False), ("a.mp4", True)]
    assert abs(got[0].end - 1.8) < 0.05
    assert abs(got[0].at - 1.0) < 0.1 and abs(got[0].speed - 1.5) < 0.05
    assert abs(got[1].at - 5.5) < 0.1 and abs(got[1].speed + 1.0) < 0.05
    assert all(s.sure > 1.3 * s.next_best for s in got)


def test_steady_strips_and_passes(tmp_path):
    big = scene(3, W + 120, H + 120, 260)
    big[190:226] = (95, 95, 100)  # a road
    frames = []
    cars = [(0.5, (220, 40, 40)), (2.0, (240, 240, 240)), (3.2, (30, 60, 200))]
    for i in range(180):
        im = big.copy()
        for t0, c in cars:
            x = int((i / 30 - t0) * 260) - 50
            cv2.rectangle(im, (x, 198), (x + 40, 216), c, -1)
        dx, dy = 60 + 25 * np.sin(i / 19), 60 + 18 * np.sin(i / 27 + 1)
        M = cv2.getRotationMatrix2D((dx + W / 2, dy + H / 2), 2 * np.sin(i / 31), 1.0)
        M[:, 2] -= (dx, dy)
        frames.append(cv2.warpAffine(im, M, (W, H)))
    save(tmp_path / "road.mp4", frames)
    s = lab.steady(tmp_path / "road.mp4", at=0.0)
    assert np.nanmedian(s.off) < 0.6 and not np.isnan(s.off).any()
    a, b = 60 + 25 * np.sin(0), 60 + 18 * np.sin(1)
    y = 207 - b
    S = s.strips({"road": [(10, y), (W - 10, y)]})
    got = [p for p in S["road"].passes(230) if p.clear > 4]
    assert len(got) == 3 and all(abs(p.speed - 260) < 40 for p in got)
    assert [int(np.argmax(p.colour)) for p in got][::2] == [0, 2]
    want = [t0 + (240 + a + 30) / 260 for t0, _ in cars]
    assert all(abs(p.t - t) < 0.12 for p, t in zip(got, want))
    lab.draw_strips(S, tmp_path / "s.png")
    s.empty(tmp_path / "e.png")


def test_heard_from_the_right_place(tmp_path):
    sr, r = 44100, np.random.default_rng(5)
    back, n, late = scene(6), 300, 0.2
    beats = [np.cumsum(r.uniform(0.45, 1.0, 14)) for _ in range(3)]
    boxes = [(10, 60, 140, 150), (170, 60, 140, 150), (330, 60, 140, 150)]
    frames = []
    for i in range(n):
        im = back.copy()
        for (x, y, w, h), b in zip(boxes, beats):
            d = b - i / 30
            k = (
                np.clip(d[d >= 0].min() if (d >= 0).any() else 1, 0, 0.25) / 0.25
            )  # falls, and stops dead at the beat
            cv2.rectangle(
                im, (x + 40, int(y + 90 - 70 * k)), (x + 100, int(y + 120 - 70 * k)), (240, 220, 180), -1
            )
        frames.append(im)
    x = r.normal(0, 0.002, n * sr // 30)
    for t in beats[1]:
        j = int((t + late) * sr)
        k = min(2000, len(x) - j)
        if k > 0:
            x[j : j + k] += 0.6 * r.normal(0, 1, k) * np.exp(-np.arange(k) / 300)
    save(tmp_path / "three.mp4", frames, x)
    lag, _, table = lab.heard_from(tmp_path / "three.mp4", boxes)
    assert table[0][0][0] == 1 and table[0][0][1] > 1.5 * table[0][1][1]
    assert abs(lag - late) < 0.08


def test_same_sound_and_sheet(tmp_path):
    sr, r = 44100, np.random.default_rng(7)
    t = np.arange(int(0.4 * sr)) / sr
    up, down = (
        np.sin(2 * np.pi * (f0 * t + k * t * t)) * np.hanning(len(t))
        for f0, k in ((400, 1500), (1600, -1500))
    )
    x = r.normal(0, 0.003, 6 * sr)
    for at, s, g in ((0.5, up, 0.6), (1.5, down, 0.6), (3.0, down, 0.3), (4.2, up, 0.4)):
        x[int(at * sr) : int(at * sr) + len(s)] += g * s
    f = save(tmp_path / "s.mp4", [scene(8)] * 180, x)
    got = lab.same_sound(f, [(0.45, 0.95, "up"), (1.45, 1.95, "down")], [(2.9, 3.6), (4.0, 4.8)])
    assert [g[0][0] for g in got] == ["down", "up"]
    assert "6 pictures" in lab.sheet(
        f, (0, 1, 0.5), [(0, 0, 100, 100), (100, 0, 100, 100)], tmp_path / "x.png"
    )


def test_a_close_look_rides_along_with_a_moving_thing(tmp_path):
    frames = []
    for i in range(30):
        im = np.full((180, 320, 3), 90, np.uint8)
        cv2.circle(im, (40 + 8 * i, 100), 12, (230, 40, 40), -1)
        frames.append(im)
    f = save(tmp_path / "m.mp4", frames)
    out = tmp_path / "follow.png"
    # 0.40 and 0.41 are the same frame: it is shown once
    said = lab.sheet(
        f,
        [0.2, 0.4, 0.41, 0.8],
        (0, 0, 60, 60),
        out,
        cols=3,
        width=60,
        follow=[(0, 40, 100), (0.8, 232, 100)],
    )
    assert "3 pictures" in said
    im = np.asarray(Image.open(out).convert("RGB")).astype(int)
    for c in range(3):
        x = im[25:35, c * 62 + 25 : c * 62 + 35].mean((0, 1))
        assert x[0] > 170 and x[1] < 100
