"""The lab: films drawn with known numbers, measured back."""

import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sightreel import lab  # noqa: E402

W, H, FPS = 640, 360, 30


def scene(seed=1, w=W + 200, h=H + 200):
    r = np.random.default_rng(seed)
    a = cv2.resize(
        r.integers(70, 170, (h // 24, w // 24, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC
    )
    for _ in range(60):
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        cv2.rectangle(
            a,
            (x, y),
            (x + int(r.integers(8, 50)), y + int(r.integers(8, 40))),
            [int(q) for q in r.integers(40, 210, 3)],
            -1,
        )
    return a


def film(path, draw, seconds, view=lambda t: np.eye(3)[:2], sound=None, seed=1):
    bg, r = scene(seed), np.random.default_rng(3)
    p = subprocess.Popen(
        f"ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -crf 20 -pix_fmt yuv420p {path}".split(),
        stdin=subprocess.PIPE,
    )
    for i in range(int(seconds * FPS)):
        t = i / FPS
        a = bg.copy()
        draw(a, t)
        a = cv2.warpAffine(a, np.float32(view(t)), (W, H), flags=cv2.INTER_LINEAR).astype(np.int16)
        p.stdin.write(np.clip(a + r.normal(0, 2, a.shape), 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return str(path)


def blob(a, x, y, r, col=(230, 40, 40)):
    cv2.circle(a, (int(x * 16), int(y * 16)), int(r * 16), col, -1, cv2.LINE_AA, 4)


def test_a_swing_is_timed_and_its_fading_is_found(tmp_path):
    x = lambda t: 320 + 120 * np.exp(-0.12 * t) * np.cos(2 * np.pi * 0.83 * t)
    f = lab.open(film(tmp_path / "a.mp4", lambda a, t: blob(a, x(t), 180, 16), 6))
    m = f.movers[0]
    assert f.camera["still"]
    p, s = m.series("x").period(), m.series("x").fit("swing")
    assert abs(p["seconds"] - 1 / 0.83) < 0.02
    assert abs(s["hz"][0] - 0.83) < 0.01 and abs(s["fading_per_s"][0] - 0.12) < 0.02
    assert s["miss"] < 1.5


def test_a_thing_is_followed_while_the_camera_moves(tmp_path):
    view = lambda t: [[1, 0, -60 - 40 * np.sin(1.3 * t)], [0, 1, -40 - 20 * t]]
    f = lab.open(film(tmp_path / "b.mp4", lambda a, t: blob(a, 200 + 60 * t, 260, 14), 4, view))
    assert not f.camera["still"]
    assert abs(np.ptp(f.camera["tilt"].y) - 20 * (4 - 1 / FPS)) < 4
    m = f.movers[0]
    assert abs(m.series("x").fit("line")["speed"][0] - 60) < 1.5
    assert abs(m.series("y").fit("line")["speed"][0]) < 1.5


def test_falling_gives_the_scale(tmp_path):
    g = 700.0  # px/s2, so 9.81 m/s2 means 71.4 px for a metre
    f = lab.open(film(tmp_path / "c.mp4", lambda a, t: blob(a, 300 + 90 * t, 40 + 0.5 * g * t * t, 11), 0.85))
    s = f.movers[0].series("y").fit("fall")
    assert abs(s["acceleration"][0] - g) < 25
    assert s["acceleration"][1] < 40


def test_a_plane_gives_real_sizes_and_line_crossings(tmp_path):
    P = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [400, 0], [400, 200], [0, 200]]),
        np.float32([[180, 90], [470, 100], [620, 330], [60, 320]]),
    )

    def draw(a, t):
        q = P @ [40 + 80 * t, 120, 1]
        blob(a, q[0] / q[2], q[1] / q[2], 9)

    f = lab.open(film(tmp_path / "d.mp4", draw, 4))
    g = f.plane([(180, 90), (470, 100), (620, 330), (60, 320)], [(0, 0), (400, 0), (400, 200), (0, 200)])
    m = f.movers[0].on(g)
    assert abs(m.series("x").fit("line")["speed"][0] - 80) < 2
    c = m.crosses((200, 0), (200, 200))
    assert len(c) == 1 and abs(c[0][0] - 2.0) < 0.05


def test_turning_is_read_from_the_points(tmp_path):
    r = np.random.default_rng(5)
    dots = [
        (q, d, [int(v) for v in r.integers(0, 255, 3)])
        for q, d in zip(r.uniform(0, 6.28, 26), r.uniform(8, 66, 26))
    ]

    def draw(a, t):
        cv2.circle(a, (320, 180), 72, (225, 225, 220), -1, cv2.LINE_AA)
        for q, d, c in dots:
            blob(a, 320 + d * np.cos(q + 1.5 * t), 180 + d * np.sin(q + 1.5 * t), 5, c)

    f = lab.open(film(tmp_path / "e.mp4", draw, 3))
    m = f.track("wheel", f.t, np.tile([245, 105, 150, 150], (len(f.t), 1)))
    s = f.turning(m)
    assert abs(s.fit("line")["speed"][0] + np.degrees(1.5)) < 3  # clockwise in the picture is minus


def test_series_find_steps_peaks_and_lags():
    t = np.arange(0, 8, 0.02)
    r = np.random.default_rng(0)
    a = lab.Series(t, np.where(t > 3.3, 5.0, 1.0) + r.normal(0, 0.1, len(t)))
    [(when, low, high)] = a.steps()
    assert abs(when - 3.3) < 0.05 and abs(high - low - 4) < 0.1
    bumps = lambda t: sum(np.exp(-(((t - c) / 0.08) ** 2)) for c in (0.7, 1.9, 2.6, 4.4, 5.1, 6.8))
    b, c = (
        lab.Series(t, bumps(t) + r.normal(0, 0.03, len(t))),
        lab.Series(t, bumps(t - 0.36) + r.normal(0, 0.03, len(t))),
    )
    assert len(b.peaks(0.4)) == 6
    lag = lab.line_up(b, c)
    assert abs(lag["seconds"] - 0.36) < 0.01 and lag["likeness"] > lag["next_best"] + 0.3


def test_only_checked_code_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGHTREEL_BLOCKS", str(tmp_path / "shelf"))
    p = tmp_path / "x.py"
    p.write_text("def twice(a):\n    return 2 * a\n")
    with pytest.raises(ValueError):
        lab.keep(str(p), "twice", "doubles", "")
    lab.keep(str(p), "twice", "doubles a number", "against three known numbers")
    assert lab.blocks()[0][:3] == ("twice", "doubles a number", ["twice(a)"])


def test_a_big_thing_can_be_left_out_of_the_camera(tmp_path):
    view = lambda t: cv2.getRotationMatrix2D((400, 280), 9 * np.sin(2 * t), 1) + [[0, 0, -80], [0, 0, -90]]

    def draw(a, t):  # a big slab that turns by 40 degrees a second
        box = cv2.boxPoints(((400 + 20 * t, 280), (330, 210), -40 * t))
        cv2.fillPoly(a, [np.int32(box)], (90, 90, 100))
        R = cv2.getRotationMatrix2D((0, 0), 40 * t, 1)[:, :2]
        r = np.random.default_rng(9)
        for p in r.uniform([-150, -90], [150, 90], (60, 2)):
            q = R @ p + [400 + 20 * t, 280]
            cv2.circle(a, tuple(int(v) for v in q), 5, [int(v) for v in r.integers(0, 255, 3)], -1)

    f = lab.open(film(tmp_path / "f.mp4", draw, 2.5, view))
    c = f.stand(np.array([[320.0, 180.0]]), [0.0])  # only to have a place
    m = f.track("slab", [0, 2.5], [[120, 0, 400, 360], [140, 0, 400, 360]])
    f.ignore(m)
    assert abs(np.ptp(f.camera["roll"].y) - 18) < 1.5
    assert abs(f.turning(m).between(0.1, 2.3).fit("line")["speed"][0] - 40) < 3
    assert len(c) == 1


def test_a_part_of_the_picture_keeps_its_places(tmp_path):
    p = film(tmp_path / "g.mp4", lambda a, t: blob(a, 200 + 60 * t, 260, 10), 2)
    f = lab.open(p, box=(150, 200, 220, 120))
    assert f.small.shape[2] > 600
    m = f.movers[0]
    assert abs(m.x[0] - 200) < 2.5 and abs(m.y.mean() - 260) < 1.5


def test_taken_and_put_back_shows_in_the_place_itself(tmp_path):
    def draw(a, t):
        if not 1.0 <= t < 2.0:
            cv2.rectangle(a, (300, 150), (360, 210), (240, 240, 30), -1)
        a[:] = (a * (1 - 0.1 * t)).astype(np.uint8)  # it gets darker meanwhile

    s = lab.open(film(tmp_path / "h.mp4", draw, 3)).like((290, 140, 80, 80), 0.0)
    assert s.between(0, 0.9).y.min() > 0.9 and s.between(2.1, 2.9).y.min() > 0.9
    assert s.between(1.1, 1.9).y.max() < 0.6


def test_cuts_are_exact_also_when_frames_are_skipped(tmp_path):
    a, b = scene(1)[:H, :W], scene(2)[:H, :W]
    f = lab.open(
        film(
            tmp_path / "i.mp4", lambda x, t: x.__setitem__((slice(0, H), slice(0, W)), a if t < 1.7 else b), 3
        ),
        rate=10,
    )
    assert len(f.cuts) == 1 and abs(f.cuts[0] - 1.7) < 0.001
    assert f.step == 3 and len(f.shots) == 2
