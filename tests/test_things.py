import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def save(path, frames):
    h, w = frames[0].shape[:2]
    cmd = f"ffmpeg -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r 30 -i - -c:v libx264 -crf 14 -pix_fmt yuv420p".split()
    subprocess.run([*cmd, str(path)], input=b"".join(q.tobytes() for q in frames), check=True)


def back(w=640, h=360):
    r = np.random.default_rng(3)
    return cv2.GaussianBlur(r.integers(80, 180, (h, w, 3), np.uint8), (0, 0), 3)


def truck(im, x, y, flip=False, z=1.0):
    d = np.zeros((40, 70, 3), np.uint8)
    d[:] = (200, 60, 40)
    cv2.rectangle(d, (48, 4), (66, 20), (250, 250, 250), -1)
    cv2.rectangle(d, (4, 8), (30, 30), (40, 60, 200), -1)
    cv2.circle(d, (18, 34), 5, (10, 10, 10), -1)
    d = cv2.resize(d[:, ::-1] if flip else d, None, fx=z, fy=z)
    h, w = d.shape[:2]
    im[int(y) : int(y) + h, int(x) : int(x) + w] = d


def test_stops_dead_only_where_it_does(tmp_path, sightreel):
    frames = []
    for i in range(100):
        im = back()
        truck(im, 30 + 6 * min(i, 50), 60)  # from full speed to nothing in one frame
        u = min(i, 80) / 80
        truck(im, 30 + 440 * u * u * (3 - 2 * u), 220)  # brakes
        frames.append(im)
    save(tmp_path / "a.mp4", frames)
    said = sightreel(
        "things", tmp_path / "a.mp4", "upper@0.5=120,60,70,40", "lower@0.5=48,220,70,40", "--out", tmp_path
    )
    upper, lower = said.split("upper:")[1].split("lower:")
    assert "STOPS DEAD" in upper and "1.6" in upper.split("STOPS")[0].splitlines()[-1]
    assert "STOPS DEAD" not in lower and (tmp_path / "things.png").exists()


def test_mirrored_shrinking_and_turning(tmp_path, sightreel):
    frames = []
    for i in range(90):
        im = back()
        truck(im, 40 + 3 * i, 40, flip=40 <= i < 46)
        z = 1.2 - 0.5 * i / 89
        truck(im, 60 + 2 * i, 160, z=z)
        a = 4.0 * i if i < 45 else 4.0 * (90 - i)
        for k in range(3):
            p = np.radians(a + 120 * k)
            cv2.line(
                im,
                (540, 250),
                (int(540 + 50 * np.cos(p)), int(250 + 50 * np.sin(p))),
                (255, 255, 255),
                6,
                cv2.LINE_AA,
            )
        frames.append(im)
    save(tmp_path / "b.mp4", frames)
    said = sightreel(
        "things",
        tmp_path / "b.mp4",
        "one@0.2=58,40,70,40",
        "two@0.1=66,160,82,47",
        "mill@1=485,195,110,110",
        "--out",
        tmp_path,
    )
    one, rest = said.split("one:")[1].split("two:")
    two, mill = rest.split("mill:")
    assert "MIRRORED" in one and "MIRRORED" not in two
    assert "size x0.6" in two or "size x0.5" in two
    assert "REVERSES" in mill


def test_a_thing_is_written_plainly(tmp_path, sightreel):
    save(tmp_path / "c.mp4", [back()] * 20)
    assert "NAME@TIME" in sightreel("things", tmp_path / "c.mp4", "nonsense", ok=False)


def test_nearly_everything_freezes_and_jumps_on(tmp_path, sightreel):
    r = np.random.default_rng(5)
    wide = cv2.resize(r.integers(40, 220, (12, 54, 3), np.uint8), (1620, 360), interpolation=cv2.INTER_CUBIC)
    frames = []
    for i in range(90):
        j = 45 if 45 <= i < 50 else i
        im = wide[:, j : j + 640].copy()
        cv2.circle(im, (600, 20 + i), 6, (255, 255, 0), -1)  # a small thing goes on
        frames.append(im)
    save(tmp_path / "d.mp4", frames)
    assert "JUMPS on" in sightreel("check", tmp_path / "d.mp4")
