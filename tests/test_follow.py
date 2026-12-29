"""Following named things through a clip: two at once, one carried by another, and changing what was given."""

import json

import numpy as np
import pytest
from conftest import H, W, noise


@pytest.fixture
def cups(clip):
    """two cups cross over; a ball lies under the first one from frame 20 to 70"""
    back = noise(3)[:H, :W] // 4 + 60
    a, b = noise(11)[:60, :50], noise(12)[:60, :50]
    a, b = a // np.array([1, 3, 3]).astype(np.uint8), b // np.array([3, 3, 1]).astype(np.uint8)
    frames, A, B = [], [], []
    for i in range(90):
        k = np.clip((i - 25) / 40, 0, 1)
        xa, ya = int(40 + 180 * k), int(200 + 70 * np.sin(np.pi * k))
        xb, yb = int(220 - 180 * k), 200
        up = int(90 * np.clip(max(20 - i, i - 70) / 8, 0, 1))  # the first cup is lifted, the ball shows
        f = back.copy()
        f[242:258, xa + 17 : xa + 33] = (240, 240, 20)
        f[yb : yb + 60, xb : xb + 50] = b
        f[ya - up : ya - up + 60, xa : xa + 50] = a
        frames.append(f)
        A.append((xa, ya - up, 50, 60))
        B.append((xb, yb, 50, 60))
    return clip(frames), A, B


def give(name, boxes, frames):
    return name + "@" + " ".join(f"f{i}:" + ",".join(map(str, boxes[i])) for i in frames)


def test_two_things_cross_and_one_is_carried(cups, sightreel, tmp_path):
    path, A, B = cups
    out = tmp_path / "boxes.json"
    args = ["--every", "5f", "--json", out]
    text = sightreel("follow", path, "--at", give("a", A, (0, 22, 85)), "--at", give("b", B, (0, 85)), *args)
    J = json.loads(out.read_text())
    assert set(J) == {"a", "b"}
    for name, true in (("a", A), ("b", B)):
        for i in range(0, 85, 5):
            assert J[name][str(i)][:2] == pytest.approx(true[i][:2], abs=8), (name, i)
    assert "IMAGE" in text
    # a ball under the first cup goes along with it, though nobody sees it
    ball = give("ball", {10: (57, 242, 16, 16), 80: (237, 242, 16, 16)}, (10, 80))
    sightreel("follow", path, "--more", "--at", ball, "--in", "ball=a@f20-f70", *args)
    J = json.loads(out.read_text())
    for i in (30, 45, 60):
        x, y, w, h = J["ball"][str(i)]
        assert (x + w / 2, y + h / 2) == pytest.approx((A[i][0] + 25, A[i][1] + 50), abs=10)
    assert "0" not in J["ball"]  # nothing is said before its first box


def test_more_drop_and_away(cups, sightreel, tmp_path):
    path, A, B = cups
    out = tmp_path / "boxes.json"
    sightreel("follow", path, "--at", give("b", B, (0, 40, 85)), "--frames", "0,40,60", "--json", out)
    sightreel("follow", path, "--more", "--drop", "b@f40", "--away", "b@f55-f65", "--json", out)
    J = json.loads(out.read_text())["b"]
    assert set(J) == {"0", "40"}
    assert "none" in sightreel("follow", path, "--more", "--out", tmp_path / "new", ok=False)


def test_hidden_thing_moves_with_the_camera(clip, sightreel, tmp_path):
    """the camera slides 60 px and back while a ball lies behind a board: the ball's box goes along"""
    wide, truth, frames = noise(5)[:H, : W + 200] // 2 + 60, [], []
    if wide.shape[1] < W + 100:
        wide = np.concatenate([wide, noise(6)[:H] // 2 + 60], 1)
    for i in range(60):
        s = int(60 * np.sin(np.pi * np.clip((i - 15) / 30, 0, 1)))
        f = wide.copy()
        f[100:130, 140:170] = (240, 40, 20)
        if 10 <= i < 50:
            f[80:150, 120:190] = noise(9)[:70, :70]
        frames.append(f[:, s : s + W].copy())
        truth.append((140 - s, 100, 30, 30))
    out = tmp_path / "boxes.json"
    path = clip(frames)
    boxes = give("ball", truth, (0, 55))
    sightreel("follow", path, "--at", boxes, "--hidden", "0.3-1.7", "--every", "5f", "--json", out)
    got = json.loads(out.read_text())["ball"]
    assert max(abs(b[0] - truth[int(i)][0]) for i, b in got.items()) < 8
