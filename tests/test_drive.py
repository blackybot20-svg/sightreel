import json
import math
import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")


def blocks(seed, w, h, size, n):
    r = np.random.default_rng(seed)
    im = np.full((h, w, 3), 225, np.uint8)
    for _ in range(n):
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        a, b = (int(q) for q in r.integers(size // 2, size * 2, 2))
        cv2.rectangle(im, (x, y), (x + a, y + b), tuple(int(q) for q in r.integers(20, 240, 3)), -1)
    return im


@pytest.fixture(scope="module")
def run():
    """a box 60 mm high drives 300 mm, turns 90° right on the spot, drives 200 mm; filmed at a slant by a hand that moves"""
    W, H, f = 640, 360, 520.0
    mat = blocks(1, 1200, 800, 40, 420)  # one pixel is one mm
    top = blocks(2, 120, 160, 14, 160)  # across, along
    path, x, y, a = [], 300.0, 300.0, 0.0
    ease = lambda n: np.diff((1 - np.cos(np.linspace(0, math.pi, n + 1))) / 2)
    path += [(x, y, a)] * 15
    for q in ease(40):
        x += 300 * q
        path.append((x, y, a))
    path += [(x, y, a)] * 12
    for q in ease(30):
        a += math.pi / 2 * q
        path.append((x, y, a))
    path += [(x, y, a)] * 12
    for q in ease(30):
        y += 200 * q
        path.append((x, y, a))
    path += [(x, y, a)] * 15
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    frames = []
    for i, (x, y, a) in enumerate(path):
        c = np.array([560 + 12 * math.sin(i / 17), 900 + 9 * math.sin(i / 11), -820 + 10 * math.sin(i / 23)])
        z = np.array([560, 400, 0]) - c
        z /= np.linalg.norm(z)
        e = np.cross(-np.array([0, 1.0, 0]), z)
        e = -e / np.linalg.norm(e)
        R = np.stack([e, np.cross(z, e), z])
        put = lambda X: (lambda q: (q[:, :2] / q[:, 2:]).astype(np.float32))(
            (np.asarray(X, float) - c) @ R.T @ K.T
        )
        im = np.full((H, W, 3), (70, 80, 90), np.uint8)
        draw = lambda tex, X: cv2.warpPerspective(
            tex,
            cv2.getPerspectiveTransform(
                np.float32([[0, 0], [tex.shape[1], 0], [*tex.shape[1::-1]], [0, tex.shape[0]]]), put(X)
            ),
            (W, H),
            dst=im,
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_TRANSPARENT,
        )
        draw(mat, [[0, 0, 0], [1200, 0, 0], [1200, 800, 0], [0, 800, 0]])
        at = lambda ahead, right, up: [
            x + ahead * math.cos(a) - right * math.sin(a),
            y + ahead * math.sin(a) + right * math.cos(a),
            -up,
        ]
        low = [at(p, q, z) for p in (-60, 100) for q in (-60, 60) for z in (0, 60)]
        cv2.fillConvexPoly(im, cv2.convexHull(put(low)).astype(np.int32), (60, 60, 65), cv2.LINE_AA)
        draw(top, [at(100, -60, 60), at(100, 60, 60), at(-60, 60, 60), at(-60, -60, 60)])
        frames.append(cv2.GaussianBlur(im, (0, 0), 0.6)[..., ::-1])
    return frames, mat


def test_a_robot_film_becomes_moves(run, sightreel, tmp_path):
    frames, mat = run
    cv2.imwrite(str(tmp_path / "mat.png"), mat)
    film = tmp_path / "run.mp4"
    size = f"{frames[0].shape[1]}x{frames[0].shape[0]}"
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", "30", "-i", "-"]
    cmd += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(film)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
    said = sightreel(
        "drive",
        film,
        "--mat",
        tmp_path / "mat.png",
        "--width",
        "1200",
        "--plan",
        "290 R90 200",
        "--no-film",
        "--out",
        tmp_path / "o",
    )
    got = json.loads((tmp_path / "o" / "drive.json").read_text())
    m = got["moves"]
    print(said)
    assert [q["kind"] for q in m] == ["straight", "turn", "straight"]
    assert abs(m[0]["mm"] - 300) < 3 and abs(m[1]["deg"] + 90) < 1 and abs(m[2]["mm"] - 200) < 3
    assert "checked by itself" in str(said) and "asked for 290 mm" in str(said)
