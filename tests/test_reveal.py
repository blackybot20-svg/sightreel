import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def film(path, W, H, frames, crf=20):
    cmd = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 30 -i - -c:v libx264 -crf {crf} -pix_fmt yuv420p"
    data = b"".join(np.ascontiguousarray(f, np.uint8).tobytes() for f in frames)
    subprocess.run([*cmd.split(), str(path)], input=data, check=True)
    return path


@pytest.mark.parametrize("ground, shape", [((1, 0), (-1, 0)), ((0, 1), (0, 0)), ((1, 0), None)])
def test_reveal_shows_a_word_that_no_frame_holds(tmp_path, sightreel, ground, shape):
    r = np.random.default_rng(3)
    c, h, w = 4, 60, 100
    word = np.zeros((h, w), np.uint8)
    cv2.putText(word, "GHOST", (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 1, 5)
    word = word > 0
    a, b = r.random((h, w)) > 0.5, r.random((h, w)) > 0.5
    frames = []
    for i in range(45):
        inside = r.random((h, w)) > 0.5 if shape is None else np.roll(a, (shape[0] * i, shape[1] * i), (0, 1))
        im = np.where(word, inside, np.roll(b, (ground[0] * i, ground[1] * i), (0, 1)))
        frames.append(np.repeat(np.kron(im, np.ones((c, c)))[..., None] * 255, 3, 2))
    one = cv2.GaussianBlur(frames[20][..., 0].astype(np.float32), (0, 0), 6)
    big = np.kron(word, np.ones((c, c)))
    assert abs(np.corrcoef(one.ravel(), big.ravel())[0, 1]) < 0.25  # nothing to read in a single frame
    said = sightreel("reveal", film(tmp_path / "g.mp4", w * c, h * c, frames), "--out", tmp_path / "o")
    got = cv2.imread(str(tmp_path / "o" / "reveal_0.00.png"), 0).astype(np.float32)
    assert abs(np.corrcoef(cv2.resize(got, big.shape[::-1]).ravel(), big.ravel())[0, 1]) > 0.75
    assert "the ground slides by" in said


def test_a_second_review_shows_only_what_changed(tmp_path, sightreel):
    r = np.random.default_rng(1)
    back = cv2.GaussianBlur(r.integers(60, 200, (180, 320, 3), np.uint8), (0, 0), 2)

    def frames(jump):
        for i in range(180):
            im = back.copy()
            y = 90 - (30 if jump and 90 <= i < 100 else 0)
            cv2.circle(im, (40 + i, y), 14, (230, 60, 40), -1, cv2.LINE_AA)
            yield im

    old = film(tmp_path / "old.mp4", 320, 180, frames(True))
    new = film(tmp_path / "new.mp4", 320, 180, frames(False), crf=23)
    said = sightreel("review", new, "--since", old)
    line = next(q for q in said.splitlines() if q.startswith("different from the old version"))
    a, b = (float(q) for q in line.split(": ")[1].split(". ")[0].split("-"))
    assert 2.3 < a < 3.0 and 3.3 < b < 4.1
    assert said.count("HOW: open all sheets") == 1
    assert "no picture" in sightreel("review", old, "--since", old)
