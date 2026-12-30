import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def test_review_shows_the_moment_a_ball_jumps(tmp_path, sightreel):
    r = np.random.default_rng(1)
    back = cv2.GaussianBlur(r.integers(90, 170, (270, 480, 3), np.uint8), (0, 0), 2)
    frames = []
    for i in range(90):
        im = back.copy()
        x = 60 + 3 * i + (55 if i >= 50 else 0)  # rolls evenly, and is suddenly somewhere else
        cv2.circle(im, (int(x), 180), 22, (230, 60, 40), -1, cv2.LINE_AA)
        cv2.circle(im, (int(x + 9), 174), 6, (250, 250, 250), -1, cv2.LINE_AA)
        frames.append(im)
    f = tmp_path / "ball.mp4"
    cmd = "ffmpeg -v error -f rawvideo -pix_fmt rgb24 -s 480x270 -r 30 -i - -c:v libx264 -crf 18 -pix_fmt yuv420p".split()
    subprocess.run([*cmd, str(f)], input=b"".join(q.tobytes() for q in frames), check=True)
    said = sightreel("review", f, "--out", tmp_path / "o", "--paths")
    jumps = [float(q.split()[0]) for q in said.splitlines() if " jump at x,y=" in q]
    assert jumps and all(abs(t - 50 / 30) < 0.05 for t in jumps)
    assert "judged NOTHING" in said and (tmp_path / "o" / "close-01.png").exists()
    # the path of the ball is drawn, coloured by time: blue where it starts, red where it ends
    im = cv2.imread(str(tmp_path / "o" / "paths-01.png")).astype(int)
    vivid = im.max(2) - im.min(2) > 150
    assert "then the paths" in said and vivid.sum() > 200
    assert "NOT looked at" in sightreel("check", f)
