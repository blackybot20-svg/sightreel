"""Draw docs/images/scores.png and docs/images/elephant.gif.

    python examples/make_results_images.py --fonts DIR   # a folder with Inter-Bold.otf and Inter-Medium.otf

The numbers are those of docs/benchmark.md. The clip is examples/find-six-mistakes.mp4.
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(HERE, "..", "docs", "images")
PAPER, CARD, TRACK = (20, 15, 38), (34, 27, 60), (58, 48, 92)
INK, SOFT, CORAL, GOLD = (255, 246, 232), (190, 176, 214), (255, 122, 107), (255, 214, 92)
SCORES = [  # name, note, alone, with sightreel, out of
    ("Movement mistakes, test 2", "12 new animations. A gap this big is luck 3 times in 100", 28, 34, 48),
    ("Movement mistakes, test 1", "8 new animations. This gap can be luck", 10, 13, 22),
    ("Planted faults", "20 short clips it had been improved on. A tie", 15, 15, 16),
    ("Questions about real videos", "54 filmed clips. A tie", 109, 110, 110),
]
MISTAKES = [  # shown at, words, found by Claude alone, found with sightreel
    (1.2, "Slack rope pulls the cart", False, True),
    (1.8, "Back wheel never turns", False, True),
    (2.3, "Tree jumps to the front", True, True),
    (3.3, "Leg comes off the body", True, True),
    (5.0, "Duck swims backwards", True, True),
    (8.8, "Splash in the wrong place", True, True),
]


def scores(face):
    w, row = 1600, 176
    im = Image.new("RGB", (w, 190 + row * len(SCORES) + 24), PAPER)
    d = ImageDraw.Draw(im)
    d.text((64, 52), "Found or answered right", font=face("Bold", 52), fill=INK)
    for x, words, c in ((930, "Claude alone", GOLD), (1230, "with sightreel", CORAL)):
        d.ellipse((x, 70, x + 28, 98), fill=c)
        d.text((x + 42, 84), words, font=face("Medium", 34), fill=INK, anchor="lm")
    for i, (name, note, a, s, n) in enumerate(SCORES):
        y = 160 + i * row
        d.rounded_rectangle((40, y, w - 40, y + row - 18), 22, fill=CARD)
        d.text((72, y + 58), name, font=face("Bold", 36), fill=INK, anchor="lm")
        d.text((72, y + 106), note, font=face("Medium", 25), fill=SOFT, anchor="lm")
        for j, (v, c) in enumerate(((a, GOLD), (s, CORAL))):
            yy = y + 28 + j * 56
            d.rounded_rectangle((800, yy, 1320, yy + 42), 10, fill=TRACK)
            d.rounded_rectangle((800, yy, 800 + 520 * v / n, yy + 42), 10, fill=c)
            d.text((w - 72, yy + 21), f"{v} of {n}", font=face("Bold", 36), fill=c, anchor="rm")
    im.save(os.path.join(IMAGES, "scores.png"), optimize=True)


def mark(d, x, y, found, c):
    if found:
        d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=c)
        d.line([(x - 6, y), (x - 1, y + 5), (x + 7, y - 5)], fill=PAPER, width=4, joint="curve")
    else:
        d.ellipse((x - 12, y - 12, x + 12, y + 12), outline=SOFT, width=2)
        d.line([(x - 5, y), (x + 5, y)], fill=SOFT, width=3)


def panel(im, t, face):
    d = ImageDraw.Draw(im)
    top = 450
    got = [m for m in MISTAKES if m[0] <= t]
    for x, words, who, c in ((24, "Claude alone", 2, GOLD), (412, "with sightreel", 3, CORAL)):
        d.text((x, top + 34), words, font=face("Bold", 21), fill=c, anchor="lm")
        d.text(
            (x + 364, top + 34),
            f"{sum(m[who] for m in got)} of 6",
            font=face("Bold", 24),
            fill=c,
            anchor="rm",
        )
        for i, m in enumerate(MISTAKES):
            y = top + 74 + i * 33
            if m in got:
                mark(d, x + 13, y, m[who], c)
                d.text((x + 38, y), m[1], font=face("Medium", 19), fill=INK if m[who] else SOFT, anchor="lm")
            else:
                d.ellipse((x + 10, y - 3, x + 16, y + 3), fill=TRACK)


def elephant(face):
    size, fps = (800, 450), 10
    clip = os.path.join(HERE, "find-six-mistakes.mp4")
    vf = f"fps={fps},scale={size[0]}:{size[1]}:flags=lanczos,hqdn3d=6:5:8:8"
    cmd = ["ffmpeg", "-v", "error", "-i", clip, "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    film = np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)
    with tempfile.TemporaryDirectory() as folder:
        for i in range(len(film) + 25):
            im = Image.new("RGB", (size[0], 726), PAPER)
            im.paste(Image.fromarray(film[min(i, len(film) - 1)]))
            panel(im, i / fps, face)
            im.save(os.path.join(folder, f"{i:04d}.png"))
        pal = "split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
        out = os.path.join(IMAGES, "elephant.gif")
        frames = os.path.join(folder, "%04d.png")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                frames,
                "-filter_complex",
                pal,
                out,
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fonts", required=True)
    folder = p.parse_args().fonts

    def face(weight, size):
        return ImageFont.truetype(os.path.join(folder, f"Inter-{weight}.otf"), size)

    scores(face)
    elephant(face)
