"""Make every picture in docs/images from the demo clip.

    python examples/make_readme_images.py [--font Bold.ttf]

overview, read, timeline, motion, track and audio are the untouched output of sightreel itself. hero.png and demo.gif
are drawn here, from the clip's own frames and sound.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import make_demo
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images")
INK, SOFT, PAPER = (255, 246, 232), (190, 176, 214), (20, 15, 38)
CORAL, GOLD, TEAL = (255, 122, 107), (255, 214, 92), (98, 220, 205)
LABELS = [  # time, words, colour, whether the words end or start at their line
    (2.333, "1 wrong frame", CORAL, "ra"),
    (3.2, "sound gone 90 ms", TEAL, "la"),
    (5.5, "7 frames frozen", GOLD, "la"),
]


def sightreel(name, *args):
    """run one command and keep its picture"""
    cmd = [sys.executable, "-m", "sightreel", *args]
    text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    im = Image.open(re.search(r"IMAGE (.+?\.png)", text)[1])
    im = im.quantize(256, dither=Image.Dither.NONE)
    im.save(os.path.join(IMAGES, name + ".png"), optimize=True)


def slices(frames, x, width, height):
    """one column of every frame, side by side: the picture behind the timeline command"""
    im = Image.fromarray(np.stack([f[:, x - 1 : x + 2].mean(1).astype(np.uint8) for f in frames], 1))
    return im.resize((width, height), Image.NEAREST)


def hero(frames, face):
    """name and promise on top of the clip's own timeline"""
    w, h = 1600, 520
    im = slices(frames[: int(make_demo.CUT * 30)], 330, w, h)
    shade = (0.96 * np.clip(1.62 - 1.7 * np.linspace(0, 1, w), 0, 1))[None, :, None]
    im = Image.fromarray((np.asarray(im) * (1 - shade) + np.array(PAPER) * shade).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((84, 104), "sightreel", font=face(150), fill=INK)
    d.text((92, 300), "Let Claude read a video.", font=face(60), fill=GOLD)
    d.text((92, 384), "Motion and sound, as pictures it can see.", font=face(38), fill=INK)
    mask = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], 56, fill=255)
    im.putalpha(mask.resize((w, h), Image.LANCZOS))
    im.save(os.path.join(IMAGES, "hero.png"), optimize=True)


def demo_gif(frames, track, face):
    """the clip on top, its timeline growing underneath, a label for each fault as it goes by"""
    t0, t1, w, clip_h, strip_h, bar_h = 1.0, 6.9, 800, 450, 170, 56
    top = clip_h + 60
    middle, base = top + strip_h + 8 + bar_h, top + strip_h + 16 + 2 * bar_h
    a, b = round(t0 * 30), round(t1 * 30)
    strip = slices(frames[a:b], 319, w, strip_h)
    small = np.stack([f[::6, ::6] for f in frames]).astype(np.int16)
    change = np.concatenate([[0], np.abs(np.diff(small, axis=0)).mean((1, 2, 3))])
    change = np.clip(change / np.percentile(change, 98), 0, 1)
    step = make_demo.SR // 50
    level = np.sqrt((track[: len(track) // step * step].reshape(-1, step) ** 2).mean(1))
    level = np.clip((20 * np.log10(level + 1e-6) + 45) / 35, 0, 1)
    with tempfile.TemporaryDirectory() as tmp:
        shown = [*range(a, b, 2)]
        for n, i in enumerate(shown + [b - 1] * 30):  # hold the finished picture for two seconds
            im = Image.new("RGB", (w, base + 62), PAPER)
            d = ImageDraw.Draw(im)
            im.paste(Image.fromarray(frames[i]).resize((w, clip_h), Image.LANCZOS), (0, 0))
            d.text((16, clip_h + 14), "Above: the video. Below: what Claude reads.", font=face(26), fill=SOFT)
            x = int((i - a + 1) / (b - a) * w)
            im.paste(strip.crop((0, 0, x, strip_h)), (0, top))
            for k in range(x):
                t = t0 + k / w * (t1 - t0)
                d.line([k, middle, k, middle - change[int(t * 30)] * bar_h], fill=(255, 170, 60))
                d.line([k, base, k, base - level[int(t * 50)] * bar_h], fill=(120, 170, 255))
            if n < len(shown):
                d.line([x, top - 6, x, base], fill=INK, width=2)
            for at, words, colour, side in LABELS:
                if i / 30 >= at - 0.01:
                    lx = int((at - t0) / (t1 - t0) * w)
                    d.line([lx, top - 6, lx, base + 40], fill=colour, width=3)
                    d.text(
                        (lx + (-10 if side == "ra" else 10), base + 12),
                        words,
                        font=face(21),
                        fill=colour,
                        anchor=side,
                    )
            im.save(os.path.join(tmp, f"{n:03d}.png"))
        palette = "split[a][b];[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", "15", "-i", os.path.join(tmp, "%03d.png")]
        subprocess.run([*cmd, "-vf", palette, "-loop", "0", os.path.join(IMAGES, "demo.gif")], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--font", help="a bold .ttf for the hero and the gif")
    a = p.parse_args()
    face = lambda size: ImageFont.truetype(a.font, size) if a.font else ImageFont.load_default(size)
    os.makedirs(IMAGES, exist_ok=True)
    frames, track = make_demo.render()
    hero(frames, face)
    demo_gif(frames, track, face)
    tmp = os.environ["SIGHTREEL_OUT"] = tempfile.mkdtemp()
    clip = os.path.join(tmp, "demo.mp4")
    make_demo.save(frames, track, clip)
    sightreel("overview", "overview", clip)
    sightreel("read", "read", clip, "--frames", "69-71", "--crop", "400,50,320,240", "--size", "440")
    sightreel("timeline", "timeline", clip, "--start", "1.5", "--end", "6.5")
    sightreel("motion", "motion", clip, "--start", "2.5", "--end", "3.9")
    sightreel("track", "track", clip, "--start", "0.5", "--end", "3.9", "--box", "300,299,60,60")
    sightreel("audio", "audio", clip, "--start", "2.5", "--end", "4")
    shutil.rmtree(tmp)
    for f in sorted(os.listdir(IMAGES)):
        print(f"{os.path.getsize(os.path.join(IMAGES, f)) / 1024:7.0f} KB  {f}")


if __name__ == "__main__":
    main()
