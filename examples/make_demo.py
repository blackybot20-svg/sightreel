"""Draw the demo clip used in the README, and optionally hide three faults in it.

    python examples/make_demo.py demo.mp4            # with faults
    python examples/make_demo.py --clean clean.mp4   # without

Everything is drawn and synthesised here, so the clip is free to use and always comes out the same. The faults are:

    2.333 s   a patch of the sky is wrong for one frame (33 ms)
    3.200 s   the sound cuts to nothing for 90 ms
    5.500 s   the picture freezes for 7 frames, then jumps on
"""

import argparse
import math
import os
import random
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H, FPS, SECONDS, SR = 960, 540, 30, 8, 44100
CUT = 4.0  # the second shot starts here
GLITCH, DROPOUT, FREEZE = 2.333, (3.2, 0.09), (5.5, 7)

SKY_TOP, SKY_LOW = np.array([34, 28, 74.0]), np.array([255, 146, 104.0])
HILLS = [(0.18, 330, 46, (122, 70, 122)), (0.42, 392, 38, (84, 48, 104)), (1.0, 462, 8, (38, 26, 62))]


class Look:
    """the numbers that shape the two shots. A seed gives a different but similar clip"""

    def __init__(self, seed=None):
        r = random.Random(seed)
        pick = lambda usual, low, high: usual if seed is None else r.uniform(low, high)
        self.speed = pick(260, 180, 340)  # camera, px per second
        self.wave = pick(1.7, 1.3, 2.3)  # seconds for the ball to go down and up
        self.wheel = pick(0.6, 0.45, 0.8) * (1 if seed is None else r.choice([-1, 1]))  # turns per second
        self.key = pick(110, 90, 140)  # Hz of the lowest note
        self.beat = pick(0.5, 0.42, 0.66)
        self.hills = pick(0, 0, 9)
        self.cut = pick(CUT, 3.2, 4.8)
        self.sun = pick(690, 480, 800)


def sky(sun):
    """a dusk gradient with stars and a low sun"""
    t = np.linspace(0, 1, H)[:, None, None] ** 1.3
    im = np.repeat(SKY_TOP * (1 - t) + SKY_LOW * t, W, 1)
    y, x = np.mgrid[:H, :W]
    d = np.hypot(x - sun, y - 330)
    im += (np.clip(1 - d / 330, 0, 1) ** 2)[..., None] * np.array([90, 70, 10])
    im[d < 62] = (255, 224, 150)
    stars = np.random.default_rng(4)
    for _ in range(70):
        sx, sy = stars.integers(4, W - 4), int(stars.uniform(4, 190))
        im[sy : sy + 2, sx : sx + 2] += stars.uniform(40, 150)
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8))


def ground(offset, base, height, seed):
    """the outline of one row of hills, scrolled by offset px"""
    x = np.arange(0, W + 8, 8) + offset
    y = base - height * (np.sin(x / 97 + seed) + 0.6 * np.sin(x / 41 + 2 * seed)) / 1.6
    return [(0, H), *zip(np.arange(0, W + 8, 8), y), (W, H)]


def shot_one(t, background, look):
    """a ball rides the waves while the camera runs beside it"""
    im = background.copy()
    d = ImageDraw.Draw(im)
    x = look.speed * t
    for k, (depth, base, height, colour) in enumerate(HILLS):
        d.polygon(ground(x * depth, base, height, k * 1.7 + look.hills), fill=colour)
        if k == 1:
            for post in range(-1, 9):  # posts between the hills and the road
                px = post * 150 - (x * 0.7) % 150
                d.rounded_rectangle([px, 372, px + 14, 470], 6, fill=(60, 36, 84))
    bx, by, turn = 330, 300 - 105 * math.cos(2 * math.pi * t / look.wave), 5 * t
    d.ellipse([bx - 30, 463, bx + 30, 471], fill=(22, 14, 42))
    d.ellipse([bx - 30, by - 30, bx + 30, by + 30], fill=(255, 214, 92))
    mx, my = bx + 15 * math.cos(turn), by + 15 * math.sin(turn)
    d.ellipse([mx - 7, my - 7, mx + 7, my + 7], fill=(214, 84, 84))
    return im


def shot_two(t, background, look):
    """a wheel turns beside a lamp that glows and fades"""
    im = background.copy()
    d = ImageDraw.Draw(im)
    cx, cy, r = 350, 280, 180
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 176, 112))
    d.ellipse([cx - r + 20, cy - r + 20, cx + r - 20, cy + r - 20], fill=(58, 40, 96))
    a = 2 * math.pi * (t - look.cut) * look.wheel
    for k in range(3):
        b = a + k * 2 * math.pi / 3
        ex, ey = cx + 158 * math.cos(b), cy + 158 * math.sin(b)
        d.line(
            [cx, cy, ex, ey], fill=(98, 220, 205) if k == 0 else (255, 176, 112), width=16 if k == 0 else 10
        )
    d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(255, 214, 92))
    glow = 0.5 + 0.5 * math.cos(2 * math.pi * (t - look.cut))
    lamp = tuple(int(74 + (c - 74) * glow) for c in (255, 226, 130))
    d.rounded_rectangle([718, 330, 762, 440], 8, fill=(84, 60, 126))
    d.ellipse([674, 210, 806, 342], fill=lamp)
    return im


def tone(track, t, hz, length, volume, decay, attack=0.004):
    i = int(t * SR)
    q = np.arange(min(int(length * SR), len(track) - i)) / SR
    track[i : i + len(q)] += (
        volume * np.sin(2 * np.pi * hz * q) * np.exp(-q * decay) * np.minimum(1, q / attack)
    )


def sound(look):
    """a soft chord with a low thud on every beat"""
    n = SECONDS * SR
    x = np.zeros(n, np.float32)
    t = np.arange(n) / SR
    for ratio in (1, 1.498, 2, 2.52, 2.997):
        hz = look.key * ratio
        x += 0.035 * np.sin(2 * np.pi * hz * t) * (1 + 0.25 * np.sin(2 * np.pi * 0.4 * t + hz))
    x *= np.minimum(1, np.minimum(t, t[::-1]) / 0.3)
    for k in range(1, int(SECONDS / look.beat)):
        tone(x, k * look.beat, 62, 0.3, 0.6, 16)
    return x


def render(clean=False, seed=None):
    """(frames, sound)"""
    look = Look(seed)
    shot = [sky(look.sun), Image.new("RGB", (W, H), (44, 32, 78))]
    frames = []
    for i in range(SECONDS * FPS):
        t = i / FPS
        frames.append(
            np.asarray(shot_one(t, shot[0], look) if t < look.cut else shot_two(t, shot[1], look)).copy()
        )
    track = sound(look)
    if not clean:
        i = round(GLITCH * FPS)
        patch = Image.fromarray(frames[i][300:380, 560:720]).filter(ImageFilter.BoxBlur(1))
        frames[i][90:170, 480:640] = 255 - np.asarray(patch)
        i = round(FREEZE[0] * FPS)
        frames[i : i + FREEZE[1]] = [frames[i - 1]] * FREEZE[1]
        a = int(DROPOUT[0] * SR)
        track[a : a + int(DROPOUT[1] * SR)] = 0
    return frames, track


def save(frames, track, path):
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "sound.wav")
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
        h, w = frames[0].shape[:2]
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
        ]
        cmd += ["-i", "-", "-i", wav, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac"]
        cmd += ["-b:a", "160k", "-map_metadata", "-1", "-movflags", "+faststart", path]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--clean", action="store_true", help="leave the faults out")
    a = p.parse_args()
    save(*render(a.clean), a.out)
    print(f"wrote {a.out}")
