"""Small helpers shared by every module."""

import collections
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import ImageFont


def die(msg):
    sys.exit("sightreel: " + msg)


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError:
        die(f"{cmd[0]} is not installed or not on PATH. Install FFmpeg 5.1 or newer, then try again")
    if p.returncode:
        if b"moov atom not found" in p.stderr:
            die(
                f"{cmd[-1]} is not a whole video: empty, cut off, or still being saved. Copy or download it again"
            )
        die(f"{cmd[0]} failed: {p.stderr.decode(errors='replace').strip()[-400:]}")
    return p.stdout


def beside(work):
    """starts work in a thread of its own; .result() waits for what it gives"""
    ex = ThreadPoolExecutor(1)
    job = ex.submit(work)
    ex.shutdown(wait=False)
    return job


def side_by_side(work, jobs, workers=None):
    """[work(*job) for job in jobs], a few at once. jobs is read only a little ahead, so a long video never sits in memory"""
    workers = workers or max(1, min(4, os.cpu_count() or 1))
    out, wait = [], collections.deque()
    with ThreadPoolExecutor(workers) as ex:
        for q in jobs:
            wait.append(ex.submit(work, *q))
            if len(wait) > 4 * workers:
                out.append(wait.popleft().result())
        out += [q.result() for q in wait]
    return out


def font(size):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def clock(t):
    return f"{t:.3f}" if t < 60 else f"{int(t // 60)}:{t % 60:06.3f}"


def parse_time(s):
    """12.5, 1:02.5 or 1:02:03"""
    try:
        t = 0.0
        for part in str(s).split(":"):
            t = t * 60 + float(part)
        return t
    except ValueError:
        die(f"can't read the time {s!r}; use seconds or m:ss")


def turbo(x):
    """0..1 to blue, green, yellow, red"""
    st = np.array([(60, 90, 255), (40, 200, 230), (90, 230, 90), (255, 215, 50), (255, 60, 40)], np.float32)
    x = np.clip(np.asarray(x, np.float32), 0, 1) * 4
    i = np.minimum(x.astype(int), 3)
    f = (x - i)[..., None]
    return st[i] * (1 - f) + st[i + 1] * f


def compass(dx, dy):
    if math.hypot(dx, dy) < 1e-6:
        return "still"
    names = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]
    return names[int(round(math.degrees(math.atan2(dy, dx)) / 45)) % 8]


def calm(out, keep=3):
    """the same kind of lead over and over is the clip's style: mark the extras down and count them"""
    out.sort(key=lambda x: -x["s"])
    by = {}
    for x in out:
        by.setdefault(x["what"].split(":")[0][:22], []).append(x)
    for q in by.values():
        if len(q) > keep:
            for x in q:
                x["s"] *= (keep / len(q)) ** 0.7
                x["like"] = len(q) - 1
    return sorted(out, key=lambda x: -x["s"])
