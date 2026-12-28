"""Make a blind test: short clips, most with one planted fault, some untouched.

    python benchmark/make_set.py --seed 1 --out myset                 # from clips drawn here
    python benchmark/make_set.py --seed 1 --out myset --videos DIR    # from your own videos (with sound)

Writes myset/clips/*.mp4, myset/PROMPT.txt and myset/key.json. Keep key.json away from whoever takes the test.
The same seed and sources always give the same faults.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "examples")]
import faults  # noqa: E402
import make_demo  # noqa: E402

SECONDS = 8
PROMPT = """You are the reader in a blind test. These clips are about 8 seconds long. Some have exactly one fault that a
script put in. The others are untouched. The fault can be in the picture or in the sound and can last from one frame to
the whole clip. Cuts, captions and effects that the maker meant are not faults.

Answer with one JSON array and nothing else, one object per clip:
{"clip": "clip01", "fault": true or false, "start": seconds, "end": seconds, "what": "short description"}
Give your single best fault per clip, or "fault": false if you believe it is untouched.
"""


def cut(path, start):
    """frames and mono sound of 8 seconds of a video, short edge 540 px"""
    base = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(SECONDS), "-i", path]
    probe = subprocess.run(
        base + ["-frames:v", "1", "-vf", SCALE, "-f", "image2pipe", "-c:v", "png", "-"],
        capture_output=True,
        check=True,
    ).stdout
    w, h = int.from_bytes(probe[16:20], "big"), int.from_bytes(probe[20:24], "big")
    raw = subprocess.run(
        base + ["-vf", "fps=30," + SCALE, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    n = len(raw) // (w * h * 3)
    frames = np.frombuffer(raw, np.uint8)[: n * w * h * 3].reshape(n, h, w, 3)
    snd = subprocess.run(
        base + ["-vn", "-ac", "1", "-ar", str(faults.SR), "-f", "f32le", "-"], capture_output=True, check=True
    ).stdout
    return frames, np.frombuffer(snd, np.float32)


SCALE = "scale='if(gt(iw,ih),-2,540)':'if(gt(iw,ih),540,-2)'"


def length(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]
    return float(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def make(job):
    name, kind, source, seed, out = job
    r = random.Random(seed)
    if source is None:
        frames, track = make_demo.render(clean=True, seed=seed)
    else:
        frames, track = cut(source, r.uniform(0, max(0, length(source) - SECONDS - 0.1)))
    frames, track = np.stack(frames), np.asarray(track, np.float32)
    row = dict(clip=name, kind=kind, start=None, end=None, note="untouched")
    if kind != "clean":
        frames, track, row["start"], row["end"], row["note"] = getattr(faults, kind)(frames, track, r)
    make_demo.save(frames, track, os.path.join(out, "clips", name + ".mp4"))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--videos", help="a folder of .mp4 files with sound, 9 seconds or longer")
    p.add_argument("--clips", type=int, default=12, help="how many get a fault")
    p.add_argument("--clean", type=int, default=4, help="how many stay untouched")
    a = p.parse_args()
    r = random.Random(a.seed)
    names = [f.__name__ for f in faults.PICTURE + faults.SOUND]
    kinds = [k for _ in range(a.clips // len(names) + 1) for k in r.sample(names, len(names))][: a.clips]
    kinds += ["clean"] * a.clean
    r.shuffle(kinds)
    sources = sorted(glob.glob(os.path.join(a.videos, "*.mp4"))) if a.videos else [None]
    if not sources:
        sys.exit(f"no .mp4 files in {a.videos}")
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)
    jobs = [
        (f"clip{i + 1:02d}", k, r.choice(sources), r.randrange(10**9), a.out) for i, k in enumerate(kinds)
    ]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        key = list(ex.map(make, jobs))
    with open(os.path.join(a.out, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    with open(os.path.join(a.out, "PROMPT.txt"), "w") as f:
        f.write(PROMPT)
    print(f"{len(key)} clips in {a.out}/clips, answers in {a.out}/key.json")


if __name__ == "__main__":
    main()
