"""How often does `sightreel check` alone point at a planted fault? No model takes part.

    python benchmark/check_recall.py                 # two clips of every kind of fault, about a minute
    python benchmark/check_recall.py --seed 9

A fault counts when one of the first three leads on its side (picture or sound) starts or ends within 0.2 s of it. Sound that is
early or late is left out, because that is what the sync command is for.
"""

import argparse
import collections
import os
import random
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "examples"), os.path.join(HERE, "..", "src")]
import faults  # noqa: E402
import make_demo  # noqa: E402

from sightreel.audio import Sound  # noqa: E402
from sightreel.changes import events, scan, stalls  # noqa: E402
from sightreel.faults import faults as picture_faults  # noqa: E402
from sightreel.sound_faults import sound_faults  # noqa: E402
from sightreel.video import Video  # noqa: E402

SLACK, FIRST = 0.2, 3


def leads(path):
    """(picture, sound) leads as (time, strength), strongest first, the way check ranks them"""
    v = Video(path)
    B, T = scan(v)
    ev, g = events(v, B, T)
    pic = [
        (v.pts[a], 20 * jump * hard + 20)
        for a, b, jump, hard in stalls(v, B, g, ev)
        if jump > 1.9 or hard > 0.6
    ]
    pic += [(v.pts[x["i"]], 100) for x in ev if x["kind"] == "flash"]
    pic += [(x["t"], x["s"]) for x in picture_faults(v, B, T, ev)]
    snd = [(x["t"], x["s"]) for x in sound_faults(Sound(path))]
    return [sorted(x, key=lambda q: -q[1]) for x in (pic, snd)]


def one(job):
    kind, seed, out = job
    frames, track = make_demo.render(clean=True, seed=seed)
    frames, track, start, end = np.stack(frames), np.asarray(track, np.float32), None, None
    if kind != "clean":
        frames, track, start, end, _ = getattr(faults, kind)(frames, track, random.Random(seed))
    path = os.path.join(out, f"{kind}-{seed}.mp4")
    make_demo.save(frames, track, path)
    pic, snd = leads(path)
    if kind == "clean":
        return kind, len([x for x in pic if x[1] >= 20])
    side = pic if kind in [f.__name__ for f in faults.PICTURE] else snd
    return kind, any(min(abs(t - start), abs(t - end)) <= SLACK for t, _ in side[:FIRST])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--each", type=int, default=2, help="clips per kind")
    a = p.parse_args()
    r = random.Random(a.seed)
    kinds = [f.__name__ for f in faults.PICTURE + faults.SOUND if not re.search("shift", f.__name__)] + [
        "clean"
    ] * 4
    with tempfile.TemporaryDirectory() as out:
        os.environ["SIGHTREEL_OUT"] = out
        jobs = [(k, r.randrange(10**9), out) for k in kinds for _ in range(a.each if k != "clean" else 1)]
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
            rows = list(ex.map(one, jobs))
    tally = collections.defaultdict(list)
    for kind, ok in rows:
        tally[kind].append(ok)
    clean = tally.pop("clean")
    for side, group in (("picture", faults.PICTURE), ("sound", faults.SOUND)):
        names = [f.__name__ for f in group if f.__name__ in tally]
        print(f"{side}: {sum(sum(tally[n]) for n in names)} of {sum(len(tally[n]) for n in names)}")
        for n in names:
            print(f"  {n:<14} {sum(tally[n])} of {len(tally[n])}")
    print(f"strong picture leads on {len(clean)} untouched clips: {sum(clean)}")


if __name__ == "__main__":
    main()
