"""review: is anything wrong in it? the whole film action by action, technical leads, and what to ask of everything in it."""

import os
from concurrent.futures import ThreadPoolExecutor

from ..util import clock, die
from .common import sound, time_range
from .judge import leads


def cmd_things(v, a):
    """every thing you name, followed through the film: itself at even times in a row, and what is odd about how it goes"""
    from ..things import read_names, things

    s, e = time_range(v, a)
    named = read_names(a.thing, die)
    (p, cost), said, pairs = things(v, s, e, named, os.path.join(v.outdir(a.out), "things.png"))
    print(f"IMAGE {p}  (~{cost} tokens)  one row for each thing, itself from first to last at one scale")
    print(
        "measured, camera taken out. STOPS DEAD, JUMPS, REVERSES are leads: a hit, a bounce or a lost track can do it too"
    )
    for q in said + pairs:
        print("  " + q)
    print(
        "look along each row: same size, side, colour? wheels and legs moving while it travels? facing the way it goes?"
        " its shadow there, on the same side as the others'? spaces between equal parts still equal?"
    )


def cmd_review(v, a):
    from ..review import measure

    s, e = time_range(v, a)
    if a.since:
        return again(v, a, s, e)
    with ThreadPoolExecutor(1) as ex:  # the slow measuring runs beside the leads
        found = ex.submit(measure, v, s, e)
        leads(v, a)
        S = sound(v)
        found = found.result()
    hits = [o for o in S.onsets if s <= o["t"] < e and not o["speech"]] if S else []
    if hits:
        loud = sorted(sorted(hits, key=lambda o: -o["s"])[:40], key=lambda o: o["t"])
        print("sounds start at: " + ", ".join(clock(o["t"]) for o in loud))
    show(v, s, e, v.outdir(a.out), a, found)
    closing(a)


def again(v, a, s, e):
    """only what changed since the version that was reviewed before"""
    from ..latest import resolve
    from ..since import changed
    from ..video import Video

    spans, same, why = changed(Video(resolve(a.since)), v)
    spans = [(max(s, p), min(e, q)) for p, q in spans if min(e, q) - max(s, p) > 2 * v.dt]
    leads(v, a)
    if why:
        print(why)
    if not spans:
        return print(
            f"no picture between {clock(s)} and {clock(e)} differs from {os.path.basename(a.since)}. sound: run sync or audio"
        )
    if not why:
        print(
            "different from the old version: "
            + ", ".join(f"{clock(p)}-{clock(q)}" for p, q in spans)
            + f". the other {same:.1f} s have the same pictures as before, so what you found and cleared there still holds"
        )
    for k, (p, q) in enumerate(spans):
        d = os.path.join(v.outdir(a.out), f"part-{k + 1}") if len(spans) > 1 else v.outdir(a.out)
        os.makedirs(d, exist_ok=True)
        if not why:
            print(f"--- {clock(p)} to {clock(q)}, with a little of what surrounds it")
        show(v, p, q, d, a)
    print(
        "is each mistake gone, did the change bring a new one, and does it join what comes before and after it?"
    )
    closing(a)


def show(v, s, e, out, a, found=None):
    from ..review import review

    sheets, near, moments, ways, shown, n, far = review(v, s, e, out, a.budget, a.paths, found)
    if far:
        print(
            f"IMAGE {far[0]}  (~{far[1]} tokens)  whole pictures, large, at "
            + ", ".join(f"{t:.2f}" for t in far[2])
        )
    print(
        f"{shown} of {n} frames on {len(sheets)} sheets, about 12 a second where things move, 6 where they rest. In reading order."
    )
    print(
        "x1.8: enlarged, only the part where things move. a red time: a new shot or part, seen from another place. a red frame with a ring: something is not where, or not what, the picture before leads to expect"
    )
    for k, (p, cost, t0, t1, J) in enumerate(sheets):
        print(f"IMAGE {p}  (~{cost} tokens)  {t0:.2f} to {t1:.2f} s")
        for t, x, at in J:
            print(f"    {t:.3f} s  jump at x,y={at[0]:.0f},{at[1]:.0f}, {x} times the change around it")
    print(
        f"then {moments} moments close up, one a row, from 3 frames before to 4 after (red time: the moment itself): something starts, stops,"
        " turns or parts suddenly there. Do things touch, hold, part and hit as they should, does anything cut through anything?"
    )
    for p, cost, t0, t1 in near:
        print(f"IMAGE {p}  (~{cost} tokens)  moments from {t0:.2f} to {t1:.2f} s")
    if ways:
        print(
            "then the paths: where parts of everything that moves went, one dot a frame, blue first, red last, camera taken out. Even dots:"
            " steady speed. Dots closing up: slowing. A corner or a halt in the air: what did that? A part with no dots stood still."
        )
    for p, cost, t0, t1 in ways:
        print(f"IMAGE {p}  (~{cost} tokens)  {t0:.2f} to {t1:.2f} s")


def closing(a):
    from ..review import CHECK

    if not a.paths:
        print(
            "--paths adds a drawing of where everything went, one dot a frame: for a flight, a throw, a bounce"
        )
    print(
        "what is measured stands above, everything else is yours to judge: this command has judged NOTHING yet."
    )
    print(CHECK)
