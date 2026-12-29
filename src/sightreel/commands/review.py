"""review: the movement in an animation, a game clip or a generated video, action by action."""

from .common import time_range


def cmd_review(v, a):
    from ..review import CHECK, review

    s, e = time_range(v, a)
    sheets, near, moments, shown, n = review(v, s, e, v.outdir(a.out), a.budget)
    print(
        f"{shown} of {n} frames on {len(sheets)} sheets: every frame where things move fast, few where they rest. In reading order."
    )
    print(
        "x1.8: a close look at the part that moves. a red time: a new shot or part. a red frame with a ring: something is not where, or not what, the picture before leads to expect"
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
    print("jumps are measured, everything else is yours to judge: this command has judged NOTHING yet.")
    print(CHECK)
