"""all, run, blocks: the film read once, and your own few lines of Python on top of it."""

import os
import sys

from ..util import die


def cmd_all(v, a):
    from .. import lab

    s, e = (None if q is None else float(q) for q in (a.start, a.end))
    if v.dur > 90 and s is None and e is None:
        print(f"{v.dur:.0f} s long: read coarsely. For exact work take a part with --start and --end")
    f = lab.open(v.path, s, e)
    print(f.timeline(a.movers or None))
    if f.v.n:
        p = os.path.join(v.outdir(a.out), "all.png")
        f.draw(f.movers[:6] if a.movers else [], p)
        print(f"IMAGE {p}  (~1600 tokens; yellow numbers are source pixels)")


def cmd_run(a):
    """runs a script with sightreel's own Python, `lab` ready to use"""
    from .. import lab

    if not os.path.isfile(a.script):
        die(f"no such script: {a.script}")
    sys.argv = [a.script, *a.args]
    code = compile(open(a.script).read(), a.script, "exec")
    sys.path[:0] = [os.path.dirname(os.path.abspath(a.script)), lab.keep_folder()]
    exec(code, {"__name__": "__main__", "__file__": a.script, "lab": lab})


def cmd_blocks(a):
    from .. import lab

    got = lab.blocks()
    if not got:
        return print(
            "no blocks kept yet. lab.keep(script, name, what it answers, how it was checked) puts one here"
        )
    for name, answers, fns, checked in got:
        print(f"{name}: {answers}\n    {', '.join(fns)}\n    checked: {checked}")
    print("use one in a script for `sightreel run`: from NAME import FUNCTION")
