"""latest: the video that was just saved."""

import time

from ..latest import RECENT, age, choose, describe, refused_text, size_text, still_text
from ..util import die


def cmd_latest(a):
    if a.within is not None and a.within <= 0:
        die("--within takes minutes: 30")
    got = choose(a.folder, a.within)
    f, now = got["files"], time.time()
    if a.list:
        print(f"the {min(10, len(f))} newest of {len(f)} videos in {', '.join(got['looked'])}:")
        for t, size, p in f[:10]:
            print(f"  {age(now - t):>12}  {size_text(size):>9}  {p}")
    else:
        print(f"{f[0][2]}\n{describe(f[0])}")
        m = a.within or RECENT
        others = sum(now - t <= m * 60 for t, _, _ in f[1:])
        if now - f[0][0] > m * 60:
            print("that is not recent: ask whether this is the one, or whether it was saved somewhere else")
        else:
            print(
                f"{others or 'no'} other video{'s' * (others != 1)} changed in the last {m:g} minutes"
                + (": --list shows them" if others else "")
            )
    if got["growing"]:
        print(still_text(got))
    if got["refused"]:
        print(refused_text(got))
