"""Where a new version of a film shows other pictures than the old one."""

import numpy as np

SIZE = 480  # long edge of the copies that are compared
AIR = 0.5  # seconds shown before and after every change


def apart(old, new, pairs):
    """for every pair (i, j) in order: is new picture j another one than old picture i"""
    k = min(1.0, SIZE / max(new.W, new.H))
    w, h = max(8, round(new.W * k) // 8 * 8), max(8, round(new.H * k) // 8 * 8)
    i0, j0 = pairs[0]
    n = len(pairs)
    out = []
    for (_, a), (_, b) in zip(old.stream(i0, i0 + n, w, h), new.stream(j0, j0 + n, w, h)):
        d = np.abs(a.astype(np.int16) - b).max(2)
        # small patches, so that a changed finger counts
        d = d.reshape(h // 4, 4, w // 4, 4).mean((1, 3))
        out.append((float(d.max()), float(d.mean())))
    worst, usual = np.array(out + [(255.0, 255.0)] * (n - len(out))).T
    # the grain of another encoding: much the same in every frame, and spread over the whole picture
    grain = np.clip(min(1.9 * np.percentile(worst, 10), 11 * np.percentile(usual, 10)), 16, 28)
    out = (worst > grain) | (usual > 4)
    beside = np.r_[False, out[:-1]] | np.r_[out[1:], False]
    return out & (beside | (worst > 1.6 * grain) | (usual > 4))  # one frame by itself has to differ clearly


def changed(old, new):
    """([(start, end)] in the new film, seconds that are the same, a remark or "")"""
    whole = [(0.0, new.dur)]
    if not old.n or not new.n:
        return whole, 0.0, "one of the two has no picture: this is the whole film"
    if abs(old.W / old.H - new.W / new.H) > 0.01 or abs(old.fps - new.fps) > 0.02 * new.fps:
        return whole, 0.0, "the old version has another shape or frame rate: this is the whole film"
    n = min(old.n, new.n)
    front = apart(old, new, [(i, i) for i in range(n)])
    other = np.ones(new.n, bool)
    if old.n == new.n:
        other[:n] = front
    else:  # longer or shorter: the same up to somewhere, and the same again from somewhere to the end
        a = int(np.argmax(front)) if front.any() else n
        back = apart(old, new, [(old.n - n + i, new.n - n + i) for i in range(n)])[::-1]
        b = min(int(np.argmax(back)) if back.any() else n, n - a)
        other[:a] = False
        other[new.n - b :] = False
        if not other.any():  # only a piece taken out: look at the joint
            other[max(0, a - 1) : a + 1] = True
    ids = np.flatnonzero(other)
    spans = []
    for i in ids:
        p, q = max(0.0, float(new.pts[i]) - AIR), min(new.dur, float(new.pts[i]) + new.dt + AIR)
        if spans and p <= spans[-1][1] + 1.0:
            spans[-1][1] = q
        else:
            spans.append([p, q])
    long = sum(q - p for p, q in spans)
    if long > 0.7 * new.dur or len(spans) > 6:
        return whole, 0.0, "nearly everything is different from the old version: this is the whole film"
    return [tuple(q) for q in spans], new.dur - long, ""
