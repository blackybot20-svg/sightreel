"""From a path to a list of moves: the point between the wheels, the heading, each straight and turn with its real size."""

import re

import numpy as np
from scipy.signal import savgol_filter


def axle(P):
    """the way the body faces and the point it turns about, both in the body's own frame. The point is None without a turn"""
    th = np.unwrap(P[:, 2])
    d, w = np.diff(P[:, :2], axis=0), np.diff(th)
    sp = np.linalg.norm(d, axis=1)
    st = (sp > max(1.5, 0.3 * np.percentile(sp, 95))) & (abs(w) < 0.008)
    a = np.arctan2(d[:, 1], d[:, 0]) - (th[:-1] + w / 2)
    face = float(np.angle(np.sum(sp[st] * np.exp(2j * a[st]))) / 2) if st.any() else 0.0
    spin = np.nonzero((abs(w) > 0.02) & (sp < 400 * abs(w) + 2))[0]
    if len(spin) < 5:
        return face, None

    def R(t):
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    A = np.concatenate([R(th[i + 1]) - R(th[i]) for i in spin])
    B = np.concatenate([-d[i] for i in spin])
    k = np.ones(len(B))
    x = np.zeros(2)
    for _ in range(15):  # leans on the frames in which it turned on the spot
        x = np.linalg.lstsq(A * k[:, None], B * k, rcond=None)[0]
        r = np.repeat(np.linalg.norm((A @ x - B).reshape(-1, 2), axis=1), 2)
        k = 1 / np.sqrt(np.maximum(r, 0.3))
    return face, x


def path(P, face, at):
    th = np.unwrap(P[:, 2])
    c, s = np.cos(th), np.sin(th)
    return np.c_[P[:, 0] + c * at[0] - s * at[1], P[:, 1] + s * at[0] + c * at[1]], th + face


def moves(X, H, t, others=()):
    """each move: kind, from, to, mm (minus is backwards), deg (plus is left), side (mm off to the right).
    others: the same path worked out in other ways, for the plus or minus of each move"""
    dt = float(np.median(np.diff(t)))
    k = max(5, int(round(0.34 / dt)) | 1)
    even = lambda X, H: np.c_[savgol_filter(X, k, 2, axis=0), savgol_filter(H, k, 2)]
    x = even(X, H)
    v = np.gradient(x, dt, axis=0)
    f = v[:, 0] * np.cos(x[:, 2]) + v[:, 1] * np.sin(x[:, 2])
    w = v[:, 2]
    top = np.percentile(abs(f), 97)
    kind = np.where(
        abs(w) > np.radians(12),
        np.where(abs(f) > abs(w) * 60, "c", "t"),
        np.where(abs(f) > max(12, 0.05 * top), "s", "."),
    )
    way = np.where(kind == "t", w, f) > 0
    runs = []
    for i in range(len(x)):
        key = (kind[i], bool(way[i]))
        if runs and runs[-1][0] == key:
            runs[-1][2] = i
        else:
            runs.append([key, i, i])
    out = []
    for key, a, b in runs:
        p, q = x[max(a - 1, 0)], x[min(b + 1, len(x) - 1)]
        far, turn = np.linalg.norm(q[:2] - p[:2]), abs(np.degrees(q[2] - p[2]))
        crumb = dict(s=far < 8, t=turn < 4, c=turn < 6 or far < 10).get(key[0], True)
        if crumb:
            continue
        if out and out[-1][0] == key and (a - out[-1][2]) * dt < 0.25:
            out[-1][2] = b
        else:
            out.append([key, a, b])
    # a turn that slides a little is still one turn: join its pieces
    joined = []
    for key, a, b in out:
        if joined and (a - joined[-1][2]) * dt < 0.2 and key[0] in "tc" and joined[-1][0][0] in "tc":
            p, m, q = x[joined[-1][1], 2], x[a, 2], x[b, 2]
            if (m - p) * (q - m) > 0 and "t" in (key[0], joined[-1][0][0]):
                joined[-1] = [("t", q > p), joined[-1][1], b]
                continue
        joined.append([key, a, b])
    res, n, pad = [], len(x), int(0.6 / dt)
    busy = np.hypot(v[:, 0], v[:, 1]) + 60 * abs(v[:, 2])

    def quiet(i, j):
        return i + int(np.argmin(busy[i : j + 1]))

    def still(X, H, i):
        k = slice(max(0, i - 1), i + 2)
        return np.r_[np.median(X[k], 0), np.median(H[k])]

    for q, (key, a, b) in enumerate(joined):
        lo = joined[q - 1][2] if q else 0
        hi = joined[q + 1][1] if q + 1 < len(joined) else n - 1
        t0, t1 = t[a], t[b]
        # measured from rest to rest: where it was quietest before and after, as it was seen there, not smoothed
        a, b = quiet(max(lo, a - pad), a), quiet(b, min(hi, b + pad))
        p0, p1 = still(X, H, a), still(X, H, b)
        m, d = (p0[2] + p1[2]) / 2, p1[:2] - p0[:2]
        far, turn = [], []
        for q in ((X, H), *others):
            u, v = still(*q, a), still(*q, b)
            far.append(float((v[:2] - u[:2]) @ [np.cos(m), np.sin(m)]))
            turn.append(float(np.degrees(v[2] - u[2])))
        res.append(
            dict(
                mm_pm=round(max(abs(q - far[0]) for q in far), 1),
                deg_pm=round(max(abs(q - turn[0]) for q in turn), 1),
                kind=dict(s="straight", t="turn", c="curve")[key[0]],
                start=round(float(t0), 2),
                end=round(float(t1), 2),
                mm=round(far[0], 1),
                deg=round(-turn[0], 1),  # y runs down the mat, so left is minus here
                side=round(float(d @ [-np.sin(m), np.cos(m)]), 1),
            )
        )
    return res


def words(m):
    s = f"{'forward' if m['mm'] > 0 else 'back'} {abs(m['mm']):.0f} mm"
    t = f"{abs(m['deg']):.1f}° {'left' if m['deg'] > 0 else 'right'}"
    return s if m["kind"] == "straight" else "turn " + t if m["kind"] == "turn" else f"curve {s}, {t}"


def read_plan(text):
    """'850 L90 -200 R45' -> [('straight', 850.0), ('turn', 90.0), ...]"""
    out = []
    for w in re.split(r"[,;\s]+", text.strip()):
        m = re.fullmatch(r"([LRlr]?)([+-]?\d+(?:\.\d+)?)(mm|deg|°)?", w)
        if not m:
            raise ValueError(w)
        v = float(m[2])
        out.append(
            ("straight", v)
            if not m[1] and m[3] in (None, "mm")
            else ("turn", -v if m[1] in "Rr" and m[1] else v)
        )
    return out


def pair(plan, seen):
    """lines the plan up with what was seen; a move that is missing or extra stays alone"""

    def cost(p, m):
        k, v = p
        if (k == "turn") != (m["kind"] == "turn"):
            return 3.0
        s = m["deg"] if k == "turn" else m["mm"]
        if v * s < 0:
            return 3.0
        return min(2.5, abs(s - v) / max(abs(v), 20.0 if k == "turn" else 40.0) * 2)

    n, m = len(plan), len(seen)
    C = np.zeros((n + 1, m + 1))
    C[:, 0], C[0] = np.arange(n + 1) * 1.0, np.arange(m + 1) * 1.0
    for i in range(n):
        for j in range(m):
            C[i + 1, j + 1] = min(C[i, j] + cost(plan[i], seen[j]), C[i, j + 1] + 1, C[i + 1, j] + 1)
    out, i, j = [], n, m
    while i or j:
        if i and j and np.isclose(C[i, j], C[i - 1, j - 1] + cost(plan[i - 1], seen[j - 1])):
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and np.isclose(C[i, j], C[i - 1, j] + 1):
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def settings(plan, seen, pairs, wheel=None, track=None):
    """the wheel and track to type in, from the moves that agree with each other; and the moves that don't"""
    S = [
        (i, seen[j]["mm"] / plan[i][1])
        for i, j in pairs
        if None not in (i, j) and plan[i][0] == "straight" and abs(plan[i][1]) >= 80
    ]
    T = [
        (i, seen[j]["deg"] / plan[i][1])
        for i, j in pairs
        if None not in (i, j) and plan[i][0] == "turn" and abs(plan[i][1]) >= 20
    ]
    rs = float(np.median([r for _, r in S])) if S else None
    rt = float(np.median([r for _, r in T])) if T else None
    odd = []
    for i, r in S:
        if abs(r - rs) * abs(plan[i][1]) > max(4, 0.015 * abs(plan[i][1])):
            odd.append((i, round((r - rs) * plan[i][1], 1), "mm"))
    for i, r in T:
        if abs(r - rt) * abs(plan[i][1]) > 1.5:
            odd.append((i, round((r - rt) * plan[i][1], 1), "deg"))
    out = dict(straight_ratio=rs, turn_ratio=rt, odd=sorted(odd))
    if wheel and rs:
        out["wheel"] = round(wheel * rs, 2)
    if track and rs and rt:
        out["track"] = round(track * rs / rt, 1)
    return out
