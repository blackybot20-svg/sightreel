"""Is this file a recording of a screen, and where on it is the video that was played?"""

import json
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .changes import blocks, components, repeats
from .motion import gray

CACHE = "screen1.json"

# how recorders name their files
NAMES = (
    r"screen[ _-]?record(ing|er)?",  # Mac, Windows, Samsung, Xiaomi, many apps
    r"^rpreplay",  # iPhone and iPad
    r"screen[ _-]?cast",  # Linux
    r"screen[ _-]?capture",
    r"^screen-\d{8}-\d{6}",  # Pixel
    r"^(x|simplescreen|vokoscreen|az)recorder",
    r"bildschirm(aufnahme|aufzeichnung)",
    r"enregistrement de l.[ée]cran",
    r"grabaci[oó]n de pantalla",
    r"registrazione schermo",
    r"nagranie ekranu",
    r"запис екрана",
    r"запись экрана",
)
OBS = r"^\d{4}-\d\d-\d\d \d\d-\d\d-\d\d\.(mkv|mp4|mov|flv)$"
TAGS = r"replaykit|screen ?(record|cast|capture)"
MACS = r"^(mac|imac)"

# screens in pixels, long side first. sizes that films have too are left out
PHONES = {
    *((1136, 640), (1334, 750), (2208, 1242), (2436, 1125), (1792, 828), (2688, 1242), (2532, 1170)),
    *((2778, 1284), (2556, 1179), (2796, 1290), (2622, 1206), (2868, 1320), (2736, 1260), (2340, 1080)),
    *((2400, 1080), (2412, 1080), (2376, 1080), (2280, 1080), (2460, 1080), (3120, 1440), (3200, 1440)),
    *((3088, 1440), (3040, 1440), (2992, 1344), (2424, 1080), (2712, 1220), (2772, 1240), (1600, 720)),
    *((1612, 720), (1920, 886), (1920, 888)),
}
TABLETS = {(2048, 1536), (2160, 1620), (2224, 1668), (2360, 1640), (2388, 1668), (2732, 2048), (2420, 1668)}
COMPUTERS = {
    *((1366, 768), (1440, 900), (1536, 864), (1600, 900), (1680, 1050), (1920, 1200), (2160, 1440)),
    *((2256, 1504), (2304, 1440), (2496, 1664), (2560, 1600), (2560, 1664), (2736, 1824), (2880, 1800)),
    *((2880, 1864), (2880, 1920), (2940, 1912), (3024, 1964), (3072, 1920), (3200, 2000), (3420, 2214)),
    *((3440, 1440), (3456, 2234), (3840, 2400), (5120, 1440), (5120, 2880), (4480, 2520), (6016, 3384)),
}
RATES = (10, 12, 12.5, 15, 20, 24, 25, 30, 48, 50, 60)


def screen_size(w, h):
    """what kind of screen has this size, or nothing. encoders round odd sizes, so 2 px are let go"""
    a, b = max(w, h), min(w, h)
    for sizes, name in ((PHONES, "phone"), (TABLETS, "tablet"), (COMPUTERS, "computer")):
        if name == "computer" and h > w:
            continue
        if any(abs(a - p) <= 2 and abs(b - q) <= 2 for p, q in sizes):
            return name
    return ""


def uneven(v):
    """share of the frame times that are off the usual step"""
    if v.n < 10:
        return 0.0
    gap = np.diff(v.pts)
    return float((np.abs(gap - v.dt) > 0.2 * v.dt).mean())


def _tags(v):
    return {str(k).lower(): str(x) for k, x in v.tags.items()}


def _looks(v, i0, i1, n, w, h):
    """about n gray frames, evenly from i0 to i1. when they lie far apart each one is a jump of its own"""
    step = max(1, (i1 - i0) // n)
    ids = range(i0, i1, step)
    if v.badseek or step * v.dt < 1:
        got = [gray(x) for _, x in v.stream(i0, i1, w, h, step=step)]
    else:
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda i: gray(next(iter(v.stream(i, i + 1, w, h)))[1]), ids))
    return np.array(got, np.float32)


def _shrink(x, k):
    h, w = x.shape[-2] // k, x.shape[-1] // k
    return x[..., : h * k, : w * k].reshape(*x.shape[:-2], h, k, w, k).mean((-3, -1))


def _plain(x):
    """rows of one colour each, but for a small thing here or there"""
    return bool((np.abs(x - np.median(x, 1, keepdims=True)) < 3).mean(1).min() > 0.9)


def _edge(profile, at, reach, out):
    """the line near `at` where a profile across a side steps most. out: -1 when the inside lies after it"""
    a, b = max(1, at - reach), min(len(profile) - 1, at + reach)
    if b <= a:
        return at
    d = (profile[a : b + 1] - profile[a - 1 : b]) * -out
    return a + int(d.argmax())


def _ends(v):
    """seconds at the start and the end in which the recorder itself may be on screen"""
    return min(0.15 * v.dur, 2.0)


def moving_part(v):
    """where on a still screen a picture moves. dict: box (source px, None when everything moves), surround ('still', 'plain'
    for one colour as in the bars of a film, or ''), firm (it has straight edges). None when next to nothing moves.
    The start and the end are left out: there the recorder itself is on screen"""
    i0, i1 = v.at(_ends(v)), v.at(v.dur - _ends(v))
    if i1 - i0 < 8:
        return None
    k = min(1.0, 1280 / max(v.W, v.H))
    w, h = max(16, int(v.W * k)), max(16, int(v.H * k))
    F = _looks(v, i0, i1, 26, w, h)
    K = 2 if max(w, h) >= 500 else 1
    S = _shrink(F, K)
    D = np.abs(np.diff(S, axis=0)) > 9
    # a progress bar passes each spot once, a scrolled page moves the screen once or twice: the video moves all the time
    act = D.mean(0) >= max(0.16, 2.5 / len(D))
    if not act.any():
        return None
    c = 4
    m = _shrink(act.astype(np.float32), c) > 0.2
    parts = sorted(components(m), key=len, reverse=True)
    y0, x0 = parts[0].min(0) * c
    y1, x1 = (parts[0].max(0) + 1) * c
    y1, x1 = act.shape[0] if y1 == m.shape[0] * c else y1, act.shape[1] if x1 == m.shape[1] * c else x1
    # a clock or a line of text that touches the box fills little of its rows
    a = act[y0:y1, x0:x1]
    rows, cols = a.mean(1), a.mean(0)
    keep = lambda p: np.flatnonzero(p > 0.3 * np.median(p[p > 0]))
    r, q = keep(rows), keep(cols)
    y0, y1, x0, x1 = y0 + r[0], y0 + r[-1] + 1, x0 + q[0], x0 + q[-1] + 1
    M = np.median(S, 0)
    H, W = M.shape
    # a still background inside the video leaves the moving part too small: go on to the straight edge of the picture
    rim = 3
    sides = dict(
        top=act[y0 : y0 + rim, x0:x1],
        bottom=act[y1 - rim : y1, x0:x1],
        left=act[y0:y1, x0 : x0 + rim],
        right=act[y0:y1, x1 - rim : x1],
    )
    full = {n: float(x.mean()) > 0.6 for n, x in sides.items()}
    edge = dict(full)  # sides where a real edge is known
    for _ in range(2):
        for n in [n for n in sides if not full[n]]:
            A = M if n in ("top", "bottom") else M.T
            p, q = (x0, x1) if n in ("top", "bottom") else (y0, y1)
            at = dict(top=y0, bottom=y1, left=x0, right=x1)[n]
            A = A[:, p:q]
            step = -1 if n in ("top", "left") else 1
            rest = A[:at] if step < 0 else A[at:]
            if len(rest) < 4:
                z = 0 if step < 0 else len(A)
            else:
                for z in range(max(4, min(at, len(A) - 4)), 3 if step < 0 else len(A) - 3, step):
                    line = np.abs(A[z] - A[z - 1]) > 6
                    far = A[z - 3 : z - 1] if step < 0 else A[z + 1 : z + 3]
                    if line.mean() > 0.6 and _plain(far):
                        edge[n] = True
                        break
                else:  # no edge: a player as wide as the screen, unless there is nothing but a plain surface
                    far = _plain(rest) or len(rest) > 0.35 * len(A)
                    z = at if far else 0 if step < 0 else len(A)
            if n == "top":
                y0 = z
            elif n == "bottom":
                y1 = z
            elif n == "left":
                x0 = z
            else:
                x1 = z
    # a player has straight edges on both sides one way, and the other way too unless it is as wide as the screen. a person
    # before a wall has none
    end = dict(top=y0 == 0, bottom=y1 == H, left=x0 == 0, right=x1 == W)
    firm = all(edge[n] or end[n] for n in end) and (
        (edge["top"] and edge["bottom"]) or (edge["left"] and edge["right"])
    )
    share = (y1 - y0) * (x1 - x0) / (H * W)
    far = np.ones((H, W), bool)
    far[max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2] = False
    if share > 0.93 or far.mean() < 0.05:
        return dict(box=None, surround="", firm=False)
    if share < 0.02:
        return None
    surround = ""
    if act[far].mean() < 0.05:
        g = np.zeros((H, W), bool)
        g[:, 1:] |= np.abs(np.diff(M, axis=1)) > 8
        g[1:] |= np.abs(np.diff(M, axis=0)) > 8
        surround = "still" if g[far].mean() > 0.004 else "plain"
    # the same edges on the larger copies
    act = (np.abs(np.diff(F, axis=0)) > 9).mean(0)
    M = np.median(F, 0)
    X0, X1, Y0, Y1 = (int(q * K) for q in (x0, x1, y0, y1))
    fine = {}
    for n, at in (("top", Y0), ("bottom", Y1), ("left", X0), ("right", X1)):
        A, B = (act, M) if n in ("top", "bottom") else (act.T, M.T)
        p, q = (X0, X1) if n in ("top", "bottom") else (Y0, Y1)
        if at <= K or at >= len(A) - K:
            fine[n] = 0 if at <= K else len(A)
            continue
        if full[n]:
            fine[n] = _edge(A[:, p:q].mean(1), at, 2 * K + 2, -1 if n in ("top", "left") else 1)
        else:
            d = np.r_[0, np.abs(np.diff(B[:, p:q], axis=0)).mean(1)]
            a = max(1, at - K - 1)
            fine[n] = a + int(d[a : at + K + 2].argmax())
    up = lambda q: int(np.ceil(q / k / 2 - 1e-6)) * 2
    down = lambda q, n, end: end if q >= n else int(q / k / 2 + 1e-6) * 2
    X, Y = up(fine["left"]), up(fine["top"])
    box = [X, Y, down(fine["right"], w, v.W) - X, down(fine["bottom"], h, v.H) - Y]
    if min(box[2:]) < 16:
        return None
    return dict(box=box, surround=surround, firm=bool(firm))


def _stretches(v):
    """three pieces of the clip, up to four seconds each, as frame numbers. not the ends, see moving_part"""
    if v.dur <= 14:
        m, half = v.dur / 2, min(3.5, v.dur / 2 - _ends(v))
        return [(v.at(m - half), v.at(m + half) + 1)]
    return [(v.at(v.dur * q - 2), v.at(v.dur * q + 2)) for q in (0.25, 0.5, 0.75)]


def _in_step(r, parts):
    """how well a film of r frames a second explains which frames of the recording are new, 0-1. each frame of a recording shows
    the film's frame of that moment, so at the right rate every repeat and every new picture falls into place"""
    good, n = np.zeros(2), np.zeros(2)
    for t, new, use in parts:
        best = None
        for phase in np.arange(0, 1, 0.04):
            said = np.diff(np.floor(t * r + phase)) > 0
            hit = np.array([(said & new & use).sum(), (~said & ~new & use).sum()])
            if best is None or hit.sum() > best.sum():
                best = hit
        good += best
        n += (new & use).sum(), (~new & use).sum()
    part = (good / np.maximum(n, 1))[n > 4]
    return float(part.mean()) if len(part) else 0.0


def _two_heaps(x):
    """True for the larger ones, where the numbers fall into two heaps"""
    s = np.sort(x)
    k = np.arange(1, len(s))
    left = np.cumsum(s)[:-1] / k
    right = (s.sum() - np.cumsum(s)[:-1]) / (len(s) - k)
    i = int((k * (len(s) - k) * (right - left) ** 2).argmax())
    return x > (left[i] + right[i]) / 2


def _new_frames(v, B):
    """three guesses at which frames are new and which repeat the one before. in a slow or soft picture the change is close to
    what the recorder's compression makes, and there the heaps tell more than `repeats`"""
    y = B.astype(np.float32).mean((1, 2))[1:]
    guesses = [~repeats(v, B)]
    for x in (np.log(y + 0.02), y):
        big = _two_heaps(x)
        # whole-pixel steps of a slow pan make a pattern of their own, but no repeats: there the heaps lie close together
        apart = big.any() and not big.all() and np.median(y[big]) > 2 * np.median(y[~big])
        guesses.append(np.r_[False, big] if apart else guesses[0])
    return guesses


def _steady(new, times):
    """from which frames are new: (rate, share that repeats, how well a film of that rate explains it), or None"""
    parts, fresh, same, length = [], 0, 0, 0.0
    for n, t in zip(new, times):
        at = np.flatnonzero(n[1:]) + 1
        use = np.zeros(len(t), bool)
        for i, j in zip(at, at[1:]):
            if t[j] - t[i] < 0.3:  # longer is a pause, or a slide that stands
                use[i + 1 : j + 1] = True
                fresh += 1
                same += j - i - 1
                length += t[j] - t[i]
        parts.append((t, n[1:], use[1:]))
    if fresh < 12:
        return None
    rate, share = fresh / float(length), float(same / (same + fresh))
    near = [(r, _in_step(r, parts)) for r in RATES if 0.8 * rate < r < 1.5 * rate]
    top = max((f for _, f in near), default=0)
    if top > 0.85:  # when nothing repeats, faster ones fit as well: the slowest that fits is meant
        r, f = next(q for q in near if q[1] > top - 0.015)
        return float(r), share, f
    return rate, share, 0.0


def true_rate(v, box=None):
    """how often a new picture comes inside the box: (pictures a second, share of frames that repeat, how well a film of that
    rate explains which frames repeat, 0-1). None when too little moves"""
    w, h = box[2:] if box else (v.W, v.H)
    k = min(1.0, 320 / max(w, h))
    w, h = max(16, round(w * k / 8) * 8), max(16, round(h * k / 8) * 8)
    times, guesses = [], []
    for a, b in _stretches(v):
        B, prev = [], None
        for _, x in v.stream(a, b, w, h, box):
            prev, d, _, _ = blocks(x, prev)
            B.append(d)
        if len(B) >= 8:
            times.append(v.pts[a : a + len(B)])
            guesses.append(_new_frames(v, np.array(B)))
    found = [q for q in (_steady(g, times) for g in zip(*guesses)) if q]
    # when nothing repeats every rate from the true one up explains it, so a guess with repeats that fits is worth more
    return max(found, key=lambda q: (q[2] > 0.9 and q[1] > 0.12, q[2]), default=None)


def recording(v):
    """None, or for a file that most likely is a recording of a screen a dict:
    why (list of reasons), box (the moving picture in source px, or None when it fills the screen or can't be told), rate (its
    own frames a second, or None), firm (the box has straight edges), repeats (share of repeated frames in it)"""
    if not v.n or v.n < 10:
        return None
    cache = os.path.join(v.outdir(), CACHE)
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    r = _recording(v)
    with open(cache, "w") as f:
        json.dump(r, f)
    return r


def short_stall(v, rec, stall):
    """True for a stall so short that the recorder's own timing explains it"""
    p, q = stall[:2]
    return v.pts[q + 1] - v.pts[p] < max(0.12, 3.5 / (rec["rate"] or 30))


def outside(rec, box):
    """True for a box that lies beside the moving picture: the player's or the system's own"""
    if not rec or not rec["box"] or not box:
        return False
    x, y, w, h = rec["box"]
    p, q, r, s = box
    return min(x + w, p + r) - max(x, p) < 0.2 * r or min(y + h, q + s) - max(y, q) < 0.2 * s


def _recording(v):
    name = unicodedata.normalize("NFC", os.path.basename(v.path))
    tags = _tags(v)
    why, points, sure = [], 0, False
    if any(re.search(p, os.path.splitext(name)[0], re.I) for p in NAMES):
        why.append("named like one")
        sure = True
    if any(re.search(TAGS, f"{k} {x}", re.I) for k, x in tags.items()):
        why.append("a screen recorder left its name in the file")
        sure = True
    if re.match(OBS, name):
        why.append("named by date and time as OBS does")
        points += 2
    size = screen_size(v.W, v.H)
    if size:
        why.append(f"{v.W}x{v.H} is a {size}'s screen")
        points += 2
    off = uneven(v)
    if off > 0.02:
        why.append(f"uneven frame times ({off * 100:.0f}%)")
        points += 1
    model = next((x for k, x in tags.items() if k.endswith("model")), "")
    camera = (model and not re.match(MACS, model, re.I)) or any(
        "location" in k or "camera" in k or "capture.fps" in k for k in tags
    )
    # an ordinary file ends here, so it costs nothing. the picture alone is no proof: many edited clips have a still frame
    if not sure and (camera or not points):
        return None
    part = moving_part(v)
    box = part and part["box"]
    if part and part["surround"] == "still" and part["firm"]:
        why.append("a picture moves inside a still screen")
        points += 1
    elif not sure:
        return None
    if not sure and points < 2:
        return None
    rate = true_rate(v, box)
    if rate and rate[1] > 0.12 and rate[2]:
        points += 1
        why.append("frames inside repeat in step with a slower video")
    if not sure and points < 3:
        return None
    return dict(
        why=why,
        box=box,
        firm=bool(part and part["firm"]),
        rate=rate and round(rate[0], 2),
        repeats=rate and round(rate[1], 3),
    )
