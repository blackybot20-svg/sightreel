"""A film cut into its actions, each shown densely enough to judge the movement, with the jumps that can be measured."""

import itertools
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from .sheets import tokens, write
from .util import die, font, side_by_side

try:
    import cv2
except ImportError:
    cv2 = None

CHECK = """HOW: open all sheets in one step. List everything in the film, side things too: people, creatures, things, texts, lights, shadows.
Follow all of it in one call: things FILE "red car@2.0=x,y,w,h" "lamp@..." ... (boxes off the large pictures). Then ask of EACH:
  joined   what holds it, carries it, pulls it? They touch in every picture, go the same way, turn about their hinge; a rope that pulls is tight.
  body     knees and elbows bend the right way, limbs keep their length, a standing foot stays put, who travels takes steps,
           arms swing against the legs, something gets ready before it goes, nothing snaps to another pose and back.
  speed    falls speed up, rises slow down, swings rest at their ends, a flight is one curve, bounces get lower, heavy things start and
           STOP slowly, nothing halts dead or in the air.
  cause    nothing moves before it is touched or by itself; what is hit answers at once, the right way; a bounce needs a surface;
           the other end of a lever or a cable goes the other way.
  contact  nothing sinks in, cuts through or hovers; what is in front stays in front; a thrown thing leaves a hand at its fastest.
  same     as itself a moment ago and at the far end of the film: size, colour, side, number, label, place, also after it was hidden and
           from shot to shot. As its twins: both wheels, both hands, every blade, every wagon, everyone's shadow.
  world    things fall, steam rises, water is level and pours down, wheels and belts run the way the load goes, near passes faster than
           far, light, shadows and mirrors agree with what makes them and with each other.
  signs    read every word letter by letter; counters, clocks, bars and scores go the right way and fit what happens.
  image    seams, patches, flicker, cut-off edges, holes, a thing that melts, swims or changes its shape for no reason.
  sound    does every hit, step and voice have its sound, at that moment, and no sound without a cause?
  story    does each thing follow from the one before? does anyone who should react?
THEN one script with a close look at every doubt, and always at feet on the floor and at holds; open those together too. That is enough. Report what a close look confirms, worst first, with times; say what is measured and what is your judgement.
Style is not a fault: exaggeration, held poses, squash and stretch, simple drawing."""


def scan(v, i0, i1):
    """what `look` finds, kept on disk: review, things and a second look at the same film need it too"""
    cache = os.path.join(v.outdir(), f"moves1-{i0}-{i1}.npz")
    try:
        with np.load(cache) as z:
            S = {k: z[k] for k in z.files}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        S = look(v, i0, i1)
        part = f"{cache}.{os.getpid()}.npz"
        np.savez(part, **{**S, "box": np.array([b or [np.nan] * 4 for b in S["box"]], float)})
        os.replace(part, cache)
        return S
    S["k"] = float(S["k"])
    S["at"] = [tuple(q) for q in S["at"]]
    S["box"] = [None if np.isnan(q[0]) else tuple(q) for q in S["box"]]
    S["way"] = list(S["way"])
    return S


def look(v, i0, i1):
    """per frame: how fast things move by themselves, how fast the camera, and what no movement explains (a jump)"""
    if cv2 is None:
        die("review needs two more packages: pip install 'sightreel[lab]'")
    k = 270 / min(v.W, v.H)
    W, H = max(2, round(v.W * k)), max(2, round(v.H * k))
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    s = 6
    P = np.c_[xx[::s, ::s].ravel(), yy[::s, ::s].ravel()]
    own_flow = threading.local()  # one flow finder for each worker

    def step(last, g):
        """one frame against the one before it"""
        if not hasattr(own_flow, "dis"):
            own_flow.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        F = own_flow.dis.calc(g, last, None)
        M, _in = cv2.estimateAffinePartial2D(
            P, P + F[::s, ::s].reshape(-1, 2), method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=300
        )
        M = np.eye(3)[:2] if M is None else M
        C = np.stack(
            [M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx, M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy], 2
        )
        held = cv2.remap(
            last,
            *(np.float32(q) for q in (xx + C[..., 0], yy + C[..., 1])),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        new = np.maximum(cv2.absdiff(held, g).astype(np.float32) - 8, 0)
        r = cv2.blur(np.linalg.norm(F - C, axis=2), (5, 5))
        w = cv2.remap(last, xx + F[..., 0], yy + F[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = cv2.blur(np.abs(w.astype(np.float32) - g), (17, 17))
        e[:10] = e[-10:] = 0
        e[:, :10] = e[:, -10:] = 0
        y, x = np.unravel_index(int(e.argmax()), e.shape)
        own = float(np.quantile(r, 0.996))
        on = r > max(1.0, own * 0.4)
        ys, xs = np.nonzero(on) if on.sum() > 30 else ([], [])
        return dict(
            way=np.diag([1 / k, 1 / k, 1]) @ np.r_[M, [[0, 0, 1]]] @ np.diag([k, k, 1]),
            grid=cv2.resize((F - C).astype(np.float32), (W // 12, H // 12), interpolation=cv2.INTER_AREA),
            diff=cv2.resize(new, (W // 12, H // 12), interpolation=cv2.INTER_AREA),
            own=own,
            cam=float(np.hypot(*C[H // 2, W // 2])),
            miss=float(e.max()),
            at=(x / k, y / k),
            box=tuple(np.quantile(xs, [0.03, 0.97]) / k) + tuple(np.quantile(ys, [0.03, 0.97]) / k)
            if len(xs)
            else None,
            wide=float((r > 1.5).mean()),
        )

    grey = (cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for _, f in v.stream(i0, i1, W, H))
    R = side_by_side(step, itertools.pairwise(grey))
    own, cam, miss, wide = ([0.0] + [q[n] for q in R] for n in ("own", "cam", "miss", "wide"))
    at, box = [(0, 0)] + [q["at"] for q in R], [None] + [q["box"] for q in R]
    grid, diff, way = [q["grid"] for q in R], [q["diff"] for q in R], [np.eye(3)] + [q["way"] for q in R]
    return dict(
        own=np.array(own) / 270,
        cam=np.array(cam) / 270,
        miss=np.array(miss),
        at=at,
        box=box,
        wide=np.array(wide),
        grid=np.array([grid[0], *grid]),
        diff=np.array([diff[0] * 0, *diff]),
        k=k,
        way=way,
    )


def jumps(S, cuts, least=2.3):
    """frames in which something is not where, or not what, the frame before and the movement around it lead to expect"""
    m, out = S["miss"], []
    for i in range(1, len(m)):
        if any(abs(i - c) < 1 for c in cuts):
            continue
        near = [
            m[j]
            for j in range(max(1, i - 6), min(len(m), i + 7))
            if j != i and not any(min(i, j) < c <= max(i, j) for c in cuts)
        ]
        if len(near) < 3:
            continue
        x = m[i] / (np.median(near) + 6)
        if x > least and m[i] > 45 and m[i] >= max(m[max(1, i - 1)], m[min(len(m) - 1, i + 1)]) * 0.75:
            out.append((i, round(float(x), 1), S["at"][i]))
    return out


def moments(S, J, cuts, fps, length, v_w, v_h, most):
    """the pictures in which something starts, stops, turns or parts suddenly: grabs, releases, hits, landings.
    [(frame, (x, y))], at most about one a second, the strongest first come out in order of time"""
    G, D = S["grid"], np.minimum(S["diff"], 60)
    n = len(G)
    # a sudden change of movement, place by place, counted only where the picture really changes (no flat floors, no soft shadows)
    turn = np.minimum(np.linalg.norm(np.diff(G, axis=0, prepend=G[:1]), axis=3), 8)
    big = np.maximum(D, np.concatenate([D[:1], D[:-1]]))
    step = turn * np.sqrt(big)
    for c in cuts:
        step[max(0, c - 1) : c + 2] = 0
    step[:2] = 0
    step *= np.where(S["wide"] > 0.6, 0.3, 1.0)[
        :, None, None
    ]  # the whole picture rushing by hides what is sudden
    y = np.sort(step.reshape(n, -1), 1)[:, -6:].mean(1)
    for i, *_ in J:
        y[i] = max(y[i], np.quantile(y, 0.9)) * 1.3
    gap, out, z = max(3, round(fps * 0.3)), [], y.copy()
    floor = max(2.0, 1.2 * float(np.median(y)))
    gh, gw = D.shape[1:]
    side = max(3, int(round(0.7 * min(gh, gw))))
    while len(out) < most:
        i = int(np.argmax(z))
        if z[i] < floor:
            break
        # the window that holds most of what changes around this moment
        w = step[i] + 0.15 * big[i] + 0.1 * D[min(n - 1, i + 1)]
        hold = cv2.boxFilter(
            w.astype(np.float32), -1, (side, side), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        mid = np.zeros_like(hold)
        q = side // 2
        mid[q : gh - q, q : gw - q] = hold[q : gh - q, q : gw - q]
        gy, gx = np.unravel_index(int(mid.argmax()), mid.shape)
        out.append((i, ((gx + 0.5) * v_w / gw, (gy + 0.5) * v_h / gh)))
        z[max(0, i - gap) : i + gap + 1] = 0
    return sorted(out)


def close(v, base, M, n, path, fps, start, per=8):
    """every moment as one row: frames before and after it, close up, big enough to see things touch, part and cut through.
    start(work, ...) draws a sheet by the side"""
    side = int(0.7 * min(v.W, v.H))
    side = max(side, min(v.W, v.H, 300))
    step = max(1, round(fps / 30))
    px, f = 186, font(13)
    out = []

    def pictures(row):
        i, (x, y) = row
        ids = [base + min(n - 1, max(0, i + (q - 3) * step)) for q in range(per)]
        box = (
            int(np.clip(x - side / 2, 0, v.W - side)),
            int(np.clip(y - side / 2, 0, v.H - side)),
            side,
            side,
        )
        return ids, dict(v.grab(ids, px, px, box))

    def sheet(rows, size, q):
        im = Image.new("RGB", size, (24, 24, 28))
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(pictures, rows))
        for r, (ids, got) in enumerate(got):
            for c, j in enumerate(ids):
                t = Image.fromarray(got[j])
                d = ImageDraw.Draw(t)
                s = f"{v.pts[j]:.2f}"
                d.rectangle(
                    (0, 0, d.textlength(s, font=f) + 5, 16), fill=(170, 40, 40) if c == 3 else (0, 0, 0)
                )
                d.text((2, 1), s, fill=(255, 235, 120), font=f)
                im.paste(t, (c * (px + 3), r * (px + 3)))
        write(im, q)

    for p in range(0, len(M), 7):
        rows = M[p : p + 7]
        size, q = (per * (px + 3), len(rows) * (px + 3)), path.format(p // 7 + 1)
        start(sheet, rows, size, q)
        out.append((q, tokens(*size), float(v.pts[base + rows[0][0]]), float(v.pts[base + rows[-1][0]])))
    return out


def beats(S, J, cuts, fps, most):
    """[(first, last, [frames to show])]: a new picture whenever something has moved far enough, so fast actions come out whole"""
    n = len(S["own"])
    # how much of a new picture each frame is worth: a movement of 1.5 % of the frame's short side, or a change nothing explains
    w = np.clip(S["own"] / 0.015, 0, 1)
    w = np.maximum(w, np.clip((S["miss"] - 60) / 60, 0, 1) * 0.7)
    w = np.where(S["wide"] > 0.6, w * 0.6, w)  # the whole picture rushes by: less to judge in each frame
    w = np.minimum(w, 12 / fps)  # big enough pictures say more than every frame: those are in the close-ups
    for i, *_ in J:  # a jump is shown with the frames around it
        w[max(0, i - 2) : i + 3] = 1.0
    w = np.maximum(w, min(1.0, 6 / fps))  # slow mistakes need to be seen too: six pictures a second at least
    if w.sum() > most:  # too long for the budget: quiet parts give way first
        lo, hi = 0.0, 1.0
        for _ in range(30):
            q = (lo + hi) / 2
            lo, hi = (q, hi) if (np.maximum(np.where(w > q, w, w * 0.4), 1 / fps)).sum() > most else (lo, q)
        w = np.maximum(np.where(w > hi, w, w * 0.4), 1 / fps)
        w *= min(1.0, most / w.sum())
    out = []
    edges = [0, *cuts, n]
    for a, b in zip(edges, edges[1:]):
        pick, c = [a], 0.0
        for i in range(a + 1, b):
            c += w[i]
            if c >= 1:
                pick.append(i)
                c -= 1
        if b - 1 not in pick and b - a > 2:
            pick.append(b - 1)
        out.append((a, b, pick))
    return out


def pages(B, S, per):
    """short shots share a sheet, long ones are parted where least happens"""
    parts = []
    for a, b, p in B:
        while len(p) > per:
            j = np.arange(per // 2, per)
            j = j[j < len(p)]
            q = int(j[np.argmin([S["own"][max(0, p[k] - 1) : p[k] + 2].mean() - 0.0002 * k for k in j])])
            parts.append((p[0], p[q], p[: q + 1]))
            p = p[q:]
        parts.append((p[0], b, p))
    out = []
    for q in parts:
        if out and sum(len(x[2]) for x in out[-1]) + len(q[2]) <= per:
            out[-1].append(q)
        else:
            out.append([q])
    return out


def busy(v, S, a, b):
    """x0, x1, y0, y1: the part of the picture in which things happen between two frames"""
    E = np.maximum(np.minimum(S["diff"][a + 1 : b], 40) - 3, 0)
    if len(E) < 2 or not E.any():
        return 0.0, float(v.W), 0.0, float(v.H)
    E = (E**0.7).sum(0)  # a small thing that moves all the time counts beside a big one that moved once
    lim = []
    for along, size in ((E.sum(0), v.W), (E.sum(1), v.H)):
        c = np.cumsum(along) / along.sum()
        n = len(along)
        lim += [np.searchsorted(c, 0.015) / n * size, (np.searchsorted(c, 0.985) + 1) / n * size]
    return tuple(float(q) for q in lim)


def close_up(v, S, a, b, shape):
    """that part with some air around it, in the proportions that all pictures of this film get"""
    x0, x1, y0, y1 = busy(v, S, a, b)
    w, h = (x1 - x0) * 1.12 + 0.04 * v.W, (y1 - y0) * 1.12 + 0.04 * v.H
    w = max(w, h * shape, 0.3 * v.W)
    w = min(w, v.W, v.H * shape)
    h = w / shape
    return (
        float(np.clip((x0 + x1 - w) / 2, 0, v.W - w)),
        float(np.clip((y0 + y1 - h) / 2, 0, v.H - h)),
        w,
        h,
    )


def large(v, i0, i1, cuts, path, start):
    """a few whole pictures far apart, big: for writing, light, shadows, twins, and what slowly becomes another thing"""
    wide = v.W >= v.H
    cols = 2 if wide else 4
    n = 4 * min(3, 1 + (i1 - i0) // round(25 * v.fps))
    w = 1500 // cols - 4
    h = round(w * v.H / v.W)
    edges = [0, *cuts, i1 - i0]
    parts = sorted(zip(edges, edges[1:]), key=lambda q: q[0] - q[1])[:n]
    ids = {i0 + (a + b) // 2 for a, b in parts} if len(cuts) else {i0 + 1, i1 - 2}
    while len(ids) < min(n, i1 - i0):
        q = sorted(ids | {i0, i1 - 1})
        gap, k = max((y - x, x) for x, y in zip(q, q[1:]))
        if gap < 2:
            break
        ids.add(k + gap // 2)
    ids = sorted(ids)
    size = (cols * (w + 4), -(-len(ids) // cols) * (h + 4))
    start(whole, v, ids, size, w, h, cols, path)
    return path, tokens(*size), [float(v.pts[i]) for i in ids]


def whole(v, ids, size, w, h, cols, path):
    im = Image.new("RGB", size, (24, 24, 28))
    f = font(16)
    for c, (i, q) in enumerate(v.grab(ids, w, h)):
        t = Image.fromarray(q)
        d = ImageDraw.Draw(t)
        s = f"{v.pts[i]:.2f}"
        d.rectangle((0, 0, d.textlength(s, font=f) + 6, 21), fill=(0, 0, 0))
        d.text((3, 1), s, fill=(255, 235, 120), font=f)
        # a ruler in source pixels, to read places off
        for m in range(100, max(v.W, v.H), 100):
            big = m % 200 == 0
            for x, y, on in ((m * w / v.W, 0, m < v.W), (0, m * h / v.H, m < v.H)):
                if on:
                    d.line((x, y, x + (0 if x else 9), y + (9 if x else 0)), fill=(255, 235, 120), width=2)
                    if big and max(x, y) > 60:
                        d.text(
                            (x + 3, y + 1) if x else (12, y - 7),
                            str(m),
                            fill=(255, 235, 120),
                            font=font(12),
                            stroke_width=2,
                            stroke_fill=(0, 0, 0),
                        )
        im.paste(t, (c % cols * (w + 4), c // cols * (h + 4)))
    write(im, path)


def sheet_size(page, cols, width, h):
    return cols * (width + 4), -(-sum(len(q[2]) for q in page) // cols) * (h + 4)


def draw(v, page, base, J, path, cols, width, h):
    """one sheet. A red frame and ring: a measured jump, look at the picture before it and this one"""
    ids = [(base + i, k) for k, (_, _, p, _) in enumerate(page) for i in p]
    got = {}
    with ThreadPoolExecutor(4) as ex:
        reads = [
            ex.submit(v.grab, [base + i for i in p], width, h, tuple(int(q) for q in c)) for *_, p, c in page
        ]
    for k, q in enumerate(reads):
        got.update({(i, k): a for i, a in q.result()})
    im = Image.new("RGB", sheet_size(page, cols, width, h), (24, 24, 28))
    f = font(12)
    for n, (i, k) in enumerate(ids):
        t = Image.fromarray(got[i, k])
        cx, cy, cw, ch = page[k][3]
        d = ImageDraw.Draw(t)
        if i in J:
            x, y = (J[i][0] - cx) * width / cw, (J[i][1] - cy) * h / ch
            r = width / 9
            d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 60, 60), width=2)
            d.rectangle((0, 0, width - 1, h - 1), outline=(255, 60, 60), width=3)
        s = f"{v.pts[i]:.2f}" + (f" x{v.W / cw:.1f}" if cw < v.W * 0.95 else "")
        new = n and ids[n - 1][1] != k
        d.rectangle((0, 0, d.textlength(s, font=f) + 4, f.size + 3), fill=(170, 40, 40) if new else (0, 0, 0))
        d.text((2, 1), s, fill=(255, 235, 120), font=f)
        im.paste(t, (n % cols * (width + 4), n // cols * (h + 4)))
    write(im, path)


def paths(v, i0, i1, S, cuts, out):
    """one picture for every second and a half or so: where the parts of everything that moves went, a dot for every frame,
    blue first and red last, the camera's own move taken out"""
    k = 480 / max(v.W, v.H)
    W, H = max(2, round(v.W * k)), max(2, round(v.H * k))
    span = max(8, round(1.6 * v.fps))
    wins = []
    for a, b in zip([0, *cuts], [*cuts, i1 - i0]):
        n = max(1, round((b - a) / span))
        e = np.linspace(a, b, n + 1).round().astype(int)
        wins += [(int(p), int(q)) for p, q in zip(e, e[1:]) if q - p >= 5]
    lk = dict(winSize=(15, 15), maxLevel=3)
    ramp = cv2.applyColorMap(np.linspace(20, 235, 256).astype(np.uint8)[None], cv2.COLORMAP_TURBO)[0][:, ::-1]
    tiles, times = [], []
    f = font(14)
    size = (740, round(740 * v.H / v.W)) if v.W >= v.H else (368, round(368 * v.H / v.W))
    for a, b in wins:
        G = [cv2.cvtColor(q, cv2.COLOR_RGB2GRAY) for _, q in v.stream(i0 + a, i0 + b, W, H)]
        n = len(G)
        mid = n // 2
        # from every frame of this stretch to the middle one, by the camera alone (source pixels)
        to = [np.eye(3)] * n
        for i in range(mid + 1, n):
            to[i] = to[i - 1] @ S["way"][a + i]
        for i in range(mid - 1, -1, -1):
            to[i] = to[i + 1] @ np.linalg.inv(S["way"][a + i + 1])
        T = []
        for start in range(0, n - 4, max(3, round(0.25 * v.fps))):
            free = np.full((H, W), 255, np.uint8)
            for t0, P in T:
                if t0 <= start < t0 + len(P):
                    cv2.circle(free, tuple(int(q) for q in P[start - t0]), 7, 0, -1)
            # only where something moves by itself soon after
            move = np.linalg.norm(S["grid"][a + start + 1 : a + start + 6], axis=3).max(0) > 0.6
            move = cv2.dilate(
                cv2.resize(move.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), np.ones((15, 15))
            )
            p = cv2.goodFeaturesToTrack(G[start], 90, 0.02, 7, mask=free * move)
            if p is None:
                continue
            L = [p[:, 0]]
            ok = np.ones(len(p), bool)
            end = np.full(len(p), n - start)
            for i in range(start + 1, n):
                q, st, _ = cv2.calcOpticalFlowPyrLK(G[i - 1], G[i], L[-1][:, None], None, **lk)
                back, s2, _ = cv2.calcOpticalFlowPyrLK(G[i], G[i - 1], q, None, **lk)
                good = (st[:, 0] > 0) & (s2[:, 0] > 0) & (np.linalg.norm(back[:, 0] - L[-1], axis=1) < 1.2)
                end[ok & ~good] = i - start
                ok &= good
                L.append(q[:, 0])
                if not ok.any():
                    break
            L = np.array(L)
            T += [(start, L[: end[j], j]) for j in range(len(p)) if min(end[j], len(L)) >= 5]
        real = []
        for t0, P in T:
            Q = np.array(
                [(lambda z: z[:2] / z[2])(to[t0 + i] @ [x / k, y / k, 1]) for i, (x, y) in enumerate(P)]
            )
            reach = np.ptp(Q, axis=0).max()
            if reach > 0.022 * max(v.W, v.H):
                real.append((len(Q), reach, t0, Q))
        real.sort(key=lambda q: -(q[0] * min(q[1], 0.25 * v.W)))
        pick = []
        for q in real:
            c = q[3][len(q[3]) // 2]
            if all(
                np.hypot(*(c - r[3][len(r[3]) // 2])) > 0.028 * max(v.W, v.H) or abs(q[2] - r[2]) > n * 0.4
                for r in pick
            ):
                pick.append(q)
            if len(pick) >= 42:
                break
        z = size[0] / v.W
        im = v.grab([i0 + a + mid], *size)[0][1].astype(np.float32)
        im = (0.45 * (0.6 * im.mean(2, keepdims=True) + 0.4 * im) + 60).clip(0, 255).astype(np.uint8).copy()
        for _, _, t0, Q in pick:
            Q = Q * z
            for i in range(len(Q)):
                c = tuple(int(x) for x in ramp[int(255 * (t0 + i) / max(1, n - 1))])
                if i:
                    cv2.line(
                        im, tuple(np.int32(Q[i - 1] * 8)), tuple(np.int32(Q[i] * 8)), c, 1, cv2.LINE_AA, 3
                    )
                cv2.circle(im, tuple(np.int32(Q[i] * 8)), 16, c, -1, cv2.LINE_AA, 3)
        t = Image.fromarray(im)
        d = ImageDraw.Draw(t)
        s = f"{v.pts[i0 + a]:.2f} to {v.pts[i0 + a + n - 1]:.2f}"
        d.rectangle((0, 0, d.textlength(s, font=f) + 6, 18), fill=(0, 0, 0))
        d.text((3, 1), s, fill=(255, 235, 120), font=f)
        tiles.append(t)
        times.append((float(v.pts[i0 + a]), float(v.pts[i0 + a + n - 1])))
    cols = 2 if v.W >= v.H else 4
    per = cols * max(1, 1500 // (size[1] + 4))
    res = []
    for p in range(0, len(tiles), per):
        part = tiles[p : p + per]
        im = Image.new("RGB", (cols * (size[0] + 4), -(-len(part) // cols) * (size[1] + 4)), (24, 24, 28))
        for q, t in enumerate(part):
            im.paste(t, (q % cols * (size[0] + 4), q // cols * (size[1] + 4)))
        name = os.path.join(out, f"paths-{p // per + 1:02d}.png")
        write(im, name)
        res.append((name, tokens(*im.size), times[p][0], times[min(len(times), p + per) - 1][1]))
    return res


def measure(v, s, e):
    """the slow half of a review, which needs no pictures yet: (movement of every frame, cuts)"""
    from .lab import Film

    if cv2 is None:
        die("review needs two more packages: pip install 'sightreel[lab]'")
    i0, i1 = v.at(s), v.at(e - 1e-6) + 1
    return scan(v, i0, i1), [int(np.searchsorted(v.pts[i0:i1], c - 1e-4)) for c in Film(v.path, s, e).cuts]


def review(v, s, e, out, budget=None, trails=False, found=None):
    """found: what `measure` gave. the sheets are drawn side by side, a few at a time"""
    found = found or measure(v, s, e)
    with ThreadPoolExecutor(max(2, min(4, os.cpu_count() or 2))) as ex:
        work = []
        res = plan(v, s, e, out, budget, trails, *found, lambda *a: work.append(ex.submit(*a)))
        for q in work:
            q.result()
    return res


def plan(v, s, e, out, budget, trails, S, cuts, start):
    i0, i1 = v.at(s), v.at(e - 1e-6) + 1
    cuts = [c for c in cuts if 0 < c < i1 - i0]
    J = [j for j in jumps(S, cuts) if S["wide"][j[0]] < 0.6]
    budget = budget or int(
        np.clip(4000 + 1000 * (e - s), 5000, 26000)
    )  # a short part costs less than a whole film
    # one sheet of sudden moments for every 9,000 tokens
    M = moments(
        S, J, cuts, v.fps, e - s, v.W, v.H, min(max(3, round(e - s)), 7 * max(1, round(budget / 9000)))
    )
    near = close(v, i0, M, i1 - i0, os.path.join(out, "close-{:02d}.png"), v.fps, start)
    far = large(v, i0, i1, cuts, os.path.join(out, "large.png"), start) if e - s >= 3 else None
    ways = paths(v, i0, i1, S, cuts, out) if trails else []
    budget = max(2500, budget - sum(q[1] for q in near + ways) - (far[1] if far else 0))
    # one shape for all pictures, by where things happen in the film; then the biggest that still fit
    first = beats(S, J, cuts, v.fps, 1e9)
    B = [busy(v, S, a, b) for a, b, _ in first]
    shape = max(q[1] - q[0] for q in B) / max(1.0, max(q[3] - q[2] for q in B))
    shape = float(np.clip(shape, min(0.6, v.W / v.H), max(1.78, v.W / v.H)))
    need = sum(len(p) for *_, p in first)
    for cols in range(3, 13):
        width = 1500 // cols - 4
        h = round(width / shape)
        rows = max(1, min(9, 1340 // (h + 4)))
        per = cols * rows
        most = max(per, int(budget / tokens(cols * (width + 4), rows * (h + 4)) * per))
        if need <= most or width < 210 * min(1.0, shape) ** 0.5 + 30:
            break
    P = [
        [(*q, close_up(v, S, q[0], q[1], shape)) for q in page]
        for page in pages(beats(S, J, cuts, v.fps, most), S, per)
    ]
    marks = {i0 + i: at for i, _, at in J}
    res = []
    for n, page in enumerate(P):
        p = os.path.join(out, f"review-{n + 1:02d}.png")
        start(draw, v, page, i0, marks, p, cols, width, h)
        cost = tokens(*sheet_size(page, cols, width, h))
        a, b = page[0][0], page[-1][1]
        res.append(
            (
                p,
                cost,
                float(v.pts[i0 + a]),
                float(v.pts[min(len(v.pts) - 1, i0 + b)]),
                [(float(v.pts[i0 + i]), x, at) for i, x, at in J if a <= i < b],
            )
        )
    shown = sum(len(q[2]) for page in P for q in page)
    return res, near, len(M), ways, shown, i1 - i0, far
