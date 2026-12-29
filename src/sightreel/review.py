"""A film cut into its actions, each shown densely enough to judge the movement, with the jumps that can be measured."""

import os

import numpy as np
from PIL import Image, ImageDraw

from .sheets import tokens
from .util import die, font

try:
    import cv2
except ImportError:
    cv2 = None

CHECK = """now go through EVERY sheet, picture by picture, and write one line for each action: who does what to what, then
  wind-up    does something get ready before it goes, long and clear enough to read? is the important side of it to the camera?
  release    a thing leaves the hand when the hand is fastest, along the hand's line, from where the hand is
  flight     one arc, even speed changes; its size, shape, parts and spin carry on from picture to picture
  contact    things touch: no gap, no sinking in. hands hold what they hold, feet stay where they stand, nothing cuts through anything
  weight     heavy things start and stop slowly, light ones quickly; the one that is hit reacts at once and in the right direction
  after      arms, body and cloth follow through and settle; nobody freezes in one picture
  the rest   things that come, go, change number, look or side between two pictures without a reason; eyes and faces that don't follow
then `lab.sheet` with a box, every frame, on each doubt. Report with times, worst first, and say which are measured and which are
your judgement of the pictures."""


def scan(v, i0, i1):
    """per frame: how fast things move by themselves, how fast the camera, and what no movement explains (a jump)"""
    if cv2 is None:
        die("review needs two more packages: pip install 'sightreel[lab]'")
    k = 270 / min(v.W, v.H)
    W, H = max(2, round(v.W * k)), max(2, round(v.H * k))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    s = 6
    P = np.c_[xx[::s, ::s].ravel(), yy[::s, ::s].ravel()]
    last, own, cam, miss, at, box, wide, grid, diff = (
        None,
        [0.0],
        [0.0],
        [0.0],
        [(0, 0)],
        [None],
        [0.0],
        [],
        [],
    )
    for _, f in v.stream(i0, i1, W, H):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if last is not None:
            F = dis.calc(g, last, None)
            M, _in = cv2.estimateAffinePartial2D(
                P, P + F[::s, ::s].reshape(-1, 2), method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=300
            )
            M = np.eye(3)[:2] if M is None else M
            C = np.stack(
                [M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx, M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy], 2
            )
            grid.append(
                cv2.resize((F - C).astype(np.float32), (W // 12, H // 12), interpolation=cv2.INTER_AREA)
            )
            held = cv2.remap(
                last,
                *(np.float32(q) for q in (xx + C[..., 0], yy + C[..., 1])),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            new = np.maximum(cv2.absdiff(held, g).astype(np.float32) - 8, 0)
            diff.append(cv2.resize(new, (W // 12, H // 12), interpolation=cv2.INTER_AREA))
            r = cv2.blur(np.linalg.norm(F - C, axis=2), (5, 5))
            w = cv2.remap(
                last, xx + F[..., 0], yy + F[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            e = cv2.blur(np.abs(w.astype(np.float32) - g), (17, 17))
            e[:10] = e[-10:] = 0
            e[:, :10] = e[:, -10:] = 0
            y, x = np.unravel_index(int(e.argmax()), e.shape)
            own.append(float(np.quantile(r, 0.996)))
            cam.append(float(np.hypot(*C[H // 2, W // 2])))
            miss.append(float(e.max()))
            at.append((x / k, y / k))
            on = r > max(1.0, own[-1] * 0.4)
            ys, xs = np.nonzero(on) if on.sum() > 30 else ([], [])
            box.append(
                tuple(np.quantile(xs, [0.03, 0.97]) / k) + tuple(np.quantile(ys, [0.03, 0.97]) / k)
                if len(xs)
                else None
            )
            wide.append(float((r > 1.5).mean()))
        last = g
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


def moments(S, J, cuts, fps, length, v_w, v_h):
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
    while len(out) < min(28, max(4, round(length * 1.1))):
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


def close(v, base, M, n, path, fps, per=8):
    """every moment as one row: frames before and after it, close up, big enough to see things touch, part and cut through"""
    side = int(0.7 * min(v.W, v.H))
    side = max(side, min(v.W, v.H, 300))
    step = max(1, round(fps / 30))
    px, f = 186, font(13)
    out = []
    for p in range(0, len(M), 7):
        rows = M[p : p + 7]
        im = Image.new("RGB", (per * (px + 3), len(rows) * (px + 3)), (24, 24, 28))
        for r, (i, (x, y)) in enumerate(rows):
            ids = [base + min(n - 1, max(0, i + (q - 3) * step)) for q in range(per)]
            box = (
                int(np.clip(x - side / 2, 0, v.W - side)),
                int(np.clip(y - side / 2, 0, v.H - side)),
                side,
                side,
            )
            got = dict(v.grab(sorted(set(ids)), px, px, box))
            for c, j in enumerate(ids):
                t = Image.fromarray(got[j])
                d = ImageDraw.Draw(t)
                s = f"{v.pts[j]:.2f}"
                d.rectangle(
                    (0, 0, d.textlength(s, font=f) + 5, 16), fill=(170, 40, 40) if c == 3 else (0, 0, 0)
                )
                d.text((2, 1), s, fill=(255, 235, 120), font=f)
                im.paste(t, (c * (px + 3), r * (px + 3)))
        q = path.format(p // 7 + 1)
        im.save(q)
        out.append((q, tokens(*im.size), float(v.pts[base + rows[0][0]]), float(v.pts[base + rows[-1][0]])))
    return out


def beats(S, J, cuts, fps, most):
    """[(first, last, [frames to show])]: a new picture whenever something has moved far enough, so fast actions come out whole"""
    n = len(S["own"])
    # how much of a new picture each frame is worth: a movement of 1.5 % of the frame's short side, or a change nothing explains
    w = np.clip(S["own"] / 0.015, 0, 1)
    w = np.maximum(w, np.clip((S["miss"] - 60) / 60, 0, 1) * 0.7)
    w = np.where(S["wide"] > 0.6, w * 0.6, w)  # the whole picture rushes by: less to judge in each frame
    for i, *_ in J:  # a jump is shown with the frames around it
        w[max(0, i - 2) : i + 3] = 1.0
    w = np.maximum(w, 1 / max(1.0, 0.7 * fps))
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
                c = 0.0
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


def close_up(v, S, a, b):
    """the part of the picture an action needs, in the picture's own proportions; the whole picture when the camera moves"""
    full = (0.0, 0.0, float(v.W), float(v.H))
    if S["cam"][a + 1 : b].sum() > 0.06:
        return full
    B = [q for q in S["box"][a + 1 : b] if q]
    if not B:
        return full
    x0, x1, y0, y1 = min(q[0] for q in B), max(q[1] for q in B), min(q[2] for q in B), max(q[3] for q in B)
    k = max((x1 - x0) / v.W, (y1 - y0) / v.H) * 1.3 + 0.06
    if k > 0.8:
        return full
    k = max(k, 0.4)
    w, h = v.W * k, v.H * k
    return (
        float(np.clip((x0 + x1 - w) / 2, 0, v.W - w)),
        float(np.clip((y0 + y1 - h) / 2, 0, v.H - h)),
        w,
        h,
    )


def draw(v, page, base, J, path, cols, width):
    """one sheet. A red frame and ring: a measured jump, look at the picture before it and this one"""
    ids = [(base + i, k) for k, (_, _, p, _) in enumerate(page) for i in p]
    h = round(width * v.H / v.W)
    got = {}
    for k, (_, _, p, c) in enumerate(page):
        box = None if c[2] >= v.W - 1 else tuple(int(q) for q in c)
        got.update({(i, k): q for i, q in v.grab(sorted({base + i for i in p}), width, h, box)})
    rows = -(-len(ids) // cols)
    im = Image.new("RGB", (cols * (width + 4), rows * (h + 4)), (24, 24, 28))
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
        s = f"{v.pts[i]:.2f}" + (f" x{v.W / cw:.1f}" if cw < v.W - 1 else "")
        new = n and ids[n - 1][1] != k
        d.rectangle((0, 0, d.textlength(s, font=f) + 4, f.size + 3), fill=(170, 40, 40) if new else (0, 0, 0))
        d.text((2, 1), s, fill=(255, 235, 120), font=f)
        im.paste(t, (n % cols * (width + 4), n // cols * (h + 4)))
    im.save(path)
    return tokens(*im.size)


def review(v, s, e, out, budget=20000):
    i0, i1 = v.at(s), v.at(e - 1e-6) + 1
    from .lab import Film

    cuts = [int(np.searchsorted(v.pts[i0:i1], c - 1e-4)) for c in Film(v.path, s, e).cuts]
    S = scan(v, i0, i1)
    cuts = [c for c in cuts if 0 < c < i1 - i0]
    J = [j for j in jumps(S, cuts) if S["wide"][j[0]] < 0.6]
    M = moments(S, J, cuts, v.fps, e - s, v.W, v.H)
    near = close(v, i0, M, i1 - i0, os.path.join(out, "close-{:02d}.png"), v.fps)
    budget = max(6000, budget - sum(q[1] for q in near))
    tall = v.H > v.W
    cols, width = (10, 148) if tall else (6, 246)
    h = round(width * v.H / v.W)
    rows = max(2, min(9, 1340 // (h + 4)))
    one = tokens(cols * (width + 4), rows * (h + 4))
    per = cols * rows
    most = max(per, int(budget / one * per * 0.9))
    P = [
        [(*q, close_up(v, S, q[0], q[1])) for q in page]
        for page in pages(beats(S, J, cuts, v.fps, most), S, per)
    ]
    marks = {i0 + i: at for i, _, at in J}
    res = []
    for n, page in enumerate(P):
        p = os.path.join(out, f"review-{n + 1:02d}.png")
        cost = draw(v, page, i0, marks, p, cols, width)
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
    return res, near, len(M), shown, i1 - i0
