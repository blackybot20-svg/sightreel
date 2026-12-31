"""motion, edges, timeline, track, pen, count, turns: how things move."""

import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from .. import pen_ink, pen_path, pen_track
from ..changes import components
from ..edges import busy_box, pace
from ..follow import several
from ..motion import camera, describe, flow, gray, ncc
from ..pen import Spot, follow, level, smooth, soft, steady, turned
from ..pen import curve as rounded
from ..sheets import MAXPX, from_picture, layout, places, save, sheet
from ..util import clock, compass, die, font, parse_time, side_by_side, turbo
from ..video import parse_crop
from .common import curve, report_image, scan_size, sound, time_range


def cmd_motion(v, a):
    """arrows, time-coloured trail, and a table of how things move"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    crop = parse_crop(v, a.crop)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    if i1 - i0 < 2:
        die("range is too short to hold motion")
    w, h, k = scan_size(v, crop, 480)
    ox, oy = crop[:2] if crop else (0, 0)
    if i1 - i0 > 1800:
        die("over 1800 frames; give a shorter --start/--end")
    fr = {i: x.copy() for i, x in v.stream(i0, i1 + 1, w, h, crop)}
    step = max(1, int(round(a.step / v.dt))) if a.step else max(1, int(round(0.066 / v.dt)))
    pairs = max(1, min(a.rows, (i1 - i0) // step))
    starts = np.unique(np.linspace(i0, i1 - step, pairs).round().astype(int))
    print(
        f"motion {clock(v.pts[i0])}-{clock(v.pts[i1])}, each row compares two frames {step * v.dt * 1000:.0f} ms apart. speeds in source px per second"
    )
    if len(starts) > 1 and v.pts[starts[1]] - v.pts[starts[0]] > 0.6:
        print(
            f"only {len(starts)} looks, {v.pts[starts[1]] - v.pts[starts[0]]:.1f} s apart: what happens between them is not here. shorten the range or raise --rows"
        )
    rows = []

    def look(i):
        vec, ok, far, _ = flow(gray(fr[i]), gray(fr[i + step]))
        return i, vec, ok, far, *camera(vec, ok)

    for i, vec, ok, far, M, share, res in side_by_side(look, ((i,) for i in starts)):
        tt = v.pts[i + step] - v.pts[i]
        if share < 0.3:
            M = np.array([[1, 0, 0], [0, 1, 0.0]])
            res = vec
        own = ok & (np.hypot(*res.transpose(2, 0, 1)) > (1.7 if np.abs(M[:, 2]).max() < 0.5 else 2.4))
        parts = []
        for c in sorted(components(own, 1), key=len, reverse=True)[:3]:
            if len(c) < 3:
                continue
            m = np.median(res[c[:, 0], c[:, 1]], 0) * k / tt
            y0, x0 = c.min(0) * 16
            y1, x1 = (c.max(0) + 1) * 16
            parts.append(
                f"[{int(x0 * k + ox)},{int(y0 * k + oy)},{int((x1 - x0) * k)},{int((y1 - y0) * k)}] {compass(*m)} {math.hypot(*m):.0f}"
            )
        rows.append((i, vec, ok, M, own))
        weak = "" if share > 0.5 else " (unsure)"
        print(
            f"  {clock(v.pts[i]):>8}  camera or background: {describe(M, w, h, k, tt)}{weak}{' | too fast to follow in ' + str(int(far.sum())) + ' blocks' if far.sum() > 3 else ''}"
            + (" | moving on its own: " + "; ".join(parts) if parts else "")
        )
    # picture 1: arrows on the busiest pair
    bi, vec, ok, M, own = max(
        rows, key=lambda r: np.hypot(*(r[1] * r[2][..., None]).transpose(2, 0, 1)).sum()
    )
    up = min(2.2, 760 / max(w, h))
    big = lambda x: Image.fromarray(x).resize((int(w * up), int(h * up)), Image.LANCZOS)
    A = big((fr[bi] * 0.75).astype(np.uint8))
    dr = ImageDraw.Draw(A)
    for y, x in zip(*np.nonzero(ok)):
        q = vec[y, x]
        p = np.array([x * 16 + 8, y * 16 + 8]) * up
        if np.hypot(*q) < 0.8:
            dr.ellipse((*(p - 1), *(p + 1)), fill=(120, 120, 130))
            continue
        z = p + q * up * a.gain
        col = (255, 225, 60) if own[y, x] else (90, 200, 255)
        dr.line((*p, *z), fill=col, width=2)
        u = (z - p) / np.hypot(*(z - p))
        n = np.array([-u[1], u[0]])
        dr.polygon([tuple(z + u * 3), tuple(z - u * 5 + n * 4), tuple(z - u * 5 - n * 4)], fill=col)
    # picture 2: trail. where things were, coloured by when; with a moving camera, frames are first lined up on the middle one
    moving = np.median([np.hypot(*(r[3] @ [w / 2, h / 2, 1] - [w / 2, h / 2])) for r in rows]) > 0.7
    ids = np.unique(
        np.linspace(
            i0,
            i1,
            28 if not moving else min(i1 - i0 + 1, max(12, min(60, int((v.pts[i1] - v.pts[i0]) / 0.1)))),
        )
        .round()
        .astype(int)
    )
    mats, lined = {}, False
    if moving:
        full = lambda M: np.vstack([M, [0, 0, 1]])
        mid = len(ids) // 2
        mats[mid] = np.eye(3)
        sh = []

        def link(p, q):
            vec, ok, _, _ = flow(gray(fr[ids[p]]), gray(fr[ids[q]]))
            M, s_, _ = camera(vec, ok)
            sh.append(s_)
            return full(M)

        for q in range(mid + 1, len(ids)):
            mats[q] = link(q - 1, q) @ mats[q - 1]
        for q in range(mid - 1, -1, -1):
            mats[q] = np.linalg.inv(link(q, q + 1)) @ mats[q + 1]
        lined = np.median(sh) > 0.35
    pick = (
        list(range(len(ids)))
        if len(ids) <= 28
        else list(np.unique(np.linspace(0, len(ids) - 1, 28).round().astype(int)))
    )
    st = np.stack(
        [
            np.asarray(
                Image.fromarray(fr[ids[q]]).transform(
                    (w, h), Image.AFFINE, tuple((mats[q] if lined else np.eye(3))[:2].ravel()), Image.BILINEAR
                )
            )
            for q in pick
        ]
    ).astype(np.float32)
    seen = st.max(3) > 0
    bg = np.median(st, 0)
    P = (gray(bg)[..., None] * 0.4).repeat(3, 2)
    for q, x, u in zip(np.linspace(0, 1, len(st)), st, seen):
        m = (np.clip((np.abs(x - bg).max(2) - (34 if lined else 26)) / 60, 0, 0.85) * (u | (not lined)))[
            ..., None
        ]
        P = P * (1 - m) + turbo(q) * m
    P = big(P.astype(np.uint8))
    im = sheet(
        [
            (
                f"arrows: {clock(v.pts[bi])} + {step * v.dt * 1000:.0f} ms, x{a.gain:g} long. blue = camera or background, yellow = own way",
                A,
                None,
            ),
            (f"trail: blue = {clock(v.pts[i0])} ... red = {clock(v.pts[i1])}", P, None),
        ],
        2,
        A.width,
        A.height,
    )
    report_image(*save(im, d, f"motion_{s:.2f}-{e:.2f}.png"))
    if moving:
        print(
            "the camera moves; the trail was made after lining the frames up, so colour is things that moved over the scene (edges leave some)"
            if lined
            else "the camera moves too much to line frames up, so the trail smears; trust the arrows and rows"
        )


def cmd_edges(v, a):
    """both ends of one action: frames close together on the part that moves, and how much moves in each"""
    if a.at is not None:
        at = parse_time(a.at)
        a.start, a.end = str(max(0, at - a.around)), str(at + a.around)
    s, e = time_range(v, a)
    if e - s > 30:
        die("over 30 s; give --at TIME of the action, or a shorter --start/--end")
    d = v.outdir(a.out)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    crop = parse_crop(v, a.crop)
    t, E = pace(v, i0, i1, crop)
    if not len(t):
        die("range is too short")
    own = E.sum((1, 2))
    box = crop or (None if a.whole else busy_box(E, v.W, v.H))
    n = min(i1 - i0 + 1, max(2, round((e - s) * a.fps)))
    ids = np.unique(np.linspace(i0, i1, n).round().astype(int))
    cw, ch = box[2:] if box else (v.W, v.H)
    c, r, tw, th, _ = layout(len(ids), cw, ch, a.budget - 300)
    top = max(np.percentile(own, 98), 1e-6)
    tint = lambda x: tuple(int(q) for q in turbo(min(1, x / top) ** 0.7))
    S = sound(v)
    hits = [o for o in S.onsets if s <= o["t"] < e and not o["speech"]] if S else []
    hits = sorted(hits, key=lambda o: -(o["s"] + o["jump"] * 0.3))[: max(3, round(e - s))]  # the strong ones
    hits = sorted(o["t"] for o in hits)
    half = (v.pts[i1] - v.pts[i0]) / max(1, len(ids) - 1) / 2
    tiles = []
    for i, x in v.grab(ids, tw, th, box):
        near = [q for q in hits if abs(q - v.pts[i]) <= half]
        tiles.append(
            (
                f"{clock(v.pts[i])}" + (" HIT " + ",".join(f"{q:.2f}" for q in near[:2]) if near else ""),
                x,
                tint(np.interp(v.pts[i], t, own)),
            )
        )
    im = sheet(tiles, c, tw, th)
    hh = 92
    full = Image.new("RGB", (im.width, im.height + hh), (16, 16, 20))
    full.paste(im, (0, 0))
    dr = ImageDraw.Draw(full)
    y0, y1 = im.height + 6, im.height + 70
    X = lambda q: (q - s) / (e - s) * im.width
    for k in range(im.width):
        q = np.interp(s + (e - s) * k / im.width, t, own)
        dr.line((k, y1, k, y1 - min(1, q / top) * (y1 - y0)), fill=tint(q))
    for q in hits:
        dr.line((X(q), y0, X(q), y1), fill=(255, 255, 255))
    st = next(q for q in (0.2, 0.5, 1, 2, 5) if (e - s) / q <= im.width / 45 or q == 5)
    q = math.ceil(s / st - 1e-9) * st
    while q < e:
        dr.text(
            (X(q), y1 + 11),
            f"{q:g}" if st >= 1 else f"{q:.1f}",
            font=font(12),
            fill=(255, 225, 90),
            anchor="mm",
        )
        dr.line((X(q), y1, X(q), y1 + 4), fill=(255, 225, 90))
        q += st
    where = (
        f" shown: {','.join(map(str, box))} (the part that moves; --whole for the full picture)"
        if box and not crop
        else ""
    )
    print(f"edges {clock(s)}-{clock(e)}, a frame every {half * 2:.2f} s.{where}")
    print(
        "the colour of a frame's time and of the curve: blue = nothing moves on its own there, red = most. camera taken out"
    )
    if hits:
        print("strongest hits in the sound: " + ", ".join(clock(q) for q in hits))
    if tw < 230 and len(ids) > 12:
        print("the tiles are small: a shorter range or --crop shows more")
    print(
        "say for every frame: before, reach, take hold, act, put down, let go, after. the whole action runs from take hold to let go, its core is only act."
        + f" to the frame: read --fps 15 --times A-B,C-D around the two edges{' --crop ' + ','.join(map(str, box)) if box else ''}"
    )
    report_image(
        *save(
            full,
            d,
            f"edges_{s:.2f}-{e:.2f}{'_' + '-'.join(map(str, crop)) if crop else '_whole' if a.whole else ''}.png",
            places(ids, c, tw, th, box, (v.W, v.H)),
        )
    )


def cmd_timeline(v, a):
    """every frame on one time axis: slices through the picture, change, sound"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    crop = parse_crop(v, a.crop)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    n = i1 - i0 + 1
    if n > 5400:
        die("over 5400 frames; give a shorter range")
    w, h, k = scan_size(v, crop, 400)
    ox, oy = crop[:2] if crop else (0, 0)
    F = np.stack([x for _, x in v.stream(i0, i1 + 1, w, h, crop)])
    D = np.zeros((h, w), np.float32)
    g = np.zeros(n)
    for i in range(1, len(F)):
        q = np.abs(F[i].astype(np.int16) - F[i - 1]).max(2)
        g[i] = q.mean()
        D += np.minimum(q, 60)
    sm = lambda x: np.convolve(x, np.ones(9) / 9, "same")
    row = int((a.row - oy) / k) if a.row is not None else int(sm(D.sum(1)).argmax())
    col = int((a.col - ox) / k) if a.col is not None else int(sm(D.sum(0)).argmax())
    row, col = int(np.clip(row, 2, h - 3)), int(np.clip(col, 2, w - 3))
    W, Lm = a.width, 58
    pw = W - Lm - 6
    xs = np.clip((np.arange(pw) + 0.5) * len(F) / pw, 0, len(F) - 1).astype(int)
    cs = F[:, :, col - 1 : col + 2].mean(2).astype(np.uint8)[xs].transpose(1, 0, 2)
    rs = F[:, row - 1 : row + 2].mean(1).astype(np.uint8)[xs].transpose(1, 0, 2)
    hc, hr = int(260 * min(1.4, max(0.6, h / w))), int(260 * min(1.4, max(0.6, w / h)))
    S = sound(v)
    ah = 300 if S else 0
    H = 22 + hc + 18 + hr + 18 + 70 + 8 + ah
    im = Image.new("RGB", (W, H), (16, 16, 20))
    dr = ImageDraw.Draw(im)
    f = font(12)
    y = 22
    X = lambda t: Lm + (t - s) / (e - s) * pw

    def lab(y, t):
        dr.text((Lm, y + 8), t, font=f, fill=(255, 225, 90), anchor="lm")

    st = next(q for q in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 1e9) if (e - s) / q <= pw / 60)
    t = math.ceil(s / st - 1e-9) * st
    lab(0, "")
    tick = []
    while t < e:
        tick.append(t)
        dr.text((X(t), 8), f"{t:.2f}".rstrip("0").rstrip("."), font=f, fill=(255, 225, 90), anchor="mm")
        dr.line((X(t), 15, X(t), 21), fill=(255, 225, 90))
        t += st
    im.paste(Image.fromarray(cs).resize((pw, hc), Image.LANCZOS if hc < h else Image.BICUBIC), (Lm, y))
    dr.text((4, y + 8), "up", font=f, fill=(170,) * 3, anchor="lm")
    dr.text((4, y + hc - 8), "down", font=f, fill=(170,) * 3, anchor="lm")
    y += hc
    lab(
        y,
        f"^ column x={int(col * k + ox)} of every frame, side by side. slope = up/down speed, flat = still, thin stripe = one frame",
    )
    y += 18
    im.paste(Image.fromarray(rs).resize((pw, hr), Image.BICUBIC), (Lm, y))
    dr.text((4, y + 8), "left", font=f, fill=(170,) * 3, anchor="lm")
    dr.text((4, y + hr - 8), "right", font=f, fill=(170,) * 3, anchor="lm")
    y += hr
    lab(y, f"^ row y={int(row * k + oy)} of every frame, left edge on top. slope = left/right speed")
    y += 18
    top = max(np.percentile(g, 99) * 1.3, 0.5)
    curve(dr, (Lm, y, Lm + pw, y + 70), g, (255, 170, 60), top)
    z = np.nonzero(g[1:] < 0.08)[0] + 1
    for i in z:
        dr.line(
            (X(v.pts[i0 + i]), y + 66, X(v.pts[i0 + i]) + max(1, pw / n), y + 66), fill=(255, 60, 60), width=4
        )
    dr.text((4, y + 35), "change", font=f, fill=(255, 170, 60), anchor="lm")
    y += 78
    if S:
        im.paste(S.picture(s, e, w=W, h=ah), (0, y))
    report_image(
        *save(
            im,
            d,
            f"timeline_{s:.2f}-{e:.2f}{'_x' + str(int(col * k + ox)) + 'y' + str(int(row * k + oy)) if a.row is not None or a.col is not None else ''}.png",
        )
    )
    print(
        f"{pw / n:.1f} px per frame. {len(z)} of {n - 1} frames repeat the one before (red dashes under the orange curve). move the slices with --col X --row Y"
    )


def cmd_track(v, a):
    """follow one thing and print where it is, how fast, where it stops or jumps"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    bx = parse_crop(v, a.box or die("--box x,y,w,h around the thing at --start"))
    sc = min(1.0, 640 / max(v.W, v.H), 64 / max(1, min(bx[2:])))
    sc = max(sc, min(1.0, 14 / min(bx[2:])))
    w, h = int(v.W * sc), int(v.H * sc)
    x, y, tw, th = [q * sc for q in bx]
    tw, th = max(8, int(tw)), max(8, int(th))
    x, y = min(x, w - tw), min(y, h - th)
    P, Q, tpl, tpl0, first, vx, vy = [], [], None, None, None, 0.0, 0.0
    for i, fr in v.stream(i0, i1 + 1, w, h):
        G = gray(fr)
        if tpl is None:
            tpl = tpl0 = G[int(y) : int(y) + th, int(x) : int(x) + tw].copy()
            first = fr.copy()
            P.append((x, y))
            Q.append(1.0)
            if tpl.std() < 6:
                print("warning: that box is nearly flat, tracking will drift. pick something with edges")
            continue
        R = int(max(12, 0.9 * max(tw, th), 2.5 * math.hypot(vx, vy)))
        R = R * 3 if Q[-1] < a.min else R
        cx, cy = (x + vx, y + vy) if Q[-1] >= a.min else (x, y)
        x0, y0 = int(np.clip(cx - R, 0, w - tw)), int(np.clip(cy - R, 0, h - th))
        win = G[y0 : int(min(h, cy + R + th)) + 1, x0 : int(min(w, cx + R + tw)) + 1]
        if win.shape[0] < th + 1 or win.shape[1] < tw + 1:
            win = G
            x0 = y0 = 0
        m = np.maximum(ncc(win, tpl), ncc(win, tpl0) - 0.02)
        py, px = np.unravel_index(m.argmax(), m.shape)
        q = float(m[py, px])
        if q >= a.min:

            def sub(l, c, r):
                z = l - 2 * c + r
                return 0 if abs(z) < 1e-6 else float(np.clip(0.5 * (l - r) / z, -0.5, 0.5))

            fx = sub(m[py, px - 1], q, m[py, px + 1]) if 0 < px < m.shape[1] - 1 else 0
            fy = sub(m[py - 1, px], q, m[py + 1, px]) if 0 < py < m.shape[0] - 1 else 0
            nx, ny = x0 + px + fx, y0 + py + fy
            vx, vy = 0.5 * vx + 0.5 * (nx - x), 0.5 * vy + 0.5 * (ny - y)
            x, y = nx, ny
            ix, iy = int(round(x)), int(round(y))
            new = G[iy : iy + th, ix : ix + tw]
            if q > 0.75 and new.shape == tpl.shape:
                tpl = 0.85 * tpl + 0.15 * new
            P.append((x, y))
        else:
            P.append((np.nan, np.nan))
            vx = vy = 0
        Q.append(q)
    if len(P) < 2:
        die("range is too short to follow anything: two frames at least")
    P = (np.array(P) + [tw / 2, th / 2]) / sc
    t = v.pts[i0 : i0 + len(P)]
    ok = ~np.isnan(P[:, 0])
    dP = np.hypot(*np.diff(P, axis=0).T)
    sp = dP / np.diff(t)
    r = max(1, int(0.05 / v.dt))
    sm = lambda z: np.array(
        [
            np.nanmedian(z[max(0, i - r) : i + r + 1])
            if (~np.isnan(z[max(0, i - r) : i + r + 1])).any()
            else np.nan
            for i in range(len(z))
        ]
    )
    ss = sm(sp)
    print(
        f"followed {ok.mean() * 100:.0f}% of {len(P)} frames, match {np.nanmedian(Q):.2f} (under {a.min} = lost). positions are the box centre in source px"
    )
    lost = np.nonzero(~ok)[0]
    if len(lost):
        print(
            f"lost at {clock(t[lost[0]])}"
            + (
                f", back at {clock(t[np.nonzero(ok[lost[0] :])[0][0] + lost[0]])}"
                if ok[lost[0] :].any()
                else ", never found again"
            )
        )
    print("     time      x      y   px/s  heading")
    for i in np.unique(np.linspace(0, len(P) - 2, min(a.rows, len(P) - 1)).round().astype(int)):
        j = min(len(P) - 1, i + r)
        dv = P[j] - P[i]
        print(
            f"{clock(t[i]):>9} "
            + (
                f"{P[i, 0]:6.0f} {P[i, 1]:6.0f} {ss[i]:6.0f}  {compass(*dv) if ss[i] > 1.5 / sc else 'still'}"
                if ok[i] and not np.isnan(dv).any()
                else "  lost"
            )
        )
    good = np.nonzero(ok)[0]
    net = P[good[-1]] - P[good[0]]
    pk = int(np.nanargmax(ss)) if (~np.isnan(ss)).any() else 0
    print(
        f"path {np.nansum(dP):.0f} px, net {compass(*net)} {math.hypot(*net):.0f} px, top speed {ss[pk]:.0f} px/s at {clock(t[pk])}"
    )
    jump = [
        i
        for i in range(len(dP))
        if dP[i] > max(6 / sc, 5 * (np.nanmedian(dP[max(0, i - 8) : i + 9]) + 0.3 / sc))
    ]
    if jump:
        print(
            "jumps (one frame, far beyond the speed around it): "
            + ", ".join(f"{clock(t[i + 1])} {compass(*(P[i + 1] - P[i]))} {dP[i]:.0f} px" for i in jump[:10])
        )
    st, k = [], 0
    while k < len(ss):
        if ss[k] < 1.2 / sc / 0.05 * 0.1 + 6:
            q = k
            while k < len(ss) and ss[k] < 1.2 / sc / 0.05 * 0.1 + 6:
                k += 1
            if t[k] - t[q] > 0.15:
                st.append(f"{clock(t[q])}-{clock(t[k])}")
        else:
            k += 1
    if st:
        print("stands still: " + ", ".join(st[:12]))
    up = 620 / max(w, h)
    A = Image.fromarray((first * 0.7).astype(np.uint8)).resize((int(w * up), int(h * up)), Image.LANCZOS)
    dr = ImageDraw.Draw(A)
    for i in range(len(P) - 1):
        if ok[i] and ok[i + 1]:
            dr.line(
                (*(P[i] * sc * up), *(P[i + 1] * sc * up)),
                fill=tuple(int(c) for c in turbo(i / len(P))),
                width=3,
            )
    C = Image.new("RGB", (760, A.height), (16, 16, 20))
    dc = ImageDraw.Draw(C)
    f = font(13)
    hh = (A.height - 30) // 3
    for q, (nm, y_, c) in enumerate(
        (
            ("x px", P[:, 0], (120, 190, 255)),
            ("y px (down)", P[:, 1], (255, 170, 60)),
            ("speed px/s", np.append(sp, np.nan), (150, 255, 150)),
        )
    ):
        lo, hi = np.nanmin(y_), np.nanmax(y_) + 1e-6
        Y0 = 8 + q * hh
        pt = None
        dc.text((4, Y0 + 6), f"{nm}  {lo:.0f} to {hi:.0f}", font=f, fill=c, anchor="lm")
        for i in range(len(y_)):
            if np.isnan(y_[i]):
                pt = None
                continue
            z = (
                10 + (t[i] - t[0]) / (t[-1] - t[0] + 1e-9) * 740,
                Y0 + hh - 6 - (y_[i] - lo) / (hi - lo) * (hh - 26),
            )
            if pt:
                dc.line((*pt, *z), fill=c, width=2)
            pt = z
    for q in range(6):
        dc.text(
            (10 + q * 148 - (q == 5) * 20, A.height - 10),
            clock(t[0] + (t[-1] - t[0]) * q / 5),
            font=f,
            fill=(255, 225, 90),
            anchor="lm" if q < 5 else "mm",
        )
    full = Image.new("RGB", (A.width + 764, A.height))
    full.paste(A, (0, 0))
    full.paste(C, (A.width + 4, 0))
    report_image(*save(full, d, f"track_{s:.2f}-{e:.2f}_{bx[0]}-{bx[1]}.png"))


def stretch(v, q):
    """'cup@4.2-11' or 'f120-f300': (name or None, start, end) in seconds"""
    name, _, r = q.rpartition("@")
    try:
        a, b = (v.pts[min(v.n - 1, int(x[1:]))] if x.startswith("f") else parse_time(x) for x in r.split("-"))
    except ValueError:
        die(
            f"can't read {q}; it is a stretch such as 4.2-11 or f120-f300, with NAME@ before it when there are several"
        )
    return name or None, a - 1e-3, b + 1e-3


def given_boxes(v, a):
    """every --at as {name: {frame: (x, y, w, h) in source pixels}}"""
    out = {}
    for q in a.at or []:
        name, _, rest = q.rpartition("@")
        for one in rest.split():
            try:
                when, _, b = one.rpartition(":")
                b = [float(x) for x in b.split(",")]
                if len(b) != 4:
                    raise ValueError
                i = None if not when else int(when[1:]) if when[0] == "f" else v.at(parse_time(when))
                if a.on:
                    if i is None and len(a.on) > 1:
                        raise ValueError
                    i, b = from_picture(a.on, b, i)
                elif i is None:
                    raise ValueError
                elif max(b) <= 1:
                    b = [b[0] * v.W, b[1] * v.H, b[2] * v.W, b[3] * v.H]
            except ValueError:
                die(
                    f"can't read --at {one}; it is TIME:x,y,w,h, for example 3.2:410,220,90,120, or fN:x,y,w,h. with one --on PICTURE x,y,w,h is enough"
                )
            out.setdefault(name or "it", {})[i] = tuple(b)
    return out


def cmd_follow(v, a):
    """one or more things through a long stretch, from boxes given at a few moments"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    i0, i1 = v.at(s), v.at(e - 1e-3) + 1
    given, kept = given_boxes(v, a), os.path.join(d, "follow_given.json")
    hidden, away, inside = {}, {}, {}
    if a.more:  # what the last run was given, with what is new on top
        try:
            with open(kept) as f:
                old = json.load(f)
        except OSError:
            die("--more adds to the last run of follow on this video, and there is none")
        for name, q in old["given"].items():
            given[name] = {int(i): tuple(b) for i, b in q.items()} | given.get(name, {})
        hidden, away, inside = old["hidden"], old["away"], old.get("inside", {})
        a.frames = a.frames or old["frames"]
    if not given:
        die("--at TIME:x,y,w,h: the thing's box at one moment, or several")
    for q in a.drop or []:
        name, _, when = q.rpartition("@")
        for i in when.split(","):
            i = int(i[1:]) if i.startswith("f") else v.at(parse_time(i))
            for n in [name] if name else list(given):
                if given.get(n, {}).pop(i, None) is None or not given[n]:
                    die(f"--drop {q}: no box was given there, or it is the only one")
    for name, q in given.items():
        for i in q:
            if not i0 <= i < i1:
                die(f"the box of {name} at {clock(v.pts[min(i, v.n - 1)])} is outside the range")
    first = min(min(q) for q in given.values())
    if a.start is None and first > i0:
        i0 = first  # before its first box it may not even be there
        print(f"starting at the first box, {clock(v.pts[i0])}. give --start to go back further")
    for text, to in ((a.hidden, hidden), (a.away, away)):
        for q in text or []:
            name, p, r = stretch(v, q)
            for n in [name] if name else given:
                if n not in given:
                    die(f"{q}: no --at box is named {n}")
                to.setdefault(n, []).append((p, r))
    for q in a.inside or []:
        name, p, r = stretch(v, q)
        thing, _, carrier = (name or "").partition("=")
        if thing not in given or carrier not in given or thing == carrier:
            die(f"--in {q}: it is THING=CARRIER@A-B, and both need a box from --at")
        inside.setdefault(thing, []).append((p, r, carrier))
    with open(kept, "w") as f:
        json.dump(dict(given=given, hidden=hidden, away=away, inside=inside, frames=a.frames), f)
    if (i1 - i0) * v.dt > 180:
        die("that is over 3 minutes; give --start and --end")
    try:
        if a.frames:
            rows = np.array([int(x) for x in a.frames.split(",") if i0 <= int(x) < i1])
        elif str(a.every).endswith("f"):
            rows = np.arange(-(-i0 // int(a.every[:-1])) * int(a.every[:-1]), i1, int(a.every[:-1]))
        else:
            rows = np.array([v.at(t) for t in np.arange(v.pts[i0], e - 1e-6, float(a.every))])
    except ValueError:
        die("--every takes seconds, or frames such as 30f; --frames takes numbers: 0,30,60")
    if not len(rows):
        die("no rows in that range")
    i1 = min(i1, max(int(rows.max()), *(max(q) for q in given.values())) + 1)

    if any(int(i) not in q for q in given.values() for i in rows if i >= min(q)):
        out_of_sight = {
            n: hidden.get(n, []) + away.get(n, []) + [q[:2] for q in inside.get(n, [])] for n in given
        }
        whole = several(v, given, i0, i1, out_of_sight, rows if len(rows) < 400 else ())
    else:  # every row has its box: nothing to search
        whole = {
            n: (np.array([q[i] for i in sorted(q)]), np.ones(len(q)), np.array(sorted(q)))
            for n, q in given.items()
        }
    out = {}
    for name, (path, sure, ids) in whole.items():
        box = np.stack([np.interp(rows, ids, path[:, c]) for c in range(4)], 1)
        q = sure[np.abs(ids[None] - rows[:, None]).argmin(1)]
        there = rows >= min(given[name])
        for p, r in away.get(name, []):
            there &= ~((v.pts[rows] >= p) & (v.pts[rows] <= r))
        for k, i in enumerate(rows):
            if int(i) in given[name]:
                box[k], q[k], there[k] = given[name][int(i)], 1.0, True
        out[name] = box, q, there
    for name, q in inside.items():
        for p, r, carrier in q:
            on = (v.pts[rows] >= p) & (v.pts[rows] <= r)
            on &= [int(i) not in given[name] for i in rows]
            b = carried(v, given[name], whole[name], whole[carrier], p, r, rows[on])
            if b is not None:
                out[name][0][on], out[name][1][on], out[name][2][on] = b, 0, True

    for name, (path, sure, ids) in whole.items():
        on = ids >= min(given[name])
        for p, r in away.get(name, []):
            on &= ~((v.pts[ids] >= p) & (v.pts[ids] <= r))
        ids, sure = ids[on], sure[on]
        told = np.zeros(len(ids), bool)  # what is already known to be hidden needs no look
        for p, r, *_ in hidden.get(name, []) + inside.get(name, []):
            told |= (v.pts[ids] >= p - 0.2) & (v.pts[ids] <= r + 0.2)
        n = len(given[name])
        print(
            f"{name}: from {n} given box{'es' * (n > 1)}, seen in {(sure > 0).mean() * 100:.0f}% of the frames, "
            f"middle sureness {np.median(sure[sure > 0]) if (sure > 0).any() else 0:.2f} of 1"
        )
        low = (sure < 0.6) & ~told
        weak = []
        k = 0
        while k < len(sure):
            if low[k]:
                p = k
                while k < len(sure) and low[k]:
                    k += 1
                if k - p >= 3:
                    word = "hidden" if (sure[p:k] == 0).mean() > 0.5 else "unsure"
                    weak.append(f"{clock(v.pts[ids[p]])}-{clock(v.pts[ids[k - 1]])} {word}")
            else:
                k += 1
        if weak:
            print("  look here and give a box with --at if it is wrong: " + ", ".join(weak[:12]))
    print("     time  frame      x      y      w      h  sure (0 = hidden, likely place)  name")
    lines = [
        f"{clock(v.pts[i]):>9} {i:>6} " + " ".join(f"{x:6.0f}" for x in box[k]) + f"  {q[k]:.2f}  {name}"
        for k, i in enumerate(rows)
        for name, (box, q, there) in out.items()
        if there[k]
    ]
    print("\n".join(lines[:60]))
    if len(lines) > 60:
        print(f"... {len(lines) - 60} more rows; --json keeps them all")
    if a.json:
        J = {
            name: {str(int(i)): [round(float(x), 1) for x in box[k]] for k, i in enumerate(rows) if there[k]}
            for name, (box, q, there) in out.items()
        }
        with open(a.json, "w") as f:
            json.dump(J["it"] if list(J) == ["it"] else J, f)
        print(f"wrote {len(lines)} boxes, by {'name and ' * (list(J) != ['it'])}frame number, to {a.json}")
    draw_boxes(v, a, d, rows, out, "follow")


def carried(v, given, thing, carrier, start, end, rows):
    """boxes of a thing out of sight inside or under another one that moves: it keeps its place in it. the place is known
    from where it was last seen when it was covered, where it came out, and any box given in between"""
    P, _, pi = carrier
    at = lambda i: np.array([np.interp(i, pi, P[:, c]) for c in range(4)]).T
    T, sure, ti = thing
    when = v.pts[ti]
    before = np.where((when < start) & (ti >= min(given)) & (sure > 0))[0]
    after = np.where((when > end) & (ti <= max(given)) & (sure > 0))[0]
    known = {i: b for i, b in given.items() if start <= v.pts[i] <= end}
    if len(before):
        known.setdefault(v.at(start + 1e-3), T[before[-1]])
    if len(after):
        known.setdefault(v.at(end - 1e-3), T[after[0]])
    # where it lies in the carrier, counted in sizes of the carrier: its middle, then its size
    rel = {}
    for i, q in known.items():
        q, c = np.array(q, float), at(i)
        z = np.r_[(q[:2] + q[2:] / 2 - c[:2] - c[2:] / 2) / c[2:], q[2:] / c[2:]]
        if i in given or np.abs(z[:2]).max() < 0.75:  # further out: the carrier was off it already
            rel[i] = z
    if not rel:
        if not known:
            return None
        q = np.median([np.array(b[2:], float) for b in known.values()], 0)
        c = np.median(at(rows)[:, 2:], 0)
        rel = {0: np.r_[0, 0.5 - q[1] / c[1] / 2, q / c]}  # on the ground in the middle of it
    keys = sorted(rel)
    rel = np.stack([np.interp(rows, keys, [rel[i][k] for i in keys]) for k in range(4)], 1)
    c = at(rows)
    size = rel[:, 2:] * c[:, 2:]
    return np.c_[c[:, :2] + c[:, 2:] / 2 + rel[:, :2] * c[:, 2:] - size / 2, size]


HUES = ((255, 225, 60), (90, 220, 255), (255, 120, 220), (130, 255, 120), (255, 160, 60), (190, 160, 255))


def windows(v, rows, out):
    """the part of each row's picture that is worth showing: one part for all when the things stay in one area, else a
    window that goes along with them, always of one size"""
    ends = {}
    for box, _, there in out.values():
        for k in np.where(there)[0]:
            x, y, w, h = box[k]
            q = ends.get(k, (1e9, 1e9, -1e9, -1e9))
            ends[k] = (min(q[0], x), min(q[1], y), max(q[2], x + w), max(q[3], y + h))
    E = np.array(list(ends.values()))
    side = np.median(np.concatenate([box[there][:, 2:].max(1) for box, _, there in out.values()]))
    room = lambda lo, hi: np.minimum([v.W, v.H], (hi - lo) + 2 * max(24, 0.7 * side)).astype(int)
    lo, hi = E[:, :2].min(0), E[:, 2:].max(0)
    one, each = room(lo, hi), room(0, (E[:, 2:] - E[:, :2]).max(0))
    # not taller than wide, which wastes the sheet, and wide enough to see what is around a small thing
    each[0] = max(each[0], min(v.W, each[1]), 0.3 * max(v.W, v.H))
    each[1] = max(each[1], min(v.H, 0.7 * each[0]))
    moving = np.prod(each) < 0.45 * np.prod(one)
    w, h = (int(q) for q in (each if moving else one))
    crops, last = [], (lo + hi) / 2
    for k in range(len(rows)):
        if moving and k in ends:
            last = (np.array(ends[k][:2]) + ends[k][2:]) / 2
        x, y = np.clip(last - [w / 2, h / 2], 0, [v.W - w, v.H - h]).astype(int)
        crops.append((int(x), int(y), w, h))
    return crops


def draw_boxes(v, a, d, rows, out, word):
    """sheets of the rows, cut to where the things are, each box in its thing's colour, dashed where it is a guess"""
    crops = windows(v, rows, out)
    w, h = crops[0][2:]
    most = 48
    show = np.arange(len(rows))
    if len(rows) > most:
        show = np.linspace(0, len(rows) - 1, most).round().astype(int)
        print(f"the pictures show {most} of the {len(rows)} rows")
    print(
        "a colour for each name, dashed: unsure or hidden. check that each box sits on the right thing in every tile"
    )
    if len(set(crops)) > 1:
        print("each tile shows only the part around the things, so its middle moves with them")
    per = -(-len(show) // -(-len(show) // 24))
    c, r, tw, th, _ = layout(per, w, h, a.budget)
    for p in range(0, len(show), per):
        tiles, where = [], []
        part = show[p : p + per]
        pics = dict(v.grab([int(rows[k]) for k in part], v.W, v.H))
        for k in part:
            i, (x0, y0, w, h) = int(rows[k]), crops[k]
            im = Image.fromarray(pics[i][y0 : y0 + h, x0 : x0 + w])
            im = im.resize((tw, th), Image.LANCZOS if tw > w else Image.BOX)
            g = ImageDraw.Draw(im)
            for (name, (box, q, there)), col in zip(out.items(), HUES * 9):
                if there[k]:
                    bx, by, bw, bh = (box[k] - [x0, y0, 0, 0]) * ([tw / w, th / h] * 2)
                    frame_box(g, (bx, by, bx + bw, by + bh), col, q[k] < 0.6)
                    if len(out) > 1:
                        g.text((bx + 2, by - 14 if by > 14 else by + 2), name, font=font(12), fill=col)
            tiles.append((f"{clock(v.pts[i])} f{i}", im, None))
            where += places([i], c, tw, th, crops[k], (v.W, v.H))
        for n, t in enumerate(where):
            t["tile"][:2] = places([0] * (n + 1), c, tw, th, None, (1, 1))[n]["tile"][:2]
        name = f"{word}_f{rows[part[0]]}-{rows[part[-1]]}_{len(out)}.png"
        report_image(*save(sheet(tiles, c, tw, th), d, name, where))


def frame_box(g, b, col, dashed):
    if not dashed:
        g.rectangle(
            (b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1), outline=(0, 0, 0), width=4
        )  # shows on any colour
        return g.rectangle(b, outline=col, width=2)
    x0, y0, x1, y1 = b
    for p in np.arange(x0, x1, 10):
        for y in (y0, y1):
            g.line((p, y, min(p + 5, x1), y), fill=col, width=2)
    for p in np.arange(y0, y1, 10):
        for x in (x0, x1):
            g.line((x, p, x, min(p + 5, y1)), fill=col, width=2)


def pen_line(path, t, label, W, s, ink=None):
    """one redrawn path, s times as large: blue early, red late, pale where the pen was fast.
    ink: True where the pen wrote. the rest is dotted, and may run off the picture"""
    written = path[ink] if ink is not None and ink.sum() > 3 else path
    lo, hi = written.min(0), written.max(0)
    q = (path - lo) * s + [40, 56]
    h = int((hi[1] - lo[1]) * s) + 86
    z = 3  # drawn large, then shrunk, for a smooth line
    im = Image.new("RGB", (W * z, h * z), "white")
    d = ImageDraw.Draw(im)
    v = np.hypot(*np.gradient(q, axis=0).T)
    pts = rounded(q) * z
    fast = np.interp(np.arange(len(pts)) / 6, np.arange(len(q)), v / (np.percentile(v, 96) + 1e-6))
    air = [] if ink is None else [i for i in range(len(pts) - 1) if not ink[min(len(ink) - 1, round(i / 6))]]
    for i in air:
        if i % 6 < 2:
            d.line((*pts[i], *pts[i + 1]), fill=(205, 205, 205), width=2 * z)
    air = set(air)
    for i in range(len(pts) - 1):
        if i in air:
            continue
        f, k = 0.65 * min(1.0, fast[i]) ** 1.5 if ink is None else 0.0, i / len(pts)
        tint = np.array([255 * k, 40, 255 * (1 - k)]) * (1 - f) + 232 * f
        r = (5 if f < 0.3 else 3) * z / 2
        col = tuple(int(c) for c in tint)
        d.line((*pts[i], *pts[i + 1]), fill=col, width=int(2 * r))
        d.ellipse((*(pts[i + 1] - r), *(pts[i + 1] + r)), fill=col)
    im = im.resize((W, h), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    gap = max(1, int(round(0.25 / max(1e-6, (t[-1] - t[0]) / max(1, len(t) - 1)))))
    for i in range(0, len(q), gap):
        if ink is not None and not ink[i]:
            continue
        d.text((q[i, 0] + 6, q[i, 1] - 14), f"{t[i]:.2f}", font=font(11), fill=(130, 130, 130))
    d.text((8, 5), label, font=font(15), fill=(0, 0, 0))
    d.line((0, h - 1, W, h - 1), fill=(0, 0, 0))
    return im


def cmd_pen(v, a):
    """redraw what a hidden pen tip wrote, from two spots on the part of the pen that shows"""
    if a.pen:
        return cmd_whole_pen(v, a)
    a.reach = a.reach or "1.8,2.1,2.5,3"
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    if i1 - i0 < 4:
        die("range is too short to hold writing")
    top, low = (parse_crop(v, b or die("give --top and --low, x,y,w,h on the pen")) for b in (a.top, a.low))
    still = [parse_crop(v, b) for b in a.still or []]
    try:
        reach = [float(q) for q in a.reach.split(",")]
        turn = None if a.turn == "auto" else float(a.turn)
    except ValueError:
        die("--reach takes numbers like 2,2.5,3 and --turn takes degrees or auto")
    show = set(np.linspace(i0, i1, 6).round().astype(int))
    kept = []

    def frames():
        for i, f in v.stream(i0, i1 + 1, v.W, v.H):
            if i in show:
                kept.append((i, f.copy()))
            yield f

    raw, spots = follow(frames(), top, low, still)
    good = [k for k in range(2, len(spots)) if not spots[k].edge and spots[k].low > 0.6]
    P = steady(raw, good)
    t = v.pts[i0 : i0 + len(P)]
    names = ["top", "low"] + [f"still {k + 1}" for k in range(len(still))]
    print(
        f"followed {len(P)} frames, {clock(t[0])}-{clock(t[-1])}. the boxes are read on the frame at {clock(t[0])}, so take them from that one"
    )
    print(
        "worst match: "
        + ", ".join(f"{n} {q.low:.2f} at {clock(t[q.low_i])}" for n, q in zip(names, spots))
        + " (under 0.7 is not to be trusted)"
    )
    for n, q in zip(names[:2], spots):
        if q.edge:
            print(
                f"warning: {n} reached the edge of the picture, so the path is wrong from there on. use another spot"
            )
    lost = [names[k] for k in range(2, len(spots)) if k not in good]
    if lost:
        print(
            f"left out {', '.join(lost)}: lost, or carried to the edge of the picture. pick spots further in"
        )
    if len(good) < 2:
        print(
            f"warning: {len(good)} good still spots, so {'zoom and turn' if good else 'any movement'} of the camera is in the path too"
        )
    A, B = P[:, 0], P[:, 1]
    gap = float(np.median(np.hypot(*(B - A).T)))
    if gap < 4 * max(min(top[2:]), 12):
        print(
            f"warning: the two spots are only {gap:.0f} px apart. a lower spot further down the pen gives a cleaner line"
        )
    # picture 1: are the spots where they should be?
    up = 420 / max(v.W, v.H)
    tiles = []
    for i, f in kept:
        im = Image.fromarray(f).resize((int(v.W * up), int(v.H * up)), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        q = raw[i - i0] * up
        dr.line((*q[0], *(q[0] + max(reach) * (q[1] - q[0]))), fill=(255, 225, 60), width=1)
        for k, c in enumerate(q):
            r = 6 if k < 2 else 4
            dr.ellipse((*(c - r), *(c + r)), outline=(255, 60, 60) if k < 2 else (90, 200, 255), width=2)
        tiles.append((clock(v.pts[i]), im, None))
    tag = f"{s:.2f}-{e:.2f}_{top[0]}-{low[0]}_{a.reach.replace(',', '-')}{'_cut' if a.cuts else ''}"
    report_image(*save(sheet(tiles, 3, *tiles[0][1].size), d, f"pen_check_{tag}.png"))
    print("  red rings must stay on the same two spots of the pen, blue ones on the background")
    # picture 2: the path at each reach
    cuts = [parse_time(q) for q in a.cuts.split(",")] if a.cuts else []
    edges = [t[0], *cuts, t[-1] + 1]
    parts, table = [], [t]
    for r in reach:
        tip = A + r * (B - A)
        deg = level(tip) if turn is None else turn
        tip = turned(tip, deg)
        table += [tip[:, 0], tip[:, 1]]
        group = []
        for q0, q1 in zip(edges[:-1], edges[1:]):
            m = (t >= q0 - 1e-6) & (t < q1 - 1e-6)
            if m.sum() >= 4:
                part = f", {clock(q0)}-{clock(min(q1, t[-1]))}" if cuts else ""
                group.append((smooth(tip[m]), t[m], f"reach {r:g}, turned {deg:.0f} degrees{part}"))
        parts.append(group)
    # two columns when there is much to show; the pieces of one reach keep one scale
    n = sum(map(len, parts))
    cols = 1 if n <= 4 else 2
    W = (MAXPX - 20) // 2 if cols == 2 else 1240
    H = min(330, MAXPX / math.ceil(n / cols) - 90)
    rows = []
    for group in parts:
        wide, high = (max(np.ptp(q[0][:, k]) for q in group) for k in (0, 1))
        k = min((W - 90) / max(1.0, wide), H / max(1.0, high))
        rows += [pen_line(*q, W, k) for q in group]
    per = math.ceil(n / cols)
    side = [rows[k * per : (k + 1) * per] for k in range(cols)]
    full = Image.new(
        "RGB", (W * cols + 20 * (cols - 1), max(sum(q.height for q in c) for c in side)), "white"
    )
    for x, c in enumerate(side):
        y = 0
        for q in c:
            full.paste(q, (x * (W + 20), y))
            y += q.height
    report_image(*save(full, d, f"pen_{tag}.png"))
    print(
        "  the same path at each reach, blue early to red late, pale where the pen was fast (often in the air), small numbers = seconds. the right reach puts the letters on one line"
    )
    path = os.path.join(d, f"pen_{tag}.csv")
    head = "time," + ",".join(f"x_{r:g},y_{r:g}" for r in reach)
    np.savetxt(path, np.stack(table, 1), delimiter=",", fmt="%.3f", header=head, comments="")
    print(f"DATA {path}")


def numbers(text, n, what):
    try:
        q = [float(x) for x in text.split(",")]
    except ValueError:
        q = []
    if len(q) != n:
        die(what)
    return q


def cmd_whole_pen(v, a):
    """follow the whole visible pen, steady the camera and redraw the tip"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    i0, i1 = v.at(s), v.at(e - 1e-3)
    if i1 - i0 < 8:
        die("range is too short to hold writing")
    pen = numbers(a.pen, 5, "--pen takes x0,y0,x1,y1,width")
    also = []
    for q in a.also or []:
        at, _, q = q.partition(":")
        also.append((parse_time(at), *numbers(q, 4, "--also takes TIME:x0,y0,x1,y1")))
    seen_tip = []
    for q in a.tip or []:
        at, _, q = q.partition(":")
        seen_tip.append((parse_time(at), *numbers(q, 2, "--tip takes TIME:x,y")))
    t = v.pts[i0 : i1 + 1]
    if any(not t[0] - 0.02 <= q[0] <= t[-1] + 0.02 for q in seen_tip):
        die("--tip needs a moment between --start and --end")
    frames = lambda: (f for _, f in v.stream(i0, i1 + 1, v.W, v.H))
    end, low, match = pen_track.track(frames, t, pen, also)
    n = len(end)
    t = t[:n]
    end, low = (pen_track.mend(t, q, match) for q in (end, low))
    # the background and the hand, followed in one more pass
    pics, still, raw = {}, None, []
    weak = [int(q) for q in np.argsort(match)[:40]]
    show = []
    for i in weak:
        if len(show) < 3 and all(abs(t[i] - t[k]) > 0.25 for k in show):
            show.append(i)
    show = sorted(set(show) | set(np.linspace(0, n - 1, 6).round().astype(int).tolist()))
    for i, f in enumerate(frames()):
        if i >= n:
            break
        g = soft(gray(f))
        if still is None:
            boxes = (
                [parse_crop(v, b) for b in a.still] if a.still else pen_track.quiet_spots(g, end, low, pen[4])
            )
            still = [Spot(g, b, 0.0 if a.still is None else 0.05) for b in boxes]
        if i in show:
            pics[i] = f.copy()
        raw.append([q.step(g) for q in still])
    raw = np.array(raw).reshape(n, -1, 2)
    sure = [k for k, q in enumerate(still) if not q.edge and q.low > (0.6 if a.still else 0.75)]
    group = sure if a.still else pen_track.moves_as_one(raw, sure)
    for k, q in enumerate(still if a.still else []):
        if k not in sure:
            why = "reached the edge of the picture" if q.edge else f"was lost at {clock(t[q.low_i])}"
            print(f"warning: --still {a.still[k]} {why}, so it is not used. take another spot")
    if a.still and len(group) > 1:
        apart = np.hypot(*(raw[:, group, None] - raw[:, None, group]).transpose(3, 0, 1, 2))
        if np.ptp(apart, 0).max() > 4 + 0.02 * max(v.W, v.H):
            print(
                "warning: the --still boxes don't keep their distance: one of them sits on something that moves"
            )
    if not a.still and len(group) < 3:  # two spots can agree by chance
        group = []
    camera = pen_track.still_camera(raw, group)
    end_, low_ = (pen_track.put_back(q, camera) for q in (end, low))
    print(f"followed {n} frames, {clock(t[0])}-{clock(t[-1])}")
    k = int(match.argmin())
    print(
        f"pen match: middle {np.median(match):.2f}, worst {match[k]:.2f} at {clock(t[k])} (under 0.8 is not to be trusted: add --also with where the pen is at that time)"
    )
    shift = (
        float(
            np.ptp(
                np.abs(raw[:, group].mean(1) @ np.array([1, 1j]) - raw[0, group].mean(0) @ np.array([1, 1j]))
            )
        )
        if group
        else 0.0
    )
    if len(group) < 2:
        print(
            "warning: no steady background found, so any movement of the camera is in the path too. if it moves, give two or more --still"
        )
    else:
        print(f"camera taken out with {len(group)} background spots, it moved up to {shift:.0f} px")
    c = 1.15 * max(float(np.hypot(*(low - end).T).max()), 60)
    tiles = []
    for i in show:
        m = (end[i] + low[i]) / 2
        w = int(min(2 * c, v.W, v.H))
        x0, y0 = (int(np.clip(m[j] - w / 2, 0, q - w)) for j, q in ((0, v.W), (1, v.H)))
        up = 420 / w
        im = Image.fromarray(pics[i][y0 : y0 + w, x0 : x0 + w]).resize((420, 420), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        p, q = ((z - [x0, y0]) * up for z in (end[i], low[i]))
        dr.line((*p, *q), fill=(90, 255, 90), width=1)
        dr.ellipse((*(p - 7), *(p + 7)), outline=(255, 60, 60), width=2)
        tiles.append((f"{clock(t[i])} match {match[i]:.2f}", im, None))
    tag = f"{s:.2f}-{e:.2f}_{'-'.join(str(round(q)) for q in pen[:4])}"
    report_image(*save(sheet(tiles, 3, 420, 420), d, f"pen_check_{tag}.png"))
    print("  the red ring must sit on the pen's end and the green line run along the pen, in every picture")
    # most pens are about 14 times as long as they are thick
    span = float(np.median(np.hypot(*(low - end).T)))
    likely = float(np.clip(14 * pen[4] / span, 1.2, 20))
    measured = pen_path.reach_seen(t, end, low, seen_tip)
    if measured:
        likely = float(np.median([r for r, off in measured if off <= pen[4]] or [r for r, _ in measured]))
        for (at, x, y), (r, off) in zip(seen_tip, measured):
            print(f"tip at {clock(at)}: reach {r:.2f}, {off:.0f} px beside the pen's line")
            if off > pen[4]:
                print("  that is too far off: look at the point and at pen_check again")
    ink, straight = None, np.eye(2)
    if seen := pen_ink.look(t, end_, low_, likely):
        ink, straight = pen_ink.tidy(t, seen[0]), seen[2]
        likely = likely if measured else seen[1]
        if ink.sum() < 4:  # nothing looks like writing, so show it all
            ink = None
    near = (0.92, 1, 1.08) if measured else (0.7, 1, 1.4)
    reach = (
        [float(q) for q in a.reach.split(",")]
        if a.reach
        else [round(likely * q, 1 + bool(measured)) for q in near]
    )
    how = "the pen's width" if ink is None else "the pen's width and the way it moves"
    if measured:
        how = "the tip you pointed at"
    print(f"the tip should be at a reach of about {likely:.1f}, going by {how}")
    if ink is not None:
        edge = np.flatnonzero(np.diff(np.r_[0, ink, 0]))
        runs = [f"{t[a]:.2f}-{t[b - 1]:.2f}" for a, b in zip(edge[::2], edge[1::2])]
        print(
            f"ink, as far as the movement tells ({len(runs)} strokes): {', '.join(runs[:40])}{' ...' if len(runs) > 40 else ''}"
        )
    held = np.ones(n, bool) if ink is None else ink
    room = lambda q, on, W, H: min(
        W / max(1e-6, float(np.ptp(q[on, 0]))), H / max(1e-6, float(np.ptp(q[on, 1])))
    )
    cuts = sorted(parse_time(q) for q in a.cuts.split(",")) if a.cuts else []
    cuts = [q for q in cuts if t[0] < q < t[-1]]
    extra = 0.0 if a.turn == "auto" else float(a.turn)
    if cuts and not a.reach:  # one reach is enough when the path is split into rows
        reach = [round(likely, 1)]
    out, table = [], [t]
    for r in reach:
        tip = end_ + r * (low_ - end_)
        g = pen_path.even(t, tip)
        flat = tip
        if len(g) > 40:
            flat = pen_path.on_a_line(tip @ (straight @ pen_path.upright(g)).T, t, ink)
        c, z = math.cos(math.radians(extra)), math.sin(math.radians(extra))
        flat = smooth((flat - flat.mean(0)) @ np.array([[c, z], [-z, c]]))
        k = room(flat, held, 1100, 300)
        for q0, q1 in zip([t[0], *cuts], [*cuts, t[-1] + 1e-3]):
            on = (t >= q0) & (t < q1)
            if on.sum() < 4:
                continue
            part = f", {clock(q0)}-{clock(min(q1, t[-1]))}" if cuts else ""
            mine = on & held if (on & held).sum() > 3 else on
            big = k if not cuts else min(room(flat, mine, 1100, 1e9), 1.6 * k)
            label = f"reach {r:g}{part}, turned and stretched to look like writing on a line"
            out.append(pen_line(flat[on], t[on], label, 1240, big, None if ink is None else ink[on]))
        table += [tip[:, 0], tip[:, 1]]
    # drawings want the plain view: only sized, neither turned nor stretched
    r = min(reach, key=lambda q: abs(math.log(q / likely)))
    flat = end_ + r * (low_ - end_)
    flat = smooth(flat - flat.mean(0))
    out.append(
        pen_line(
            flat,
            t,
            f"reach {r:g}, as the camera sees it, for drawings",
            1240,
            room(flat, held, 1100, 420),
            ink,
        )
    )
    full = Image.new("RGB", (1240, sum(q.height for q in out)), "white")
    y = 0
    for q in out:
        full.paste(q, (0, y))
        y += q.height
    report_image(*save(full, d, f"pen_{tag}.png"))
    pale = (
        "pale where the pen was fast (often in the air)"
        if ink is None
        else "dotted where it seems to be in the air"
    )
    print(f"  the tip's path, blue early to red late, {pale}, small numbers = seconds")
    path = os.path.join(d, f"pen_{tag}.csv")
    head = "time," + ",".join(f"x_{r:g},y_{r:g}" for r in reach) + ",end_x,end_y,low_x,low_y,match,ink"
    np.savetxt(
        path,
        np.c_[np.stack(table, 1), end_, low_, match, held],
        delimiter=",",
        fmt="%.3f",
        header=head,
        comments="",
    )
    print(f"DATA {path}")


def cmd_count(v, a):
    """on-off pulses in one spot: lamps, flashes, taps, passes of a mark"""
    s, e = time_range(v, a)
    bx = parse_crop(v, a.box or die("--box x,y,w,h on the spot"))
    i0, i1 = v.at(s), v.at(e - 1e-3)
    k = min(1, 48 / max(bx[2:]))
    w, h = max(4, int(bx[2] * k)), max(4, int(bx[3] * k))
    X = np.stack([x.astype(np.float32).mean((0, 1)) for _, x in v.stream(i0, i1 + 1, w, h, bx)])
    base = np.median(X, 0)
    d = np.abs(X - base).max(1)
    hi = np.percentile(d, 99.5)
    if hi < 6:
        return print("nothing in that spot changes clearly")
    on = d > 0.5 * hi
    q = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    P = list(zip(q[::2], q[1::2]))
    t = v.pts[i0:]
    print(
        f"{len(P)} pulses (spot differs from its usual colour by more than {0.5 * hi:.0f} levels): "
        + ", ".join(f"{clock(t[p])} ({r - p} f)" for p, r in P[:80])
    )
    g = np.diff([t[p] for p, _ in P])
    if len(g):
        print(f"gaps: shortest {g.min():.3f} s, longest {g.max():.3f} s, average {g.mean():.3f} s")


def cmd_turns(v, a):
    """how far something round turns, from its middle: angle per frame, total, direction"""
    s, e = time_range(v, a)
    bx = parse_crop(v, a.box or die("--box x,y,w,h around the round thing, middle in the middle"))
    i0, i1 = v.at(s), v.at(e - 1e-3)
    d = min(160, max(48, min(bx[2:])))
    th = np.radians(np.arange(360))
    rr = np.linspace(0.25, 0.95, 20) * (d - 1) / 2
    X = np.clip((d - 1) / 2 + rr[:, None] * np.cos(th), 0, d - 1)
    Y = np.clip((d - 1) / 2 + rr[:, None] * np.sin(th), 0, d - 1)
    x0, y0 = X.astype(int), Y.astype(int)
    prev = None
    A, Q = [], []
    for i, f in v.stream(i0, i1 + 1, d, d, bx):
        p = f.astype(np.float32)[y0, x0]
        p = p - p.mean(1, keepdims=True)
        f_ = np.fft.rfft(p, axis=1)
        if prev is not None:
            c = np.fft.irfft((f_ * np.conj(prev)).sum((0, 2)), 360)
            k = int(c.argmax())
            l, r = c[k - 1], c[(k + 1) % 360]
            z = l - 2 * c[k] + r
            g = k + (0 if abs(z) < 1e-9 else 0.5 * (l - r) / z)
            A.append((g + 180) % 360 - 180)
            Q.append(
                c[k]
                / (math.sqrt(float((np.abs(f_) ** 2).sum() * (np.abs(prev) ** 2).sum())) * 2 / 360 + 1e-9)
            )
        prev = f_
    A = np.array(A)
    A[np.abs(A) < 0.3] = 0
    cum = np.cumsum(A)
    t = v.pts[i0 + 1 : i0 + 1 + len(A)]
    mov = np.nonzero(A)[0]
    if not len(mov):
        return print("it doesn't turn")
    print(
        f"net {'clockwise' if cum[-1] > 0 else 'counterclockwise'} {abs(cum[-1]) / 360:.2f} turns ({cum[-1]:+.0f} degrees), moving {clock(t[mov[0]])}-{clock(t[mov[-1]])}, fastest {np.abs(A).max() / v.dt / 360:.2f} turns a second, match {np.median(Q):.2f}"
    )
    if np.abs(A).max() > 150:
        print("some steps are near half a turn per frame: the direction can't be trusted at this frame rate")
    print(
        "time, total turns so far, turns a second: "
        + "; ".join(
            f"{clock(t[i])} {cum[i] / 360:+.2f} {np.mean(A[max(0, i - 2) : i + 3]) / v.dt / 360:+.2f}"
            for i in np.unique(np.linspace(0, len(A) - 1, 12).astype(int))
        )
    )
    print("evenly spoked wheels can fool it: check a mark with read")
