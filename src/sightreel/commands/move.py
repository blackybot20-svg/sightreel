"""motion, timeline, track, count, turns: how things move."""

import math

import numpy as np
from PIL import Image, ImageDraw

from ..changes import components
from ..motion import camera, describe, flow, gray, ncc
from ..sheets import save, sheet
from ..util import clock, compass, die, font, turbo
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
    rows = []
    for i in starts:
        ga, gb = gray(fr[i]), gray(fr[i + step])
        vec, ok, far, _ = flow(ga, gb)
        M, share, res = camera(vec, ok)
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
