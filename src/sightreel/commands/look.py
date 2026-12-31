"""info, overview, read, changes: what is in the picture."""

import math

import numpy as np
from PIL import Image, ImageDraw

from ..align import differences, go, line_up
from ..audio import HOPS_PER_SECOND
from ..changes import camera_verdict, components, events, repeats, scan, settled, stall_text, stalls
from ..motion import gray
from ..screen import recording
from ..sheets import from_picture, layout, looks_same, places, save, sheet
from ..util import beside as in_parallel
from ..util import clock, die, font, parse_time
from ..video import parse_crop
from .common import (
    MAYBE,
    beside,
    curve,
    describe_event,
    find_stalls,
    info,
    pick_events,
    print_recording,
    print_sound,
    report_image,
    sound,
    time_range,
)


def cmd_info(v, a):
    info(v)
    print_recording(v)


def cmd_overview(v, a):
    info(v)
    rec = print_recording(v)
    if v.dur > 180 and not (a.start or a.end or a.scene):
        print("a long video: `index` shows more of it and is quicker. this compares every frame, wait for it")
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    listen = in_parallel(lambda: sound(v, s, e))
    B, T = scan(v)
    ev, g = events(v, B, T)
    S = listen.result()
    cuts = [x for x in ev if x["kind"] == "cut" and s <= v.pts[x["i"]] < e]
    i0, i1 = v.at(s), v.at(e - 1e-3)
    # one frame per shot first, then even filling of the longest gaps
    n = min(a.frames, i1 - i0 + 1)
    ids = {i0}
    for x in sorted(cuts, key=lambda x: -x["score"])[: n // 2]:
        ids.add(min(i1, x["i"] + 2))
    while len(ids) < n:
        q = sorted(ids) + [i1 + 1]
        gap, k = max((q[j + 1] - q[j], j) for j in range(len(q) - 1))
        if gap < 2:
            break
        ids.add(q[k] + gap // 2)
    c, r, tw, th, _ = layout(len(ids), v.W, v.H, a.budget)
    tiles = [(f"{clock(v.pts[i])}", x, None) for i, x in v.grab(ids, tw, th)]
    im = sheet(tiles, c, tw, th)
    W = im.width
    hh = 150
    bar = Image.new("RGB", (W, hh), (16, 16, 20))
    dr = ImageDraw.Draw(bar)
    f = font(12)
    X = lambda t: (t - s) / (e - s) * W
    if S:
        for p, q in S.speech or []:
            dr.rectangle((X(p), 96, X(q), 134), fill=(24, 58, 44))
        lo = S.db[int(s * HOPS_PER_SECOND) : max(int(s * HOPS_PER_SECOND) + 1, int(e * HOPS_PER_SECOND))]
        curve(dr, (0, 96, W, 134), np.clip(lo + 60, 0, 60), (120, 190, 255), 60)
    gg = g[i0 : i1 + 1]
    curve(dr, (0, 26, W, 84), gg, (255, 170, 60), max(np.percentile(gg, 99.5) * 1.1, 1))
    for x in cuts:
        dr.line((X(v.pts[x["i"]]), 20, X(v.pts[x["i"]]), 84), fill=(255, 80, 200))
    for i in ids:
        dr.polygon([(X(v.pts[i]) - 4, 14), (X(v.pts[i]) + 4, 14), (X(v.pts[i]), 21)], fill=(255, 225, 90))
    st = next(q for q in (0.5, 1, 2, 5, 10, 30, 60, 300, 600, 1e9) if (e - s) / q <= W / 55)
    t = math.ceil(s / st) * st
    while t < e:
        dr.text((X(t) + 2, 7), f"{t:g}", font=f, fill=(200, 200, 90), anchor="lm")
        t += st
    dr.text(
        (2, 142),
        "orange: change per frame, pink: cuts, yellow: frames shown"
        + (", blue: loudness on green speech" if S else ""),
        font=font(11),
        fill=(150, 150, 160),
        anchor="lm",
    )
    full = Image.new("RGB", (W, im.height + hh))
    full.paste(im, (0, 0))
    full.paste(bar, (0, im.height))
    keep, more = pick_events(ev, s, e, v, a.top)
    print(
        f"cuts: {len(cuts)}" + (f" at {', '.join(clock(v.pts[x['i']]) for x in cuts[:40])}" if cuts else "")
    )
    print(camera_verdict(v, s, e, [v.pts[x["i"]] for x in cuts]))
    fz, own = find_stalls(v, rec, B, g, ev, s, e)
    if fz:
        print(
            "stalls: "
            + "; ".join(stall_text(v, x) for x in sorted(sorted(fz, key=lambda x: -x[2] * x[3])[:8]))
            + (MAYBE if rec else "")
        )
    if own:
        print(f"{own} short stalls left out: the recording's own")
    rest = [x for x in keep if x["kind"] != "cut"]
    if rest:
        print(f"short or sudden changes to look at ({more} weaker ones hidden, see changes):")
        [print(describe_event(v, x) + beside(rec, x["box"])) for x in rest]
    if S:
        print_sound(S, s, e, brief=True)
    report_image(*save(full, d, "overview.png", places(sorted(ids), c, tw, th, None, (v.W, v.H))))
    print(
        "next: sightreel read FILE --start S --end E --fps N [--crop x,y,w,h]   |   timeline / motion / track / audio / speech / sync for the same range\n"
        "drawn, rendered, played or generated, not filmed? these few frames don't show whether it MOVES right: sightreel review FILE"
    )


def crop_on(v, a):
    """the --crop box, in source pixels or in the pixels of the picture named with --on"""
    if a.crop and getattr(a, "on", None):
        try:
            box = [float(q) for q in a.crop.split(",")]
            _, b = from_picture(a.on, box)
        except (ValueError, TypeError):
            die("--crop is x,y,w,h")
        b = [max(1.01, q) for q in b[2:]]
        x, y = from_picture(a.on, box)[1][:2]
        crop = parse_crop(v, f"{x + 1e-3:.1f},{y + 1e-3:.1f},{b[0]:.1f},{b[1]:.1f}")
        print("crop in source pixels: " + ",".join(map(str, crop)))
        return crop
    return parse_crop(v, a.crop)


def brighter(x):
    """dark and flat pictures made readable: each part of the picture gets its own levels"""
    y = gray(x)
    h, w = y.shape
    n = 6
    lo, hi = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for j in range(n):
        for i in range(n):
            q = y[
                max(0, (j * h) // n - h // 12) : ((j + 1) * h) // n + h // 12,
                max(0, (i * w) // n - w // 12) : ((i + 1) * w) // n + w // 12,
            ]
            lo[j, i], hi[j, i] = np.percentile(q, (2, 98))
    big = lambda m: np.asarray(Image.fromarray(m).resize((w, h), Image.BICUBIC))
    a, b = big(lo), big(hi)
    span = np.maximum(b - a, 40)  # an even surface stays even
    z = np.clip((y - a) / span, 0, 1) ** 0.8 * 235 + 10
    return np.clip(x * (z / np.maximum(y, 6))[..., None], 0, 255).astype(np.uint8)


def _sharpest(v, ids, crop):
    """each frame asked for gives way to the sharpest one close to it"""
    gap = min(np.diff(ids).min() if len(ids) > 1 else v.fps / 2, v.fps / 2)
    r = max(1, int(gap // 2))
    cw, ch = crop[2:] if crop else (v.W, v.H)
    k = min(1.0, 480 / max(cw, ch))
    all_ = sorted({j for i in ids for j in range(max(0, i - r), min(v.n, i + r + 1))})
    if len(all_) > 1500:
        die("too many frames for --sharp; shorten the range or lower --fps")
    q = {}
    for i, x in v.grab(all_, max(16, int(cw * k)), max(16, int(ch * k)), crop):
        y = gray(x)
        q[i] = float(np.abs(np.diff(y, axis=0)).mean() + np.abs(np.diff(y, axis=1)).mean())
    return sorted(
        {max((j for j in range(max(0, i - r), min(v.n, i + r + 1)) if j in q), key=q.get) for i in ids}
    )


def _pieces(v, a, ids, crop, d):
    """a wide row of small things (a fan of cards, a line of text) in overlapping pieces, each enlarged"""
    x, y, w, h = crop
    n = a.pieces
    if not 2 <= n <= 8:
        die("--pieces takes 2 to 8")
    if len(ids) > 3:
        die(f"--pieces is for 1 to 3 moments, not {len(ids)}: give --times")
    pw = int(math.ceil(w / (n - 0.15 * (n - 1))))  # neighbours share 15%
    xs = [x + int(round(k * (w - pw) / (n - 1))) for k in range(n)]
    c, r, tw, th, _ = layout(len(ids) * n, pw, h, a.budget, a.size, maxup=4.0)
    for i in ids:
        tiles, at = [], []
        for k, q in enumerate(xs):
            box = (q, y, pw, h)
            tiles.append(
                (
                    f"{when(v.pts[i])} f{i} piece {k + 1} of {n}, x {q}-{q + pw}",
                    v.grab([i], tw, th, box)[0][1],
                    None,
                )
            )
            at += places([i], 1, tw, th, box, None)
        k = min(c, n)
        for j, t in enumerate(at):
            t["tile"] = [(j % k) * (tw + 4), (j // k) * (th + 24) + 20, tw, th]
        report_image(*save(sheet(tiles, k, tw, th), d, f"pieces_f{i}_{n}_{x}-{y}-{w}-{h}.png", at))
    print(
        f"each piece shares {xs[0] + pw - xs[1]} source px with the next: what stands there is shown twice, count it once"
    )


def cmd_read(v, a):
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    crop = crop_on(v, a)
    cw, ch = crop[2:] if crop else (v.W, v.H)
    if a.times:  # moments, and ranges filled at --fps
        ids = []
        for t in a.times.split(","):
            p, _, q = t.partition("-")
            if q:
                p, q, fps = parse_time(p), parse_time(q), min(a.fps or 2, v.fps * 1.001)
                ids += [v.at(p + k / fps) for k in range(int(math.floor((q - p) * fps + 1e-6)) + 1)]
            else:
                ids.append(v.at(parse_time(p)))
    elif a.frames:
        try:
            ids = [
                i
                for p in a.frames.split(",")
                for i in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)
                if 0 <= i < v.n
            ]
        except ValueError:
            die("--frames takes numbers and ranges: 120-135 or 28-31,127-130")
    else:
        fps = min(a.fps, v.fps * 1.001) if a.fps else min(v.fps, 12 / (e - s))
        ids = [v.at(s + k / fps) for k in range(int(math.ceil((e - s) * fps - 1e-6)))]
        ids = [i for i in ids if v.pts[i] < e]
    ids = sorted(set(ids))
    if not ids:
        die("no frames in that range")
    if a.sharp:
        ids = _sharpest(v, ids, crop)
    if len(ids) > 400:
        die(f"{len(ids)} frames is too many for one read; shorten the range or lower --fps")
    if a.pieces:
        return _pieces(v, a, ids, crop or (0, 0, v.W, v.H), d)
    c, r, tw, th, _ = layout(len(ids), cw, ch, a.budget, a.size)
    fr = v.grab(ids, tw, th, crop)
    kept, held = [], []
    for i, x in fr:
        if kept and not a.all and looks_same(kept[-1][1], x):
            held.append(i)
            continue
        kept.append((i, x))
    if held and not a.size:  # fewer tiles, so make them bigger
        c, r, tw, th, _ = layout(len(kept), cw, ch, a.budget)
        kept = v.grab([i for i, _ in kept], tw, th, crop)
    per = c * r if a.size else len(kept)
    print(
        f"{len(ids)} frames asked, {len(kept)} shown at {tw}x{th} (source {cw}x{ch}{' crop at ' + str(crop[0]) + ',' + str(crop[1]) if crop else ''}, 1 tile px = {cw / tw:.2f} source px)"
    )
    if held:
        print(
            f"left out, same as the frame before: {', '.join(clock(v.pts[i]) for i in held[:12])}{' ...' if len(held) > 12 else ''}"
        )
    if max(tw, th) < 220:
        print(
            "tiles are small: read fewer frames, or use --crop / a larger --budget, before trusting fine detail"
        )
    tag = f"read_f{ids[0]}-{ids[-1]}" + (f"_c{'-'.join(map(str, crop))}" if crop else "") + f"_{len(kept)}"
    if a.bright:
        kept = [(i, brighter(x)) for i, x in kept]
        print("brightness and contrast are raised in these pictures: don't judge colour or light from them")
    if a.turn:
        kept = [(i, np.rot90(x, -(a.turn // 90)).copy()) for i, x in kept]
        if a.turn % 180:
            tw, th = th, tw
            c = max(1, min(c, 1984 // (tw + 4)))
            per = min(per, c * max(1, 1988 // (th + 24)))
    for k in range(0, len(kept), per):
        im = sheet([(f"{when(v.pts[i])} f{i}", x, None) for i, x in kept[k : k + per]], c, tw, th)
        if a.audio and v.audio and k + per >= len(kept):
            p = sound(v, s, e).picture(s, e, w=max(im.width, 900), h=300)
            f2 = Image.new("RGB", (max(im.width, p.width), im.height + p.height + 4))
            f2.paste(im, (0, 0))
            f2.paste(p, (0, im.height + 4))
            im = f2
        tiles = None if a.turn else places([i for i, _ in kept[k : k + per]], c, tw, th, crop, (v.W, v.H))
        report_image(*save(im, d, f"{tag}{'_' + str(k // per + 1) if len(kept) > per else ''}.png", tiles))


def cmd_changes(v, a):
    s, e = time_range(v, a)
    B, T = scan(v)
    ev, g = events(v, B, T)
    keep, more = pick_events(ev, s, e, v, a.top)
    print(
        f"every frame compared ({v.n} frames). typical change per frame {np.median(g):.2f}, biggest {g.max():.1f}"
    )
    for x in keep:
        print(describe_event(v, x))
    fz = [x for x in stalls(v, B, g, ev) if s <= v.pts[x[0]] < e]
    for x in fz[:30]:
        print("  stall " + stall_text(v, x))
    if recording(v):
        print(
            "a screen recording: its recorder repeats and drops frames, so short stalls and gaps are its own"
        )
    q = repeats(v, B)[1:]
    if v.n > 10:
        print(f"repeated frames: {int(q.sum())} of {v.n - 1}")
    gap = np.diff(v.pts)
    odd = np.nonzero(gap > 1.8 * v.dt)[0]
    if len(odd):
        print(
            "gaps in the frame times: "
            + ", ".join(f"{clock(v.pts[i])} ({gap[i] * 1000:.0f} ms)" for i in odd[:15])
        )
    if more:
        print(f"{more} weaker local changes hidden (--top {a.top + more} shows all)")


def when(t):
    """a tile's time: past a minute also in plain seconds, which is what the commands take"""
    return clock(t) if t < 60 else f"{t:.1f} s = {int(t // 60)}:{t % 60:04.1f}"


def cmd_stills(v, a):
    """one sharp frame for every settled moment, in order"""
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    crop = parse_crop(v, a.crop)
    cw, ch = crop[2:] if crop else (v.W, v.H)
    got, scenes = settled(v, s, e, a.most)
    size = a.size or (None if len(got) <= 24 else 300)
    c, r, tw, th, _ = layout(len(got), cw, ch, a.budget, size)
    pics = dict(v.grab([g[0] for g in got], tw, th, crop))
    print(
        f"{len(got)} settled moments, the sharpest frame of each (between them something moves in, out or about):"
    )
    if len(got) <= 40:
        for n, (i, p, q, _) in enumerate(got):
            print(f"  {n + 1:>3}  {clock(v.pts[i])}  lasts {clock(v.pts[p])}-{clock(v.pts[q])}")
    if len(scenes) > 1:
        print(
            f"{len(scenes)} scenes, starting at (seconds): "
            + ", ".join(f"{v.pts[i]:.1f}" for i in scenes[:200])
        )
    per = c * r if size else len(got)
    many = len(scenes) > 1
    for k in range(0, len(got), per):
        part = got[k : k + per]
        im = sheet(
            [
                ((f"[{g[3]}] " if many else f"{n + k + 1}: ") + when(v.pts[g[0]]), pics[g[0]], None)
                for n, g in enumerate(part)
            ],
            c,
            tw,
            th,
        )
        name = f"stills_{s:.1f}-{e:.1f}" + (f"_{k // per + 1}" if len(got) > per else "") + ".png"
        report_image(*save(im, d, name, places([g[0] for g in part], c, tw, th, crop, (v.W, v.H))))
    if many:
        print("[n] is the scene a frame belongs to. every scene has at least one frame")


def _joined(boxes, gap):
    """boxes that touch or nearly touch are one thing. (amount, x, y, w, h), largest amount first"""
    boxes = [list(b) for b in boxes]
    again = True
    while again:
        again = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (n, x, y, w, h), (m, p, q, r, s) = boxes[i], boxes[j]
                if x < p + r + gap and p < x + w + gap and y < q + s + gap and q < y + h + gap:
                    X, Y = min(x, p), min(y, q)
                    boxes[i] = [n + m, X, Y, max(x + w, p + r) - X, max(y + h, q + s) - Y]
                    boxes.pop(j)
                    again = True
                    break
            if again:
                break
    return sorted(boxes, reverse=True)


def cmd_compare(v, a):
    """what is different between two moments, with the camera's move taken out"""
    d = v.outdir(a.out)
    if a.times:
        t = [parse_time(x) for x in a.times.split(",")]
        if len(t) != 2:
            die("--times takes two moments: 1.5,10.4")
    else:
        got, _ = settled(v, *time_range(v, a), 24)
        t = [v.pts[got[0][0]], v.pts[got[-1][0]]]
        print("no --times given: comparing the first and the last settled moment")
    k = min(1.0, 900 / max(v.W, v.H))
    w, h = int(v.W * k), int(v.H * k)
    ids = [v.at(x) for x in t]
    r = max(1, round(0.12 / v.dt))
    pair = []
    for i in ids:  # the sharpest frame close by
        near = v.grab(range(max(0, i - r), min(v.n, i + r + 1)), w, h)
        pair.append(max(near, key=lambda q: np.abs(np.diff(gray(q[1]), axis=1)).mean()))
    (i, p), (j, q) = pair
    fit = line_up(gray(p), gray(q))
    if not fit:
        c, _, tw, th, _ = layout(2, v.W, v.H, 2600)
        im = sheet([(f"{clock(v.pts[n])} f{n}", x, None) for n, x in v.grab([i, j], tw, th)], c, tw, th)
        print("the two views don't overlap enough to lay one over the other. judge by eye")
        return report_image(*save(im, d, f"compare_{i}-{j}.png"))
    H, good, of = fit
    D, Q, ok = differences(p, q, H)
    blk = 8
    gh, gw = h // blk, w // blk
    G = D[: gh * blk, : gw * blk].reshape(gh, blk, gw, blk).mean((1, 3))
    thr = max(a.min, float(np.percentile(G[G > 0], 50)) * 2.5 if (G > 0).any() else a.min)
    boxes = []
    for c in components(G > thr, 1):
        y0, x0 = c.min(0)
        y1, x1 = c.max(0) + 1
        amount = float(G[c[:, 0], c[:, 1]].sum())
        if len(c) >= 3 and amount > 90:
            boxes.append((amount, x0 * blk, y0 * blk, (x1 - x0) * blk, (y1 - y0) * blk))
    boxes = _joined(boxes, 3 * blk)[: a.top]
    c = np.array([[w / 2, h / 2], [w / 2 + 100, h / 2]])
    m = go(H, c)
    zoom = np.hypot(*(m[1] - m[0])) / 100
    print(
        f"{clock(v.pts[i])} against {clock(v.pts[j])}, second view laid over the first ({good} of {of} blocks fit; "
        f"between them the view slid {np.hypot(*(m[0] - c[0])) / w * 100:.0f}% of the width, zoom x{zoom:.2f}). "
        f"{ok.mean() * 100:.0f}% of the first view can be compared"
    )
    if good < 0.35 * of:
        print("weak fit: large boxes can come from the overlay, not from the scene")
    flat = lambda x, b: float(gray(x[b[1] : b[1] + b[3], b[0] : b[0] + b[2]]).std())
    if not boxes:
        print("nothing clearly different where both views can be seen")
    for n, (amount, *b) in enumerate(boxes):
        s0, s1 = flat(p, b), flat(Q, b)
        word = (
            "more detail there later: something came?"
            if s1 > 1.35 * s0
            else "less detail there later: something left?"
            if s0 > 1.35 * s1
            else "moved, turned or swapped?"
        )
        print(f"  {n + 1}: x,y,w,h={','.join(str(int(z / k)) for z in b)}  {word}")
    print(
        "boxes are leads: hands, shadows, and tall things seen from a new angle show up too. look at the pictures"
    )
    im = []
    f = font(22)
    for lab, x in (
        (f"{clock(v.pts[i])}", p),
        (f"{clock(v.pts[j])} laid over it", np.clip(Q, 0, 255).astype(np.uint8)),
    ):
        x = Image.fromarray(np.where(ok[..., None], x, x // 3).astype(np.uint8))
        dr = ImageDraw.Draw(x)
        for n, (_, X, Y, W_, H_) in enumerate(boxes):
            dr.rectangle((X, Y, X + W_, Y + H_), outline=(255, 225, 60), width=2)
            dr.text(
                (X + 4, Y + 3), str(n + 1), font=f, fill=(255, 225, 60), stroke_width=2, stroke_fill=(0, 0, 0)
            )
        im.append((lab, x, None))
    report_image(*save(sheet(im, 2 if w * 2 < 1980 else 1, w, h), d, f"compare_{i}-{j}.png"))
