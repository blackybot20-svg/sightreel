"""info, overview, read, changes: what is in the picture."""

import math

import numpy as np
from PIL import Image, ImageDraw

from ..audio import HOPS_PER_SECOND
from ..changes import events, repeats, scan, stall_text, stalls
from ..sheets import layout, looks_same, save, sheet
from ..util import clock, die, font, parse_time
from ..video import parse_crop
from .common import curve, describe_event, info, pick_events, print_sound, report_image, sound, time_range


def cmd_info(v, a):
    info(v)


def cmd_overview(v, a):
    info(v)
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    B, T = scan(v)
    ev, g = events(v, B, T)
    S = sound(v)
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
    fz = stalls(v, B, g, ev)
    fz = [x for x in fz if s <= v.pts[x[0]] < e]
    if fz:
        print(
            "stalls: "
            + "; ".join(stall_text(v, x) for x in sorted(sorted(fz, key=lambda x: -x[2] * x[3])[:8]))
        )
    rest = [x for x in keep if x["kind"] != "cut"]
    if rest:
        print(f"short or sudden changes to look at ({more} weaker ones hidden, see changes):")
        [print(describe_event(v, x)) for x in rest]
    if S:
        print_sound(S, s, e, brief=True)
    report_image(*save(full, d, "overview.png"))
    print(
        "next: sightreel read FILE --start S --end E --fps N [--crop x,y,w,h]   |   timeline / motion / track / audio / speech / sync for the same range"
    )


def cmd_read(v, a):
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    crop = parse_crop(v, a.crop)
    cw, ch = crop[2:] if crop else (v.W, v.H)
    if a.times:
        ids = [v.at(parse_time(t)) for t in a.times.split(",")]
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
    if len(ids) > 400:
        die(f"{len(ids)} frames is too many for one read; shorten the range or lower --fps")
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
    for k in range(0, len(kept), per):
        im = sheet([(f"{clock(v.pts[i])} f{i}", x, None) for i, x in kept[k : k + per]], c, tw, th)
        if a.audio and v.audio and k + per >= len(kept):
            p = sound(v).picture(s, e, w=max(im.width, 900), h=300)
            f2 = Image.new("RGB", (max(im.width, p.width), im.height + p.height + 4))
            f2.paste(im, (0, 0))
            f2.paste(p, (0, im.height + 4))
            im = f2
        report_image(*save(im, d, f"{tag}{'_' + str(k // per + 1) if len(kept) > per else ''}.png"))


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
