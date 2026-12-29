"""match, light: what the light on a wall, a paper or a lamp tells."""

import os

import numpy as np
from PIL import Image, ImageDraw

from ..light import (
    COLS,
    ROWS,
    SIGNALS,
    THUMBS,
    Surface,
    alike,
    blinkers,
    find_picture,
    nearest,
    patches,
    plain,
    pulses,
    screen_light,
    sides,
    signals,
    spot_light,
    steady,
    switches,
    thumbs,
)
from ..sheets import save
from ..util import clock, die, font
from ..video import Video, parse_crop
from .common import report_image, time_range

SURE, LIKELY = 1.5, 1.3  # best evidence against the best a wrong video gets, from practice clips
LONGEST = 180
ROOM = 0.84  # a switched light moves at least this part of the picture at once; a hand near the camera less


def cmd_match(v, a):
    """which of some videos lit this surface, or which was filmed at the same time under the same light"""
    s, e = time_range(v, a)
    if e - s > LONGEST:
        e = s + LONGEST
        print(f"only {clock(s)}-{clock(e)} is compared; choose another part with --start and --end")
    if a.picture:
        return find_clip(v, a, s, e)
    speeds = [float(x) for x in a.speed.split(",")]
    t, P = patches(v, v.at(s), v.at(e - 1e-3) + 1, parse_crop(v, a.box))
    if t[-1] - t[0] < 4:
        die("light needs at least 4 seconds, better 20")
    keep = steady(P)
    S = sides(P, keep)
    y = signals(S, 0)
    d = y - np.median(y, 0)
    move = [100 * np.percentile(np.abs(d[:, q]), 90) for q in (0, 1, 2)]
    print(
        f"surface: {'box ' + a.box if a.box else 'whole picture'}, {clock(s)}-{clock(e)}; brightness swings by {move[0]:.1f}%, colour by {max(move[1:]):.1f}%"
        + (f"; {100 - keep.mean() * 100:.0f}% left out, it moves on its own" if keep.mean() < 0.97 else "")
    )
    W = Surface(t, S, speeds)
    rows = []
    for p in a.videos:
        c, ct, cS = screen_light(p)
        r = W.against(ct, cS)
        rows.append(dict(r, name=os.path.basename(p), v=c, t=ct, S=cS))
    rows.sort(key=lambda r: -r["ev"])
    luck = max([r["luck"] for r in rows] + [1e-9])
    best = rows[0]
    if best["ev"] <= 0:
        return print(
            "nothing to compare: the light on this surface doesn't change, or the videos are too short"
        )
    rest = [r["ev"] for r in rows[1:]] + [best["second"]]
    ratio = best["ev"] / max(luck, *rest)
    alone = best["ev"] / luck
    print(
        "evidence for each video at its best start (a video that can't be it, the same ones played backwards, reaches "
        f"{luck:.0f} by luck):"
    )
    for r in rows[:12]:
        if r["ev"] > LIKELY * luck:
            r["at"], r["speed"], r["by"] = W.place(r["t"], r["S"], r["at"], r["speed"])
        sp = f", at {r['speed']:.3f} times its speed" if abs(r["speed"] - 1) > 0.0015 else ""
        print(f"  {r['ev']:6.0f}  {r['name']}: {clock(s)} here is {stamp(r['at'])} there{sp}")
    if len(rows) > 12:
        print(f"  and {len(rows) - 12} more with less")
    # colours alone can agree by chance at three or four cuts; the right video also moves the brightness
    odd = move[0] > 5 and best["by"][0] < 0.04 * best["by"].sum() if "by" in best else False
    twin = [r for r in rows[1:] if r["ev"] > SURE * luck and r["ev"] > 0.62 * best["ev"]]
    if ratio >= LIKELY and odd:
        print(
            f"ANSWER: maybe {best['name']}: its colours fit ({ratio:.1f} times the next best), but the brightness does not follow it. look at the picture and try another part"
        )
    elif ratio >= SURE:
        print(f"ANSWER: {best['name']}, clear: {ratio:.1f} times the next best explanation")
    elif alone >= SURE and twin:
        print(
            f"ANSWER: {best['name']} and {', '.join(r['name'] for r in twin)} both fit far better than luck: they probably hold the same footage"
        )
    elif alone >= SURE:
        print(
            f"ANSWER: {best['name']} fits, but at more than one start: {alone:.1f} times luck, {ratio:.1f} times the next start"
        )
    elif ratio >= LIKELY:
        print(
            f"ANSWER: maybe {best['name']}, {ratio:.1f} times the next best explanation. under {SURE} it is wrong now and then: use a longer part, or a --box where the light changes most"
        )
    else:
        print(
            f"ANSWER: none of these fits better than luck ({ratio:.1f} times; {LIKELY} is the least that counts). either none was playing, or the light is too faint or the part too short"
        )
    report_image(*save(match_picture(W, rows[:2], s), v.outdir(a.out), f"match_{s:.2f}-{e:.2f}.png"))


def find_clip(v, a, s, e):
    """where a clip comes from: its pictures against those of longer videos"""
    i0, i1 = v.at(s), v.at(e - 1e-3) + 1
    q = thumbs(v, i0, i1, max(1, int(v.fps / THUMBS / 1.5)))
    if q[0][-1] - q[0][0] < 0.8:
        die("the search by picture needs at least a second")
    rows = []
    for p in a.videos:
        c = Video(p)
        T = thumbs(c)
        shape = min(1.0, (v.W / v.H) / (c.W / c.H))
        tries = {(k, f) for k in {1.0, shape if shape < 0.95 else 1.0} for f in (False, True)}
        for keep, flip in tries:
            o, y = find_picture(q, T, keep, flip)
            if not len(o):
                continue
            k = int(y.argmax())
            rows.append(
                dict(name=os.path.basename(p), v=c, like=float(y[k]), at=o[k], keep=keep, flip=flip, o=o, y=y)
            )
    if not rows:
        return print("every video given is shorter than this clip")
    rows.sort(key=lambda r: -r["like"])
    best = rows[0]
    fine_place(v, i0, i1, best)
    one = {}
    for r in rows:
        one.setdefault(r["name"], r)
    print(
        "likeness of the pictures at the best start, 1 = the same (over 0.9 is usual for the right place, wrong ones reach 0.3 to 0.8):"
    )
    for r in list(one.values())[:12]:
        how = (", only the middle of its width" if r["keep"] < 1 else "") + (
            ", mirrored" if r["flip"] else ""
        )
        print(f"  {r['like']:.3f}  {r['name']}: {clock(s)} here is {clock(r['at'])} there{how}")
    far = np.abs(best["o"] - best["at"]) > 1
    other = max(
        [float(best["y"][far].max()) if far.any() else 0] + [r["like"] for r in list(one.values())[1:]]
    )
    gain = (1 - other) / max(1 - best["like"], 0.004)
    if best["like"] < 0.8:
        print("ANSWER: this clip is in none of these videos, or it was changed too much")
    elif gain >= 1.5:
        print(
            f"ANSWER: {best['name']} from {clock(best['at'])} to {clock(best['at'] + e - s)}, clear: the next best place is {gain:.1f} times as far off"
        )
    else:
        rest = best["o"][best["y"] > best["like"] - 0.5 * (1 - best["like"]) - 0.01]
        print(
            f"ANSWER: {best['name']} most likely, but other places look nearly the same ({clock(rest.min())} to {clock(rest.max())} in it): a still view, or footage used twice. compare both with read"
        )


def fine_place(v, i0, i1, r):
    """the start of a clip to one frame of the longer video"""
    c = r["v"]
    j0, j1 = c.at(r["at"] - 0.5), min(c.n, c.at(r["at"] + v.pts[i1 - 1] - v.pts[i0] + 0.6) + 1)
    if j1 - j0 > 4000:
        return
    tq, Q = thumbs(v, i0, i1, 1)
    tc, C = thumbs(c, j0, j1, 1)
    a, b = plain(Q), plain(C[:, :, ::-1] if r["flip"] else C, r["keep"])
    best = []
    for d in np.arange(-0.45, 0.46, min(v.dt, c.dt) / 2):
        g = tq - tq[0] + r["at"] + d
        ok = (g >= tc[0] - 0.02) & (g <= tc[-1] + 0.02)
        if ok.mean() > 0.6:
            best.append((float(alike((a[ok] * b[nearest(tc, g[ok])]).sum(2).mean(0))), -abs(d), d))
    if best:
        r["like"], _, d = max(best)
        r["at"] = max(0.0, r["at"] + d)


def stamp(t):
    return clock(t) if t >= 0 else f"{-t:.2f} s before the start"


def match_picture(W, rows, s):
    """the light of the surface against what each video would do to it"""
    drawn = [W.drawn(r["t"], r["S"], r["at"], r["speed"]) for r in rows]
    j = int(np.argmax(drawn[0][3]))
    wide, high, left = 1400, 200, 12
    im = Image.new("RGB", (wide, 34 + len(rows) * (high + 34) + 20), (24, 24, 28))
    d = ImageDraw.Draw(im)
    f, g = font(17), font(13)
    d.text((left, 8), f"{SIGNALS[j]} on the surface, slow drift taken out", font=f, fill=(255, 225, 90))
    d.text(
        (wide - left, 8),
        "yellow: recorded    blue: what this video would cause there",
        font=g,
        fill=(200, 200, 205),
        anchor="ra",
    )
    t, y = drawn[0][0], drawn[0][1][:, j]
    top = np.percentile(np.abs(y), 99) * 1.25 + 1e-9
    X = lambda k: left + t[k] / t[-1] * (wide - 2 * left)
    for n, (r, (_, _, fit, q)) in enumerate(zip(rows, drawn)):
        y0 = 34 + n * (high + 34)
        d.rectangle((left, y0 + 24, wide - left, y0 + 24 + high), fill=(34, 34, 40))
        d.text(
            (left, y0 + 4),
            f"{'best' if n == 0 else 'second'}: {r['name']} from {stamp(r['at'])}: explains {max(0, q[j]) * 100:.0f}% of this curve",
            font=f,
            fill="white",
        )
        mid = y0 + 24 + high / 2
        for c, col, w in ((fit[:, j], (90, 170, 255), 4), (y, (255, 215, 70), 2)):
            z = mid - np.clip(c / top, -1, 1) * (high / 2 - 4)
            d.line([(X(k), float(z[k])) for k in range(len(t))], fill=col, width=w)
    b = im.height - 18
    step = next(q for q in (1, 2, 5, 10, 20, 30, 60) if t[-1] / q <= 14)
    for q in range(0, int(t[-1]) + 1, step):
        x = left + q / t[-1] * (wide - 2 * left)
        d.text((x, b), f"{s + q:g} s", font=g, fill=(200, 200, 205))
        d.line((x, b - 5, x, b), fill=(200, 200, 205))
    return im


def cmd_light(v, a):
    """lamps and room light: when they are switched, which spot blinks and in what pattern"""
    s, e = time_range(v, a)
    if e - s > 600:
        e = s + 600
        print(f"only {clock(s)}-{clock(e)} is read; choose another part with --start and --end")
    i0, i1 = v.at(s), v.at(e - 1e-3) + 1
    t, P = patches(v, i0, i1)
    cell = lambda r, c: f"{int(c * v.W / COLS)},{int(r * v.H / ROWS)},{v.W // COLS},{v.H // ROWS}"
    found = switches(t, P)
    W = [w for w in found if w["part"] >= ROOM]
    weak = [w for w in found if w["part"] < ROOM]
    curves = [("whole picture", P.mean((1, 2, 3)))]
    if W:
        print(f"light switched {len(W)} time{'s' if len(W) > 1 else ''}:")
        for w in W:
            r, c = divmod(w["spot"], COLS)
            print(
                f"  {clock(w['t'])} {'ON' if w['glow'] > 0 else 'OFF'}: the brightest patches get {np.exp(w['glow']):.2g} times as bright (most at {cell(r, c)}), {w['part'] * 100:.0f}% of the picture jumps by {np.exp(w['jump']):.2g} times"
                + (
                    " the other way: that is the camera's exposure answering"
                    if w["glow"] * w["jump"] < 0
                    else ""
                )
            )
        print(
            "  look at each: read --times "
            + ",".join(f"{max(0, w['t'] - 0.3):.2f},{w['t'] + 0.7:.2f}" for w in W[:8])
        )
    else:
        print(
            "no light is switched here: no moment when most of the picture jumps in brightness together with its brightest spot. a lamp too weak to light the room can be missed: give it a --box"
        )
    if weak:
        print(
            "  weaker moments, mostly something large passing: "
            + ", ".join(f"{clock(w['t'])} ({w['part'] * 100:.0f}% of the picture)" for w in weak[:12])
        )
    if a.box:
        for n, b in enumerate(a.box):
            name, box = b.split("=", 1) if "=" in b else (f"spot {n + 1}", b)
            bx = parse_crop(v, box)
            x, against = spot_light(v, i0, i1, bx)
            tt = v.pts[i0 : i0 + len(x)]
            if pulses(tt, against)[1] > pulses(tt, x)[1] - 0.05 and np.ptp(against) > 0.25 * np.ptp(x):
                x = against
            curves.append((name, x))
            print(f"{name} ({box}): " + rhythm_of(tt, x, v.dt))
    else:
        B = blinkers(t, P)
        for n, (r, c, p, two, swing) in enumerate(B):
            x = P[:, r, c].mean(1) / np.median(P.mean(3), (1, 2))
            curves.append((f"blinks {n + 1}", x))
            print(
                f"may blink {n + 1} (a lamp, or something waved there: look) at {cell(r, c)}: "
                + rhythm_of(t, x, t[1] - t[0])
            )
        if not B:
            print("no spot blinks by itself")
    report_image(*save(light_picture(t, curves, W, s, e), v.outdir(a.out), f"light_{s:.2f}-{e:.2f}.png"))


def rhythm_of(t, x, dt):
    """one spot's pulses in words: how many, how long, how fast, the pattern"""
    p, two = pulses(t, x)
    if x.max() - x.min() < 0.004 or not p:
        return "stays the same"
    if two < 0.7:
        return f"changes by {100 * (x.max() - x.min()):.0f} of 100, but not between two levels: not a lamp switching, or the box holds something that moves"
    end = lambda q: t[q] if q < len(t) else t[-1] + dt
    on = np.array([end(b) - t[a] for a, b in p])
    out = f"on {len(p)} time{'s' if len(p) > 1 else ''}, {100 * on.sum() / (end(len(t)) - t[0]):.0f}% of the time"
    if len(p) > 2:
        gap = np.diff([t[a] for a, _ in p])
        k = np.median(gap)
        out += (
            f", every {k:.3f} s ({1 / k:.2f} a second)"
            if gap.std() < 0.2 * k
            else f", uneven: gaps {gap.min():.2f}-{gap.max():.2f} s"
        )
        if min(on.min(), (gap - on[:-1]).min()) < 1.6 * dt:
            out += f". some are as short as one frame ({dt * 1000:.0f} ms), so it may really blink faster than this video can show"
        inner = on[1:-1] if len(on) > 4 else on
        cut = (inner.max() * inner.min()) ** 0.5
        if inner.max() > 1.8 * inner.min():
            out += (
                ". pattern (- long, . short, / a pause): "
                + "".join(
                    ("-" if o > cut else ".")
                    + ("/" if q < len(gap) and gap[q] - o > 2.2 * np.median(gap - on[:-1]) else "")
                    for q, o in enumerate(on)
                )[:120]
            )
    return (
        out
        + ". on at "
        + ", ".join(f"{clock(t[a])}-{clock(end(b))}" for a, b in p[:16])
        + (f" and {len(p) - 16} more" if len(p) > 16 else "")
    )


def light_picture(t, curves, W, s, e):
    """brightness of the picture and of each spot over time, switches marked"""
    wide, high, left = 1400, 90, 130
    im = Image.new("RGB", (wide, len(curves) * (high + 8) + 26), (24, 24, 28))
    d = ImageDraw.Draw(im)
    f, g = font(15), font(13)
    at = lambda q: left + (q - s) / max(e - s, 1e-6) * (wide - left - 12)
    for n, (name, x) in enumerate(curves):
        y0 = n * (high + 8) + 4
        d.rectangle((left, y0, wide - 12, y0 + high), fill=(34, 34, 40))
        d.text((6, y0 + high / 2), name[:15], font=f, fill=(255, 225, 90), anchor="lm")
        lo, hi = x.min(), x.max()
        z = y0 + high - 4 - (x - lo) / max(hi - lo, 1e-4) * (high - 8)
        tt = np.linspace(t[0], t[-1], len(x))
        d.line([(at(q), float(h)) for q, h in zip(tt, z)], fill=(255, 255, 255), width=2)
    for w in W:
        d.line(
            (at(w["t"]), 4, at(w["t"]), im.height - 24),
            fill=(90, 230, 90) if w["glow"] > 0 else (255, 80, 80),
        )
        d.text((at(w["t"]) + 3, 6), "on" if w["glow"] > 0 else "off", font=g, fill="white")
    step = next((q for q in (0.5, 1, 2, 5, 10, 20, 30, 60) if (e - s) / q <= 16), 120)
    for q in np.arange(np.ceil(s / step) * step, e, step):
        d.text((at(q), im.height - 14), f"{q:g} s", font=g, fill=(200, 200, 205), anchor="mm")
    return im
