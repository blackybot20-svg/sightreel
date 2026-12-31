"""order, layers: things whose order or number can't be seen in one frame."""

import sys

import numpy as np
from PIL import Image, ImageDraw

from ..layers import UP, agree, as_runs, falling, lines, merged, places, profile, read_weave, steady_view
from ..order import Wrong, work_out
from ..reveal import reveal
from ..sheets import MAXPX, save
from ..util import clock, die, font, parse_time
from ..video import parse_crop
from .common import report_image, time_range


def cmd_order(a):
    """the likely order after everything in the notes"""
    try:
        with sys.stdin if a.file == "-" else open(a.file, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        die(f"no such file: {a.file}")
    try:
        t, names, said, notes = work_out(text, a.tries, a.seed)
    except Wrong as e:
        die(str(e))
    print(f"{len(t)} things. after each step: how sure the best guess is, averaged over all places")
    print("\n".join("  " + s for s in said))
    show = lambda p, what, k: ", ".join(f"{what[i]} {p[i]:.2f}" for i in np.argsort(-p)[:k] if p[i] >= 0.02)
    asked = a.ask.replace(",", " ").split() if a.ask else notes.ask
    if asked:
        print("asked (share of the tries that fit all notes = how likely):")
    for q in asked:
        if q.isdigit() and 1 <= int(q) <= len(t):
            print(f"  place {q}: {show(t[int(q) - 1], names, 4) or 'nothing stands out'}")
        elif q.upper().replace("T", "10") in names or q in names:
            k = names.index(q if q in names else q.upper().replace("T", "10"))
            print(f"  {q}: place {show(t[:, k], range(1, len(t) + 1), 4)}")
        else:
            die(f"--ask {q}: neither a place from 1 to {len(t)} nor one of the things")
    print("all places, first or top one first:")
    row = [f"{i + 1} {names[p.argmax()]} {p.max():.2f}" for i, p in enumerate(t)]
    for i in range(0, len(row), 8):
        print("  " + " | ".join(row[i : i + 8]))
    best = [p.argmax() for p in t]
    if len(set(best)) < len(best) and len(names) >= len(t):
        print("some things are the best guess for two places: at most one of them is right")


def ticks(d, x, ys, words, side, col):
    """marks beside a picture, the words pushed apart where they would overlap"""
    f, last = font(13), -99
    for y, w in sorted(zip(ys, words)):
        d.line((x - 10 if side else x, y, x if side else x + 10, y), fill=col, width=1)
        if w:
            last = max(y, last + 13)
            d.text((x - 14 if side else x + 14, last), w, font=f, fill=col, anchor="rm" if side else "lm")


def cmd_layers(v, a):
    """count thin layers seen edge on, or read how two packets are woven into each other"""
    if not a.box and not (a.left and a.right):
        die(
            "give --box x,y,w,h on a narrow strip of the edge, or --left and --right: one strip where only the left packet's layers show, one for the right"
        )
    span = None
    if a.start is not None or a.end is not None:
        s, e = time_range(v, a)
        span = v.at(s), v.at(e - 1e-3)
        i = v.at(parse_time(a.at)) if a.at else sum(span) // 2
    else:
        i = v.at(parse_time(a.at or die("--at TIME: a moment when nothing moves")))
    try:
        a.count = [int(q) for q in a.count.split(",")] if a.count else None
    except ValueError:
        die("--count takes a number: 52, or 26,26 for the left and the right packet")
    total = sum(a.count) if a.count else 0
    boxes = [parse_crop(v, b) for b in (a.box or [a.left, a.right])]
    if not a.box and boxes[0][0] >= boxes[1][0]:
        die("--left must lie left of --right")
    if a.falls:
        return show_falls(
            v, a, span or die("--falls needs --start (both packets still held up) and --end"), boxes
        )
    pad = 8
    side = 0 if a.box else 2 * max(b[2] for b in boxes)  # room to read again a little further out
    x0, y0 = max(0, min(b[0] for b in boxes) - pad - side), max(0, min(b[1] for b in boxes) - pad)
    x1 = min(v.W, max(b[0] + b[2] for b in boxes) + pad + side)
    y1 = min(v.H, max(b[1] + b[3] for b in boxes) + pad)
    M, p, q = steady_view(v, i, (x0, y0, x1 - x0, y1 - y0), span=span)
    print(f"{clock(v.pts[p])}-{clock(v.pts[q])}: {min(24, q - p + 1)} still frames laid on each other")
    got, tops = [], []
    for x, y, w, h in boxes:
        c = M[(y - y0) * UP : (y - y0 + h) * UP, (x - x0) * UP : (x - x0 + w) * UP]
        got.append(lines(profile(c)[0]))
        tops.append((y - y0) * UP)
    if any(not b[1] for b in got):
        die("no fine lines in a box. take a strip 10 to 40 px wide, upright, over the edge of the stack only")
    size = min(2.0, MAXPX / (M.shape[1] + 300), MAXPX / M.shape[0], (1400 / max(M.shape)))
    im = Image.fromarray(M.clip(0, 255).astype(np.uint8)).resize(
        (int(M.shape[1] * size), int(M.shape[0] * size)), Image.LANCZOS
    )
    m = 150
    big = Image.new("RGB", (im.width + 2 * m, im.height), (16, 16, 20))
    big.paste(im, (m, 0))
    d = ImageDraw.Draw(big)
    for k, (x, y, w, h) in enumerate(boxes):  # what was read, to see that no strip reaches into the overlap
        q = [
            m + (x - x0) * UP * size,
            (y - y0) * UP * size,
            m + (x - x0 + w) * UP * size,
            (y - y0 + h) * UP * size,
        ]
        d.rectangle(q, outline=(120, 190, 255) if k == 0 else (255, 170, 60))
    if a.box:
        high = [(max(q[2] for q in b) - min(q[1] for q in b) + 1) / UP for b, _ in got]
        for k, ((bands, pitch), x) in enumerate(zip(got, boxes)):
            y = np.sort(places(bands))[::-1]
            of = (
                f", {high[k] / sum(high) * total:.1f} of {total} by height"
                if total and len(boxes) > 1
                else ""
            )
            print(f"strip {k + 1}: {len(y)} layers seen, {high[k]:.1f} px high{of}")
            words = [str(n) if n % 5 == 0 or n == len(y) else "" for n in range(1, len(y) + 1)]
            at = m + (x[0] - x0 + x[2]) * UP * size
            ticks(d, at, (y + tops[k]) * size, words, False, (255, 225, 90))
        if min(q / len(places(b)) for q, (b, _) in zip(high, got)) < 2:
            print("under 2 px a layer the lines run together: trust the height more than the count")
        return report_image(*save(big, v.outdir(a.out), f"layers_{v.pts[i]:.2f}.png"))
    reads = []
    for far in (0, 0.5, 1, 1.5):  # the same weave read at several places: what they disagree on is shaky
        cut = []
        for (x, y, w, h), sign in zip(boxes, (-1, 1)):
            x = x - x0 + int(sign * far * w)
            if x < 0 or (x + w) > x1 - x0:
                break
            cut.append(M[(y - y0) * UP : (y - y0 + h) * UP, x * UP : (x + w) * UP])
        r = read_weave(cut, tops, a.count) if len(cut) == 2 else None
        if r is None and not far:
            die(
                "the two strips don't fit together as one woven stack. are both boxes right beside the overlap?"
            )
        if r:
            reads.append(r)
    r = agree(reads)
    order, sure, short, seen, ys = r["order"], r["sure"], r["short"], r["seen"], r["at"]
    print(
        f"layers seen: {seen[0]} from the left, {seen[1]} from the right, {sum(seen)} together"
        + (f" of {total}" if total else "; --count N says how many there are and helps to place missed ones")
        + (
            f". {short} lines put right: thick lines hold the missing ones, faint or doubled ones were none"
            if short > 0
            else ""
        )
        + (" - too many: say how many each side has, --count 22,30" if short < 0 else "")
    )
    if r["pitch"] < 2.5:
        print(
            f"warning: {r['pitch']:.1f} px a layer is fine, neighbours melt together. one slip shifts every place above it"
        )
    print(
        f"woven, from the bottom (read at {len(reads)} places, {(sure > 0.85).mean() * 100:.0f}% of the layers sure, ? = shaky):"
    )
    print("  " + as_runs(order, sure))
    if r["other"] is not None:
        print(
            "a little further out it reads like this. one card shifts the rest, so find by eye where the two part:"
        )
        print("  " + as_runs(r["other"]))
    level = np.arange(1, len(order) + 1)
    for side, (y, box) in enumerate(zip(ys, boxes)):
        own = level[order == (side == 0)]
        words, k = [], 0
        while k < len(own):
            j = k
            while j + 1 < len(own) and own[j + 1] == own[j] + 1:
                j += 1
            words += [f"{own[k]}" if j == k else f"{own[k]}-{own[j]}"] + [""] * (j - k)
            k = j + 1
        at = m - 2 if side == 0 else m + im.width + 2
        ticks(
            d, at, np.sort(y)[::-1] * size, words, side == 0, (120, 190, 255) if side == 0 else (255, 170, 60)
        )
    report_image(*save(big, v.outdir(a.out), f"woven_{v.pts[i]:.2f}.png"))
    print(
        "the coloured boxes must hold lines of one side only, no tips of the other. the numbers beside the picture are places from the bottom: a wide gap on one side must hold as many layers as the other side shows there"
    )


def show_falls(v, a, span, boxes):
    """two held packets that drop their layers one by one: both strips over time, and when each layer left"""
    i0, i1 = span
    if a.box:
        die("--falls takes --left and --right: a strip on each held packet, near its loose end")
    r = falling(v, i0, i1, boxes, a.count, v.at(parse_time(a.at)) if a.at else None)
    if not r:
        die("no fine lines in a box at --start. take a strip over the edge of the held packet")
    side, i0 = r
    n = [len(s["at"]) for s in side]
    print(
        f"held at {clock(v.pts[i0])}: "
        + ", ".join(
            f"{name} packet {s['high'] / UP:.1f} px high, {s['seen']} lines seen, taken as {k} layers"
            for name, s, k in zip(("left", "right"), side, n)
        )
        + (
            ""
            if a.count
            else ". --count 26,26 (or 52) says how many there are, neighbours melt together easily"
        )
    )
    tl, tr = side[0]["left"], side[1]["left"]
    end = i1 + 1 - i0
    print(
        "in the order they left, lowest first ((L1 R1) = in the same frame, L1? = hangs on one frame, ?4 = 4 still there at --end):"
    )
    print("  " + merged(tl, tr, end))
    same = sum(1 for t in set(tl) & set(tr) if t < end)
    print(
        f"{same} moments where both sides dropped within one frame ({1000 * v.dt:.0f} ms): their order can't be seen"
    )
    w = max(3, min(14, 1700 // end))
    hs = [int(s["rows"].shape[1] * 0.75) for s in side]
    im = Image.new("RGB", (70 + w * end, sum(hs) + 60), (16, 16, 20))
    d = ImageDraw.Draw(im)
    f, y = font(12), 18
    for s, h, name, col in zip(side, hs, ("left", "right"), ((120, 190, 255), (255, 170, 60))):
        q = Image.fromarray(s["rows"].T.clip(0, 255).astype(np.uint8)).resize((w * end, h), Image.BILINEAR)
        im.paste(q, (70, y))
        d.text((4, y + 10), name, font=f, fill=col, anchor="lm")
        for k, (at, t) in enumerate(zip(s["at"], s["left"]), 1):
            if t < end:
                d.line((70 + w * t, y + at * 0.75 - 4, 70 + w * t, y + at * 0.75 + 4), fill=col, width=2)
            if k % 5 == 0:
                d.text((64, y + at * 0.75), str(k), font=f, fill=col, anchor="rm")
        y += h + 20
    for k in range(0, end, max(1, end // 16)):
        d.text((70 + w * k, 8), f"{v.pts[i0 + k]:.2f}", font=f, fill=(255, 225, 90), anchor="mm")
    report_image(*save(im, v.outdir(a.out), f"falls_{v.pts[i0]:.2f}-{v.pts[i1]:.2f}.png"))
    print(
        "each level line is one layer held in place; it ends where the mark stands. check a few by eye before you use the list"
    )


def cmd_reveal(v, a):
    """a word or a shape in moving noise, which no single picture holds"""
    s, e = time_range(v, a)
    crop = parse_crop(v, a.crop)
    i0 = v.at(max(s, v.pts[0]))
    last = (
        v.at(e - 1e-6) + 1
    )  # few pictures a second: more seconds then, twelve pictures if there are as many
    i1 = min(last, max(v.at(min(e, v.pts[i0] + a.seconds) - 1e-6) + 1, i0 + 12))
    im, found = reveal(v, i0, i1, crop)
    say = lambda d: f"{d[1]:+.1f},{d[0]:+.1f}"
    ground, shape = found[len(found) // 2]
    print(f"{i1 - i0} frames from {clock(v.pts[i0])} on. steps from frame to frame as x,y in px:")
    print(
        f"  the ground slides by {say(ground)}, "
        + (
            f"something else by {say(shape)}"
            if shape
            else "nothing else slides as one: the picture shows where that step does not fit"
        )
    )
    if ground[2] < 30:
        print("  no clear step at all: this is probably not a shape in moving noise")
    im = Image.fromarray(im)
    k = min(1.0, 760 / max(im.size))
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    report_image(*save(im, v.outdir(a.out), f"reveal_{s:.2f}.png"))
    print(
        "what goes another way than the ground stands out from it, bright or dark. thin bright outlines only, or streaks all over:"
        " nothing is hidden here, or it moves with the ground. screen recording: --crop to the video. unclear: another --start"
    )
