"""Laying pictures out so that they stay readable inside a budget of visual tokens."""

import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from .util import die, font

MAXPX = 1988  # images past 2000 px are shrunk by Claude Code's Read tool; 1988 = 71 * 28
LAB, GAP = 20, 4  # label height above a tile, gap between tiles


def tokens(w, h):
    """Visual tokens Claude is billed for an image: 28 px patches (Anthropic vision docs)."""
    return math.ceil(w / 28) * math.ceil(h / 28)


def layout(n, cw, ch, budget, size=None, maxup=2.0):
    """(cols, rows, tile w, tile h, sheets). size = tile long edge; otherwise the largest tile that fits the budget."""
    if size:
        s = min(size / max(cw, ch), MAXPX / cw, (MAXPX - LAB) / ch)
        w, h = max(8, round(cw * s)), max(8, round(ch * s))
        c = max(1, (MAXPX + GAP) // (w + GAP))
        rmax = max(1, (MAXPX + GAP) // (h + LAB + GAP))
        while c * rmax > 1 and tokens(c * (w + GAP), rmax * (h + LAB + GAP)) > 4700:
            if rmax > 1:
                rmax -= 1
            else:
                c -= 1
        per = c * rmax
        if n < c:
            c = n
        return c, rmax, w, h, math.ceil(n / per)
    best = None
    for c in range(1, n + 1):
        r = math.ceil(n / c)
        lo = min((MAXPX - (c - 1) * GAP) / (c * cw), (MAXPX - r * (LAB + GAP)) / (r * ch), maxup)
        while lo > 0.01 and tokens(c * (cw * lo + GAP), r * (ch * lo + LAB + GAP)) > budget:
            lo *= 0.985
        if best is None or lo > best[0]:
            best = (lo, c, r)
    s, c, r = best
    return c, r, max(8, int(cw * s)), max(8, int(ch * s)), 1


def sheet(tiles, c, tw, th):
    """tiles = [(label, array or image, colour)]"""
    r = math.ceil(len(tiles) / c)
    c = min(c, len(tiles))
    im = Image.new("RGB", (c * (tw + GAP) - GAP, r * (th + LAB + GAP) - GAP), (24, 24, 28))
    d = ImageDraw.Draw(im)
    f = font(15)
    for k, (lab, a, col) in enumerate(tiles):
        x, y = (k % c) * (tw + GAP), (k // c) * (th + LAB + GAP)
        ff = f
        while ff.getlength(lab) > tw and ff.size > 9:
            ff = font(ff.size - 1)
        d.text((x + 2, y + LAB / 2), lab, font=ff, fill=col or (255, 225, 90), anchor="lm")
        im.paste(a if isinstance(a, Image.Image) else Image.fromarray(a), (x, y + LAB))
    return im


def places(ids, c, tw, th, crop, src):
    """where each tile of a sheet comes from: tile box in the picture, frame number, box in the source"""
    x, y, w, h = crop or (0, 0, *src)
    return [
        dict(
            tile=[(k % c) * (tw + GAP), (k // c) * (th + LAB + GAP) + LAB, tw, th],
            frame=int(i),
            source=[x, y, w, h],
        )
        for k, i in enumerate(ids)
    ]


def write(im, path):
    """a picture as PNG. the light setting takes a third of the time for 7 % more bytes, the pixels are the same"""
    im.save(path, compress_level=3)
    if os.path.getsize(path) > 3_500_000:  # too big a file may get shrunk on its way to the model
        im.save(path)


def save(im, d, name, tiles=None):
    p = os.path.join(d, name)
    write(im, p)
    if tiles:
        with open(p + ".json", "w") as f:
            json.dump(dict(size=im.size, tiles=tiles), f)
    return p, tokens(*im.size)


def from_picture(pics, box, frame=None):
    """a box in the pixels of a saved sheet: (frame number, box in source pixels). with more than one sheet, or when the
    box may reach over its tile, the frame says which tile is meant"""
    x, y, w, h = box
    best = None
    for pic in [pics] if isinstance(pics, str) else pics:
        try:
            with open(pic + ".json") as f:
                m = json.load(f)
        except OSError:
            die(
                f"{pic} doesn't remember its tiles. --on takes a picture made by overview, read, stills or follow"
            )
        for t in m["tiles"]:
            X, Y, W, H = t["tile"]
            over = max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))
            if over > 0 and frame in (None, t["frame"]):
                if best and best[2] != pic:
                    die(f"frame {frame} is in more than one of the pictures: give --on one picture at a time")
                if best is None or over > best[0]:
                    best = (over, t, pic)
    if not best:
        die(
            f"the box {','.join(f'{q:g}' for q in box)} is on no tile"
            + (f" of frame {frame}" if frame is not None else " of the picture")
        )
    X, Y, W, H = best[1]["tile"]
    a, b, c, d = best[1]["source"]
    x0, y0 = max(x, X), max(y, Y)
    x1, y1 = min(x + w, X + W), min(y + h, Y + H)
    return best[1]["frame"], (
        a + (x0 - X) * c / W,
        b + (y0 - Y) * d / H,
        (x1 - x0) * c / W,
        (y1 - y0) * d / H,
    )


def looks_same(a, b, thr=2.5):
    """True when no 8x8 patch differs by more than thr grey levels"""
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    if not h or not w:
        return False
    d = np.abs(a[:h, :w].astype(np.int16) - b[:h, :w]).max(2).reshape(h // 8, 8, w // 8, 8).mean((1, 3))
    return d.max() < thr
