"""Laying pictures out so that they stay readable inside a budget of visual tokens."""

import math
import os

import numpy as np
from PIL import Image, ImageDraw

from .util import font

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


def save(im, d, name):
    p = os.path.join(d, name)
    im.save(p)
    return p, tokens(*im.size)


def looks_same(a, b, thr=2.5):
    """True when no 8x8 patch differs by more than thr grey levels"""
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    if not h or not w:
        return False
    d = np.abs(a[:h, :w].astype(np.int16) - b[:h, :w]).max(2).reshape(h // 8, 8, w // 8, 8).mean((1, 3))
    return d.max() < thr
