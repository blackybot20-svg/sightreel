"""Pictures for the second look."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..util import font

COL = [(255, 80, 80), (80, 200, 255), (255, 210, 60), (120, 255, 120), (230, 130, 255), (255, 150, 60)]


def draw(F, things, path, times, box, cols, notes):
    box = F.box if box is None else box
    from .film import Plane
    from .track import Track

    things = [things] if isinstance(things, (Track, Plane, tuple)) else list(things)
    tr = [q for q in things if isinstance(q, Track)]
    if times is None:
        a, b = (min(m.t[0] for m in tr), max(m.t[-1] for m in tr)) if tr else (F.t[0], F.t[-1])
        times = np.linspace(a, b, 12 if not tr else 8)
    times = [float(t) for t in np.atleast_1d(times)]
    cols = min(cols, len(times))
    w = box[2] if box is not None else F.W
    tw = min(int(w * 3), 1600 // cols)
    k = tw / w
    ox, oy = (box[0], box[1]) if box is not None else (0, 0)
    tiles = []
    for n, (t, f) in enumerate(zip(times, F.frames(times, box, tw))):
        im = Image.fromarray(np.ascontiguousarray(f))
        d = ImageDraw.Draw(im)
        to = lambda p: ((p[0] - ox) * k, (p[1] - oy) * k)
        for c, q in enumerate(things):
            col = COL[c % len(COL)]
            if isinstance(q, Track) and q.box is not None:
                now = F.t[F.index(t)]
                j = int(np.argmin(abs(q.t - now)))
                if abs(q.t[j] - now) < 0.2:
                    x, y, ww, hh = q.box[j]
                    if ww > 0:
                        d.rectangle(
                            [*to((x, y)), *to((x + ww, y + hh))],
                            outline=col if q.sure[j] > 0 else (140, 140, 140),
                            width=2,
                        )
                    else:
                        a = to((x, y))
                        d.ellipse([a[0] - 3, a[1] - 3, a[0] + 3, a[1] + 3], outline=col, width=2)
                    d.text(to((x, y - 14 / k)), str(q.id), font=font(13), fill=col)
                past = q.t <= now + 1e-6
                if past.sum() > 1:
                    mid = q.box[past, :2] + q.box[past, 2:] / 2
                    if F._cam[0] is not None and not F.camera["still"]:
                        mid = F.stand(mid, q.t[past], now)
                    d.line([to(p) for p in mid], fill=col, width=2)
            elif isinstance(q, Plane):
                e = np.linalg.inv(q.H @ F._between(F.index(t), q.i))
                x0, y0, x1, y1 = *q.known.min(0), *q.known.max(0)
                for u in np.linspace(0, 1, 6):
                    for p in (
                        [(x0 + (x1 - x0) * u, y0), (x0 + (x1 - x0) * u, y1)],
                        [(x0, y0 + (y1 - y0) * u), (x1, y0 + (y1 - y0) * u)],
                    ):
                        z = np.c_[np.array(p), [1, 1]] @ e.T
                        d.line([to(v) for v in z[:, :2] / z[:, 2:]], fill=col, width=1)
            elif len(q) == 4:
                d.rectangle([*to(q[:2]), *to((q[0] + q[2], q[1] + q[3]))], outline=col, width=2)
        for z, far in ((0, tw), (1, im.height)):  # source pixels along two edges, for pointing at things
            step = next(q for q in (20, 50, 100, 200, 250, 500, 1000) if far / (q * k) <= 6.5)
            o = (ox, oy)[z]
            for u in range(int(-(-o // step)) * step, int(o + far / k), step):
                p = (u - o) * k
                if p < 24 and z == 1:
                    continue
                d.line(
                    [(p, im.height - 7), (p, im.height)] if z == 0 else [(0, p), (7, p)],
                    fill=(255, 255, 0),
                    width=1,
                )
                d.text(
                    (p + 2, im.height - 16) if z == 0 else (9, p - 6),
                    str(u),
                    font=font(11),
                    fill=(255, 255, 0),
                    stroke_width=1,
                    stroke_fill=(0, 0, 0),
                )
        s = f"{t:.3f}s" + (f"  {notes[n]}" if notes else "")
        d.rectangle([0, 0, 9 * len(s) + 8, 20], fill=(0, 0, 0))
        d.text((4, 2), s, font=font(14), fill=(255, 255, 255))
        tiles.append(np.asarray(im))
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    page = np.zeros((rows * (h + 4), cols * (w + 4), 3), np.uint8)
    for n, a in enumerate(tiles):
        y, x = divmod(n, cols)
        page[y * (h + 4) : y * (h + 4) + h, x * (w + 4) : x * (w + 4) + w] = a
    most = 1600
    if max(page.shape[:2]) > most:
        z = most / max(page.shape[:2])
        page = cv2.resize(page, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    Image.fromarray(page).save(path)
    return path


def plot(series, path, marks=()):
    """one or more Series under each other, to see a rhythm or a step at a glance"""
    series = [series] if not isinstance(series, (list, tuple)) else series
    W, H, L = 1200, 190, 70
    im = Image.new("RGB", (W, H * len(series) + 24), (18, 20, 26))
    d = ImageDraw.Draw(im)
    a, b = min(s.t[0] for s in series), max(s.t[-1] for s in series)
    X = lambda t: L + (t - a) / max(b - a, 1e-9) * (W - L - 12)
    for k, s in enumerate(series):
        y0, y1 = k * H + 22, (k + 1) * H - 8
        lo, hi = float(s.y.min()), float(s.y.max())
        Y = lambda v: y1 - (v - lo) / max(hi - lo, 1e-9) * (y1 - y0)
        for m in marks:
            d.line([X(m), y0, X(m), y1], fill=(110, 90, 30))
        d.line([(X(t), Y(v)) for t, v in zip(s.t, s.y)], fill=COL[k % len(COL)], width=2)
        d.text((L, k * H + 4), f"{s.name} {s.unit}", font=font(13), fill=(220, 220, 225))
        for v in (lo, hi):
            d.text((4, Y(v) - 7), f"{v:.4g}", font=font(12), fill=(150, 150, 160))
    for t in np.linspace(a, b, 9):
        d.text((X(t) - 12, H * len(series) + 4), f"{t:.2f}", font=font(12), fill=(150, 150, 160))
    im.save(path)
    return path
