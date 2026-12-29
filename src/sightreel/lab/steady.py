"""A long or moving film held still, and what goes along a path drawn as one picture: time to the right, the path upwards."""

import hashlib
import os
import zipfile
from collections import namedtuple

import numpy as np
from PIL import Image, ImageDraw

from ..latest import resolve
from ..util import die, font
from ..video import Video
from .series import Series

try:
    import cv2
except ImportError:
    cv2 = None


VERSION = 1
Pass = namedtuple("Pass", "t speed long colour clear")


def _go(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


class Steady:
    """the film laid over one of its own frames. All places are pixels of that frame (at), as if the camera never moved.
    .t times, .ids frame numbers, .M[j] 3x3 from a resting place to its pixel in frame j, .off[j] miss in pixels (nan: not held)"""

    def __init__(self, path, start=None, end=None, rate=15.0, at=None, leave_out=(), only=None):
        if cv2 is None:
            die("the lab needs two more packages: pip install 'sightreel[lab]'")
        self.v = v = Video(resolve(str(path)))
        a, b = v.at(start) if start else 0, v.at(end - 1e-6) + 1 if end else v.n
        self.step = max(1, round(v.fps / rate))
        self.ids = np.arange(a, b, self.step)
        self.t = v.pts[self.ids]
        self.W, self.H = v.W, v.H
        k = int(np.argmin(abs(self.t - (self.t[len(self.t) // 2] if at is None else at))))
        self.at = float(self.t[k])
        self._kept(k, leave_out, only)

    def _kept(self, k, leave_out, only):
        """worked out once for a film and kept, so the next script starts at once"""
        key = f"{self.ids[0]}-{self.ids[-1]}-{self.step}-{k}-{leave_out}-{only}"
        d = os.path.join(self.v.outdir(), f"steady{VERSION}-{hashlib.md5(key.encode()).hexdigest()[:12]}.npz")
        try:
            with np.load(d, allow_pickle=False) as f:
                self.M, self.off, self.sure = f["M"], f["off"], f["sure"]
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            self._still(k, leave_out, only)
            with open(d + str(os.getpid()), "wb") as f:
                np.savez(f, M=self.M, off=self.off, sure=self.sure)
            os.replace(d + str(os.getpid()), d)

    def _still(self, k, leave_out, only):
        """for every frame the way from the resting picture into it, always measured against that picture, so nothing adds up"""
        v = self.v
        s = min(
            1.0, 960 / max(v.W, v.H), (1.2e9 / (len(self.ids) * v.W * v.H)) ** 0.5
        )  # all grey frames fit in memory
        w, h = max(2, round(v.W * s)), max(2, round(v.H * s))
        grey = lambda f: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        ref = grey(v.grab([int(self.ids[k])], w, h)[0][1])
        mask = np.zeros((h, w), np.uint8) if only else np.full((h, w), 255, np.uint8)
        for boxes, val in ((only or (), 255), (leave_out, 0)):
            for x, y, bw, bh in boxes:
                x0, y0 = (max(0, int(q * s)) for q in (x, y))
                mask[y0 : int((y + bh) * s), x0 : int((x + bw) * s)] = val
        n = len(self.ids)
        # corners spread over the whole picture, a few in every tile
        pts = []
        for y in range(0, h, h // 6 + 1):
            for x in range(0, w, w // 8 + 1):
                m = np.zeros_like(mask)
                m[y : y + h // 6 + 1, x : x + w // 8 + 1] = mask[y : y + h // 6 + 1, x : x + w // 8 + 1]
                p = cv2.goodFeaturesToTrack(ref, 14, 0.01, 7, mask=m)
                if p is not None:
                    pts.append(p[:, 0])
        if not pts:
            die("nothing to hold on to: no corners in the part that should rest")
        pts = np.concatenate(pts).astype(np.float32)
        G = np.zeros((n, h, w), np.uint8)
        for j, (_, f) in enumerate(v.stream(int(self.ids[0]), int(self.ids[-1]) + 1, w, h, step=self.step)):
            G[j] = grey(f)
        S = np.diag([s, s, 1.0])
        self.M, self.off, self.sure = np.tile(np.eye(3), (n, 1, 1)), np.full(n, np.nan), np.zeros(n)
        sift = cv2.SIFT_create(1500)
        seen = {}
        lk = dict(winSize=(21, 21), maxLevel=3)

        def solve(q, ok, least):
            if ok.sum() < 8:
                return None
            H, inl = cv2.findHomography(pts[ok], q[ok], cv2.RANSAC, 1.2)
            if H is None or inl.sum() < max(8, least * ok.sum()):
                return None
            on = np.nonzero(ok)[0][inl[:, 0] > 0]
            return H, on, float(np.median(np.linalg.norm(_go(H, pts[on]) - q[on], axis=1)))

        def afresh(j):
            if "ref" not in seen:
                seen["ref"] = sift.detectAndCompute(ref, mask)
            (ka, da), (kb, db) = seen["ref"], sift.detectAndCompute(G[j], None)
            if da is None or db is None or len(kb) < 8:
                return None
            m = [
                a for a, *b in cv2.BFMatcher().knnMatch(da, db, 2) if b and a.distance < 0.75 * b[0].distance
            ]
            if len(m) < 10:
                return None
            H, inl = cv2.findHomography(
                np.float32([ka[q.queryIdx].pt for q in m]),
                np.float32([kb[q.trainIdx].pt for q in m]),
                cv2.RANSAC,
                3,
            )
            return H if H is not None and inl.sum() >= 10 else None

        for way in (range(k, n), range(k, -1, -1)):
            H, lost = np.eye(3), 0
            for j in way:
                got = None
                for tries in range(2):
                    if tries:
                        H = afresh(j) if lost < 3 or lost % 5 == 0 else None
                        if H is None:
                            break
                    first = _go(H, pts).astype(np.float32)
                    far = (
                        abs(np.linalg.det(H[:2, :2]) - 1) > 0.15
                        or abs(H[2, :2]).max() * w > 0.1
                        or abs(H[0, 1]) > 0.1
                    )
                    if far:  # turned or zoomed: compare with the resting picture as it would look from here
                        look = cv2.warpPerspective(ref, H, (w, h))
                        q, ok, e = cv2.calcOpticalFlowPyrLK(look, G[j], first, None, **lk)
                    else:
                        q, ok, e = cv2.calcOpticalFlowPyrLK(
                            ref, G[j], pts, first.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk
                        )
                    ok = (ok[:, 0] > 0) & (e[:, 0] < 25) & (q > 2).all(1) & (q < [w - 3, h - 3]).all(1)
                    got = solve(q, ok, 0.3)
                    if got:
                        break
                if got:
                    H, on, miss = got
                    lost = 0
                    self.M[j] = np.linalg.inv(S) @ H @ S
                    self.off[j], self.sure[j] = miss / s, len(on) / max(1, ok.sum())
                else:
                    lost += 1
                    H = self.M[j - (1 if way.step > 0 else -1)] if j != k else np.eye(3)
                    self.M[j] = H
                    H = S @ H @ np.linalg.inv(S)

    def __repr__(self):
        bad = np.isnan(self.off)
        c = np.array([[self.W / 2, self.H / 2]])
        go = np.array([_go(M, c)[0] - c[0] for M in self.M])
        reach = np.abs(go).max(0)
        s = (
            f"Steady({len(self.t)} frames, {self.t[0]:.2f} to {self.t[-1]:.2f} s, places are pixels of the frame at {self.at:.2f} s;"
            f" held still within {np.nanmedian(self.off):.2f} px (worst {np.nanmax(self.off):.2f}), the camera had moved up to"
            f" {reach[0]:.0f} x {reach[1]:.0f} px"
        )
        if bad.any():
            s += f"; NOT held in {bad.sum()} frames, around {', '.join(f'{q:.2f}' for q in self.t[bad][:: max(1, bad.sum() // 6)][:6])} s"
        return s + ")"

    def _stream(self, times=None):
        a, b = int(self.ids[0]), int(self.ids[-1]) + 1
        for j, (_, f) in enumerate(self.v.stream(a, b, self.W, self.H, step=self.step)):
            yield j, f

    def frames(self, times, box=None):
        """the pictures at these times, held still"""
        J = [int(np.argmin(abs(self.t - t))) for t in times]
        got = dict(self.v.grab([int(self.ids[j]) for j in J], self.W, self.H))
        x, y, w, h = (int(q) for q in box) if box else (0, 0, self.W, self.H)
        to = np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])
        lay = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        return [cv2.warpPerspective(got[int(self.ids[j])], self.M[j] @ to, (w, h), flags=lay) for j in J]

    def frame(self, t, box=None):
        return self.frames([t], box)[0]

    def crops(self, places, path="crops.png", size=64, cols=12, scale=2):
        """a close look at many moments at once: places [(t, x, y) or (t, x, y, label)], places as in the resting picture"""
        places = sorted(places, key=lambda p: p[0]) if cols != 2 else list(places)
        J = [int(np.argmin(abs(self.t - p[0]))) for p in places]
        got = {}
        for c in range(0, len(J), 40):  # a few frames at a time
            part = sorted(set(J[c : c + 40]))
            frames = dict(self.v.grab([int(self.ids[j]) for j in part], self.W, self.H))
            for n in range(c, min(c + 40, len(J))):
                _, x, y, *_ = places[n]
                to = np.array([[1 / scale, 0, x - size / 2], [0, 1 / scale, y - size / 2], [0, 0, 1.0]])
                f = frames[int(self.ids[J[n]])]
                got[n] = cv2.warpPerspective(
                    f, self.M[J[n]] @ to, (size * scale,) * 2, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
        s, f = size * scale + 2, font(12)
        page = Image.new("RGB", (cols * s, -(-len(places) // cols) * s))
        d = ImageDraw.Draw(page)
        for n, p in enumerate(places):
            x, y = n % cols * s, n // cols * s
            page.paste(Image.fromarray(got[n]), (x, y))
            text = f"{p[0]:.1f}" + (f" {p[3]}" if len(p) > 3 else "")
            d.rectangle((x, y, x + d.textlength(text, font=f) + 4, y + 15), fill=(0, 0, 0))
            d.text((x + 2, y + 1), text, fill=(255, 225, 90), font=f)
        page.save(path)
        return path

    def empty(self, path=None, n=31):
        """the place without what passes through it: the middle value of many frames"""
        idx = np.unique(np.linspace(0, len(self.t) - 1, n).round().astype(int))
        im = np.median(np.stack(self.frames(self.t[idx])), 0).astype(np.uint8)
        if path:
            Image.fromarray(im).save(path)
        return im

    def film(self, path, height=720):
        """writes the steadied film"""
        import subprocess

        k = min(1.0, height / self.H)
        w, h = int(self.W * k) // 2 * 2, int(self.H * k) // 2 * 2
        cmd = f"ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r {self.v.fps / self.step:.4f} -i - -c:v libx264 -crf 20 -pix_fmt yuv420p".split()
        p = subprocess.Popen([*cmd, str(path)], stdin=subprocess.PIPE)
        D = np.diag([1 / k, 1 / k, 1])
        for j, f in self._stream():
            p.stdin.write(
                cv2.warpPerspective(
                    f, self.M[j] @ D, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP
                ).tobytes()
            )
        p.stdin.close()
        p.wait()
        return path

    def strips(self, paths, wide=5):
        """{name: [(x, y), ...]}: each path walked in every frame. A path can be straight, bent, or a ring (end it where it began).
        wide: how many pixels across the path are averaged. Gives {name: Strip}"""
        lines = {}
        for name, p in paths.items():
            p = np.asarray(p, float)
            leg = np.linalg.norm(np.diff(p, axis=0), axis=1)
            far = np.r_[0, np.cumsum(leg)]
            n = max(24, int(round(far[-1])) + 1)
            d = np.linspace(0, far[-1], n)
            q = np.c_[np.interp(d, far, p[:, 0]), np.interp(d, far, p[:, 1])]
            g = np.gradient(q, axis=0)
            side = np.c_[-g[:, 1], g[:, 0]] / np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
            lines[name] = (
                d,
                q,
                np.concatenate([q + side * o for o in np.linspace(-wide / 2, wide / 2, max(1, int(wide)))]),
            )
        out = {name: np.zeros((len(self.t), len(q), 3), np.uint8) for name, (_, q, _) in lines.items()}
        for j, f in self._stream():
            for name, (_, q, many) in lines.items():
                m = _go(self.M[j], many).astype(np.float32).reshape(-1, len(q), 2)
                out[name][j] = cv2.remap(
                    f, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
                ).mean(0)
        return {name: Strip(name, self.t, lines[name][0], lines[name][1], im) for name, im in out.items()}


class Strip:
    """one path over time. .im[time, place] in colour, .t seconds, .d pixels along the path, .at(d) the place in the picture"""

    def __init__(self, name, t, d, places, im):
        self.name, self.t, self.d, self.places, self.im = name, t, d, places, im

    def at(self, d):
        return tuple(float(np.interp(d, self.d, self.places[:, k])) for k in (0, 1))

    @property
    def moved(self):
        """how much every point differs from its usual look, slow light changes taken out. Same shape as im, 0 to 255"""
        x = self.im.astype(np.float32)
        return np.clip(np.abs(x - self._usual(x)).max(2), 0, 255)

    def _usual(self, x):
        """the empty path under the light of each moment (clouds, a camera that sets its brightness anew)"""
        usual = np.median(x, 0)
        for _ in range(2):
            gain = np.median((x + 8) / (usual + 8), axis=(1, 2), keepdims=True)
            usual = np.median((x + 8) / gain, 0) - 8
        return (usual + 8) * gain - 8

    @property
    def even(self):
        """.im with the light of all moments made the same"""
        x = self.im.astype(np.float32)
        return np.clip(x - self._usual(x) + np.median(x, 0), 0, 255).astype(np.uint8)

    def passes(self, d, reach=60, least=5.0, slowest=8.0, fastest=2000.0):
        """what goes past the point d pixels along the path: [Pass(t, speed, long, colour, clear)], speed in pixels a second (minus:
        towards 0), long in pixels, clear: how far it stands out. It looks for slanted streaks reach pixels to both sides, so that
        a flicker or a shadow doesn't count. A lead: compare with the picture. Side by side or bumper to bumper can come out as one"""
        dt, i = float(np.median(np.diff(self.t))), int(np.argmin(abs(self.d - d)))
        px = float(self.d[1] - self.d[0])
        m = self.moved
        m = m / np.maximum(3.0, 1.48 * np.median(m, 0))
        m = np.minimum(m, 12.0)
        r = max(4, int(reach / px))
        cols = np.arange(max(0, i - r), min(len(self.d), i + r + 1))
        v = np.geomspace(slowest, min(fastest, reach / dt * 2), 40)
        v = np.r_[-v[::-1], v]
        T = np.arange(len(m))
        best, which = np.full(len(m), -9.0), np.zeros(len(m), int)
        for k, q in enumerate(v):
            lag = (self.d[cols] - self.d[i]) / q / dt
            if np.abs(lag).max() > len(m) / 3:
                continue
            at = T[:, None] + lag[None]
            lo = np.clip(np.floor(at).astype(int), 0, len(m) - 1)
            hi, w = np.clip(lo + 1, 0, len(m) - 1), at - lo
            x = m[lo, cols[None]] * (1 - w) + m[hi, cols[None]] * w
            # most of the streak has to be there, not one bright spot
            y = np.sort(x, 1)
            y = y[:, len(cols) // 3 : -max(1, len(cols) // 8)].mean(1)
            inside = ((at >= 0) & (at <= len(m) - 1)).mean(1) > 0.7
            on = (y > best) & inside
            best[on], which[on] = y[on], k
        res, y = [], best - np.median(best)
        noise = max(0.25, 1.48 * float(np.median(abs(y[y <= 0]))))
        z = y / noise
        used, free = np.zeros(len(z), bool), m.copy()
        for j in np.argsort(-z):
            if z[j] < least:
                break
            if used[j]:
                continue
            a = b = int(j)
            while a > 0 and z[a - 1] > max(least / 2, z[j] * 0.35) and not used[a - 1]:
                a -= 1
            while b < len(z) - 1 and z[b + 1] > max(least / 2, z[j] * 0.35) and not used[b + 1]:
                b += 1
            clash = used[max(0, a - 1) : b + 2].any()
            used[a : b + 1] = True
            if clash and z[j] < 2 * least:
                continue
            col = tuple(
                int(c) for c in np.median(self.im[a : b + 1, max(0, i - 2) : i + 3].reshape(-1, 3), 0)
            )
            # the speed once more, finely, and only by what no clearer thing has explained already
            top = (-9.0, float(v[which[j]]))
            for q in top[1] * np.linspace(0.8, 1.25, 31):
                for o in (-1, -0.5, 0, 0.5, 1):
                    at = j + o + (self.d[cols] - self.d[i]) / q / dt
                    lo = np.clip(np.floor(at).astype(int), 0, len(m) - 2)
                    w = np.clip(at - lo, 0, 1)
                    x = np.sort(free[lo, cols] * (1 - w) + free[lo + 1, cols] * w)
                    top = max(top, (float(x[len(x) // 3 : -max(1, len(x) // 8)].mean()), float(q)))
            if top[0] < 0.6 * best[j]:
                continue
            speed = top[1]
            for c in np.arange(max(0, i - 2 * r), min(len(self.d), i + 2 * r + 1)):
                o = (self.d[c] - self.d[i]) / speed / dt
                free[max(0, int(a + o) - 1) : max(0, int(b + o) + 3), c] = 0
            res.append(
                Pass(
                    round(float(self.t[j]), 2),
                    round(speed, 1),
                    round(abs(speed) * (b - a) * dt, 1),
                    col,
                    round(float(z[j]), 1),
                )
            )
        return sorted(res)

    def series(self, d, what="moved"):
        i = int(np.argmin(abs(self.d - d)))
        y = self.moved[:, i] if what == "moved" else self.im[:, i].mean(1)
        return Series(self.t, y, "", f"{self.name} at {d:.0f}")


def draw_strips(
    strips, path="strips.png", start=None, end=None, rows=None, per_s=None, moved=False, tall=1500
):
    """strips under each other on one time scale, the light evened out. The path starts at the bottom of its row and ends at the top.
    rows: what to show and in which order, bottom to top of the page's story up to you: names, or (name, from, to) in pixels along
    the path, so that several gaps of one ring can stand under each other. per_s: pixels for a second; a page is at most 1500 wide,
    longer stretches go on more pages (path-1.png, path-2.png, ...). moved=True: only what differs from the empty path.
    Returns the pages"""
    S = strips if isinstance(strips, dict) else {s.name: s for s in strips}
    t = next(iter(S.values())).t
    a, b = np.searchsorted(t, [t[0] if start is None else start, t[-1] + 1 if end is None else end])
    dt, left, f = float(np.median(np.diff(t))), 64, font(13)
    per_s = per_s or max(4, (1500 - left) / max(dt, t[b - 1] - t[a] + dt))
    per_page = max(8, int((1500 - left) / per_s / dt))
    part = []
    for r in rows or list(S):
        name, lo, hi = (r, 0, S[r].d[-1]) if isinstance(r, str) else r
        s = S[name]
        i, j = np.searchsorted(s.d, [lo, hi])
        im = np.repeat(np.clip(s.moved * 2.5, 0, 255)[..., None], 3, 2).astype(np.uint8) if moved else s.even
        part.append((name, float(s.d[i]), float(s.d[min(j, len(s.d) - 1)]), im[a:b, i : j + 1]))
    room = tall - 20 - 20 * len(part)
    k = min(1.0, room / sum(p[3].shape[1] for p in part)) if room > 0 else 0.3
    k = max(k, 0.25)
    pages, starts = [], range(0, b - a, per_page)
    for n, p in enumerate(starts):
        tt = t[a:b][p : p + per_page]
        w = int(round(len(tt) * dt * per_s))
        ims = [
            (
                q[0],
                q[1],
                q[2],
                cv2.resize(
                    q[3][p : p + per_page, ::-1].transpose(1, 0, 2),
                    (w, max(14, int(q[3].shape[1] * k))),
                    interpolation=cv2.INTER_AREA,
                ),
            )
            for q in part
        ]
        page = Image.new("RGB", (left + w, sum(q[3].shape[0] + 20 for q in ims) + 20), (18, 20, 26))
        d = ImageDraw.Draw(page)
        tick = next(q for q in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if q * per_s >= 45)
        marks = np.arange(np.ceil(tt[0] / tick - 1e-6) * tick, tt[-1], tick)
        y = 0
        for name, lo, hi, im in ims:
            h = im.shape[0]
            d.text((4, y + 2), f"{name}  {lo:.0f} to {hi:.0f} px", fill=(255, 215, 90), font=f)
            y += 20
            page.paste(Image.fromarray(im), (left, y))
            step = next((q for q in (10, 20, 50, 100, 200, 500) if q * k >= 22), 1000)
            for q in np.arange(np.ceil(lo / step) * step, hi + 1, step):
                yy = y + h - 1 - (q - lo) * k
                d.line((left - 6, yy, left, yy), fill=(255, 215, 90))
                d.text((left - 9, yy), f"{q:.0f}", fill=(255, 215, 90), font=f, anchor="rm")
            for q in marks:
                x = left + (q - tt[0]) * per_s
                d.line((x, y, x, y + 4), fill=(255, 255, 255))
                d.line((x, y + h - 4, x, y + h), fill=(255, 255, 255))
            y += h
        for q in marks:
            d.text((left + (q - tt[0]) * per_s, y + 3), f"{q:g}", fill=(255, 255, 255), font=f, anchor="mt")
        root, ext = os.path.splitext(str(path))
        name = str(path) if len(starts) == 1 else f"{root}-{n + 1}{ext or '.png'}"
        page.save(name)
        pages.append(name)
    return pages
