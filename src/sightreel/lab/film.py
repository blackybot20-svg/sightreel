"""A film read once: its points, its camera, what moves in it, what is heard, all with times and ids."""

import functools
import os
import pickle

import numpy as np

from ..latest import resolve
from ..util import die
from ..video import Video
from .series import Series
from .track import Track

try:
    import cv2
except ImportError:
    cv2 = None


VERSION = 3  # of what is kept on disk


def _go(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


class Plane:
    """a flat surface in the picture (floor, table, wall, screen) with known real sizes"""

    def __init__(self, film, points, real, at, unit):
        self.film, self.unit = film, unit
        self.points, self.known = np.float32(points), np.float32(real)
        if len(self.points) < 4 or len(self.points) != len(self.known):
            raise ValueError("a plane needs at least four points and their real places")
        self.i = film.index(at)
        self.H, _ = cv2.findHomography(self.points, self.known)
        self.miss = float(np.abs(_go(self.H, self.points) - self.known).max())

    def real(self, xy, t=None):
        """real places of points of the source picture, seen at the times t (the camera may move)"""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if t is not None:
            t = np.broadcast_to(np.atleast_1d(t), len(xy))
            xy = self.film.stand(xy, t, self.film.t[self.i])
        return _go(self.H, xy)

    def picture(self, t, path=None, per=None, box=None):
        """the surface seen from straight above at time t. per: pixels for one unit. box: x0, y0, x1, y1 in real units"""
        k = self.known
        x0, y0, x1, y1 = box or (*k.min(0), *k.max(0))
        per = per or 900 / max(x1 - x0, y1 - y0)
        f = self.film.frame(t)
        i = self.film.index(t)
        to = (
            np.array([[per, 0, -x0 * per], [0, per, -y0 * per], [0, 0, 1.0]])
            @ self.H
            @ self.film._between(i, self.i)
        )
        im = cv2.warpPerspective(f, to, (int((x1 - x0) * per), int((y1 - y0) * per)), flags=cv2.INTER_AREA)
        if path:
            from PIL import Image

            Image.fromarray(im).save(path)
        return im


class Film:
    def __init__(self, path, start=None, end=None, rate=30.0, size=800, box=None):
        if cv2 is None:
            die("the lab needs two more packages: pip install 'sightreel[lab]'")
        cv2.setNumThreads(max(1, os.cpu_count() or 1))
        self.v = v = Video(resolve(str(path)))
        self.path, self.W, self.H, self.fps, self.length = v.path, v.W, v.H, v.fps if v.n else 0, v.dur
        a = v.at(start) if start else 0
        b = v.at(end - 1e-6) + 1 if end else v.n
        step = max(1, round(v.fps / rate), int(np.ceil((b - a) / 640))) if v.n else 1
        self.ids = np.arange(a, b, step)
        self.t = v.pts[self.ids] if v.n else np.zeros(0)
        self.box = None
        if box is not None:
            x, y, w, h = (int(round(q)) for q in box)
            x, y = min(max(x, 0), v.W - 16), min(max(y, 0), v.H - 16)
            self.box = (x, y, max(16, min(w, v.W - x)), max(16, min(h, v.H - y)))
        self.off = np.array(self.box[:2] if self.box else (0, 0), float)
        self.scale = min(1.0 if box is None else 3.0, size / max(*(self.box or (0, 0, v.W, v.H))[2:], 1))
        self.step = step
        self._ignored = []
        self.start, self.end = (start or 0.0), (end or v.dur)

    def __repr__(self):
        skipped = (
            f", every {self.step}. one: open a shorter part to see them all"
            if self.step > max(1, round(self.fps / 30))
            else ""
        )
        part = f", only the part {self.box}" if self.box else ""
        return f"Film({os.path.basename(self.path)}: {self.length:.2f}s, {self.W}x{self.H}, {self.fps:.2f} fps, {len(self.t)} frames read{skipped}{part})"

    def _in(self, xy):
        """source pixels -> small pixels"""
        return (np.asarray(xy, float) - self.off) * self.scale

    def _out(self, xy):
        return np.asarray(xy, float) / self.scale + self.off

    # ---- pictures
    def index(self, t):
        return int(np.clip(np.searchsorted(self.t, t + 1e-4, "right") - 1, 0, len(self.t) - 1))

    def frame(self, t, box=None, width=None):
        """the exact frame on screen at time t, in colour, full size. box: x, y, w, h in source pixels"""
        i = self.v.at(t)
        return self.frames([self.v.pts[i]], box, width)[0]

    def frames(self, times, box=None, width=None):
        v = self.v
        ids = [v.at(t) for t in times]
        if box is not None:
            x, y, w, h = (int(round(q)) for q in box)
            x, y = min(max(x, 0), v.W - 8), min(max(y, 0), v.H - 8)
            box = (x, y, max(8, min(w, v.W - x)), max(8, min(h, v.H - y)))
        w, h = (box[2], box[3]) if box else (v.W, v.H)
        k = (width or w) / w
        got = dict(v.grab(ids, max(2, round(w * k)), max(2, round(h * k)), box))
        return [got[i] for i in ids]

    @functools.cached_property
    def small(self):
        """all frames in colour, small"""
        w, h = (max(2, round(q * self.scale)) for q in (self.box or (0, 0, self.W, self.H))[2:])
        step = int(self.ids[1] - self.ids[0]) if len(self.ids) > 1 else 1
        out = np.zeros((len(self.ids), h, w, 3), np.uint8)
        last = 0
        for last, (_, a) in zip(
            range(len(out)), self.v.stream(int(self.ids[0]), int(self.ids[-1]) + 1, w, h, self.box, step=step)
        ):
            out[last] = a
        if last + 1 < len(self.ids):
            self.ids, self.t, out = self.ids[: last + 1], self.t[: last + 1], out[: last + 1]
        return out

    @functools.cached_property
    def grey(self):
        return np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in self.small])

    # ---- cuts, points, camera
    @functools.cached_property
    def cuts(self):
        """exact times of hard cuts: the first frame of each new picture. every frame is looked at"""
        return [round(float(self.v.pts[i]), 4) for i in self._kept("cuts", self._find_cuts)]

    def _find_cuts(self):
        i0, i1 = int(self.ids[0]), int(self.ids[-1]) + 1
        g = np.stack([a for _, a in self.v.stream(i0, i1, 48, 32, self.box)]).astype(float)
        if len(g) < 3:
            return []
        d = np.abs(np.diff(g, axis=0)).mean((1, 2, 3))
        z = g.reshape(len(g), -1)
        z = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 3)
        same = (z[1:] * z[:-1]).mean(1)
        out = []
        for i in range(len(d)):
            near = np.r_[d[max(0, i - 6) : i], d[i + 1 : i + 7]]
            if d[i] > 9 and same[i] < 0.75 and d[i] > 3.5 * (np.median(near) if len(near) else 0) + 4:
                out.append(i0 + i + 1)
        return [i for k, i in enumerate(out) if not k or i - out[k - 1] > 2]

    @property
    def shots(self):
        """[(first frame, last frame + 1)] of the frames read"""
        c = [
            0,
            *sorted({int(np.searchsorted(self.t, q - 1e-4)) for q in self.cuts} - {0, len(self.t)}),
            len(self.t),
        ]
        return list(zip(c[:-1], c[1:]))

    def _kept(self, name, make):
        """slow results are kept on disk, so that the next script on the same film starts at once"""
        d = os.path.join(
            self.v.outdir(),
            f"lab{VERSION}-{self.ids[0]}-{self.ids[-1]}-{len(self.ids)}-{self.scale:.3f}-{self.box and '_'.join(map(str, self.box))}-{name}.pkl",
        )
        try:
            with open(d, "rb") as f:
                if hasattr(os, "getuid") and os.fstat(f.fileno()).st_uid != os.getuid():
                    raise OSError("someone else put this file here")  # a pickle can run code
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
            got = make()
            with open(d + str(os.getpid()), "wb") as f:
                pickle.dump(got, f)
            os.replace(d + str(os.getpid()), d)
            return got

    @functools.cached_property
    def _pts(self):
        return self._kept("points", self._follow_points)

    def _follow_points(self):
        """points followed there and back through each shot: list of (first frame, places in small pixels)"""
        G, out = self.grey, []
        most, gap = 700, max(5, int(max(G[0].shape) / 90))
        for a, b in self.shots:
            live = np.zeros((0, 1, 2), np.float32)
            own = []
            for i in range(a, b):
                if i > a and len(live):
                    kw = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 25, 0.01))
                    q, o, _ = cv2.calcOpticalFlowPyrLK(G[i - 1], G[i], live, None, **kw)
                    r, o2, _ = cv2.calcOpticalFlowPyrLK(G[i], G[i - 1], q, None, **kw)
                    ok = (o.ravel() > 0) & (o2.ravel() > 0) & (np.abs(live - r).reshape(-1, 2).max(1) < 0.6)
                    ok &= ((q[:, 0] > 1) & (q[:, 0] < np.array(G[0].shape[::-1]) - 2)).all(1)
                    live, own = q[ok], [o for o, k in zip(own, ok) if k]
                    for o, p in zip(own, live[:, 0]):
                        o[1].append(p)
                if len(live) < most and (i - a) % 3 == 0 and i < b - 1:
                    m = np.full(G[i].shape, 255, np.uint8)
                    for p in live[:, 0]:
                        cv2.circle(m, (int(p[0]), int(p[1])), gap, 0, -1)
                    new = cv2.goodFeaturesToTrack(G[i], most - len(live), 0.008, gap, mask=m)
                    if new is not None:
                        mine = [[i, [p]] for p in new[:, 0]]
                        out += mine
                        own += mine
                        live = np.concatenate([live, new]).astype(np.float32)
        return [(i, np.array(p)) for i, p in out if len(p) >= 4]

    @functools.cached_property
    def _cam(self):
        return self._solve_camera() if self._ignored else self._kept("camera", self._solve_camera)

    def ignore(self, *things):
        """works out the camera again without these Tracks (or boxes x, y, w, h). A big thing close to a hand-held camera can
        be taken for the background: then what stands still seems to move. Returns the film"""
        self._ignored = [
            q if isinstance(q, Track) else self.track("", self.t[[0, -1]], [q, q]) for q in things
        ]
        for k in ("_cam", "camera", "movers"):
            self.__dict__.pop(k, None)
        for q in things:  # their places on the ground change with it
            if isinstance(q, Track) and q.box is not None:
                c = self.stand(q.box[:, :2] + q.box[:, 2:] / 2, q.t)
                q.x, q.y = c[:, 0], c[:, 1]
        return self

    def _solve_camera(self):
        """H[i]: from frame i to the first frame of its shot (small pixels); share[i]: how much of the picture agrees"""
        n = len(self.t)
        H, share = np.tile(np.eye(3), (n, 1, 1)), np.ones(n)
        at = [dict() for _ in range(n)]
        for k, (i, p) in enumerate(self._pts):
            z = self._out(p)
            hide = np.zeros(len(p), bool)
            for m in self._ignored:
                b = np.array([np.interp(self.t[i : i + len(p)], m.t, m.box[:, c]) for c in range(4)]).T
                hide |= ((z >= b[:, :2] - 0.04 * b[:, 2:]) & (z <= b[:, :2] + 1.04 * b[:, 2:])).all(1)
            for j, q in enumerate(p):
                if not hide[j]:
                    at[i + j][k] = q
        off, met = np.zeros(len(self._pts)), np.zeros(len(self._pts))

        def best(p, q, tol):
            """the simplest move that most points agree on: (matrix, which agree)"""
            if np.median(np.linalg.norm(p - q, axis=1)) < 0.12 * tol:
                return np.eye(3), np.linalg.norm(p - q, axis=1) < tol
            S, o = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=tol)
            M = None if S is None else np.vstack([S, [0, 0, 1]])
            if len(p) >= 20:
                P, o2 = cv2.findHomography(p, q, cv2.USAC_MAGSAC, tol, maxIters=1500)
                if P is not None and (M is None or o2.sum() > 1.15 * o.sum()):  # fewer freedoms drift less
                    M = P
            if M is None:
                return None, None
            return M, np.linalg.norm(_go(M, p) - q, axis=1) < tol

        for a, b in self.shots:
            anchor = a
            for i in range(a + 1, b):
                H[i], share[i] = H[i - 1], 0.0
                near = [k for k in at[i] if k in at[i - 1]]
                if len(near) < 8:
                    anchor = i
                    continue
                p, q = np.array([at[i][k] for k in near]), np.array([at[i - 1][k] for k in near])
                usual = off[near] < 0.4 * np.maximum(met[near], 4)
                u = usual if usual.sum() >= max(12, 0.25 * len(near)) else np.ones(len(near), bool)
                M, _ = best(p[u], q[u], 0.7)
                if M is None:
                    continue
                ok = np.linalg.norm(_go(M, p) - q, axis=1) < 0.7
                share[i] = ok.mean()
                np.add.at(off, np.array(near)[~ok], 1)
                np.add.at(met, near, 1)
                H[i] = H[i - 1] @ M
                # the same points back at an older frame: takes the drift out
                both = [k for k, o in zip(near, ok) if o and k in at[anchor]]
                if len(both) >= max(30, 0.3 * ok.sum()):
                    p, q = np.array([at[i][k] for k in both]), np.array([at[anchor][k] for k in both])
                    M, o = best(p, q, 1.2)
                    if M is not None and o.mean() > 0.6:
                        H[i] = H[anchor] @ M
                else:
                    anchor = i
        return H, share

    @functools.cached_property
    def camera(self):
        """how the camera itself moves: a dict of Series (pan and tilt in source pixels, zoom, roll in degrees), still or not"""
        H, share = self._cam
        mid = np.array([[self.W / 2, self.H / 2]])
        c = self._in(mid)
        p = self._out([_go(h, c)[0] for h in H])
        a = np.array([_go(h, c + [[10, 0]])[0] - _go(h, c)[0] for h in H]) / 10
        out = dict(
            pan=Series(self.t, p[:, 0] - self.W / 2, "px", "pan"),
            tilt=Series(self.t, p[:, 1] - self.H / 2, "px", "tilt"),
            zoom=Series(self.t, 1 / np.hypot(*a.T), "x", "zoom"),
            roll=Series(self.t, np.degrees(np.unwrap(np.arctan2(a[:, 1], a[:, 0]))), "deg", "roll"),
            sure=Series(self.t, share, "", "share that agrees"),
        )
        far = max(np.ptp(out["pan"].y), np.ptp(out["tilt"].y))
        out["still"] = bool(
            far < 0.004 * max(self.W, self.H) and np.ptp(out["zoom"].y) < 0.006 and not self.cuts
        )
        return out

    def _between(self, i, j):
        """from frame i to frame j, source pixels"""
        H, _ = self._cam
        k = self.scale
        S = np.array([[k, 0, -k * self.off[0]], [0, k, -k * self.off[1]], [0, 0, 1.0]])
        return np.linalg.inv(S) @ np.linalg.inv(H[j]) @ H[i] @ S

    def stand(self, xy, t, to=None):
        """places seen at the times t, as they would lie in the picture at time `to` (default: the first of the shot)"""
        out = np.empty((len(xy), 2))
        idx = np.array([self.index(q) for q in t])
        first = {i: a for a, b in self.shots for i in range(a, b)}
        for i in np.unique(idx):
            k = idx == i
            out[k] = _go(self._between(i, first[i] if to is None else self.index(to)), xy[k])
        return out

    # ---- what moves
    @functools.cached_property
    def movers(self):
        """Tracks of everything that moves against the background, the clearest first. See .left_behind for what came or went"""
        from .movers import find

        def make():
            tracks, gone = find(self)
            for m in tracks:
                m.film = None
            return tracks, gone

        tracks, self.left_behind = self._kept("movers", make)
        for m in tracks:
            m.film = self
        return tracks

    left_behind = ()

    def mover(self, id):
        return next(m for m in self.movers if m.id == id)

    def follow(self, boxes, name="it", gone=(), rate=30.0):
        """a Track of one thing you point at: boxes = {time: (x, y, w, h)} in source pixels. One box: followed both ways until
        it is lost. Two or more: only from the first to the last of them. gone: times at which it is hidden"""
        from ..follow import several

        v = self.v
        given = {name: {v.at(t): tuple(b) for t, b in boxes.items()}}
        a, b = (self.t[0], self.t[-1]) if len(boxes) == 1 else (min(boxes), max(boxes))
        got, sure, ids = several(
            v, given, v.at(a), v.at(b) + 1, {name: [v.at(t) for t in gone]}, rate=min(rate, v.fps)
        )[name]
        if len(boxes) == 1:
            here = int(np.argmin(np.abs(v.pts[ids] - next(iter(boxes)))))
            most = max(2, int(0.4 / max(np.median(np.diff(v.pts[ids])), 1e-3)))
            lo = hi = here
            miss = 0
            for i in range(here, len(ids)):
                miss = miss + 1 if sure[i] <= 0 else 0
                if miss > most:
                    break
                hi = i if sure[i] > 0 else hi
            miss = 0
            for i in range(here, -1, -1):
                miss = miss + 1 if sure[i] <= 0 else 0
                if miss > most:
                    break
                lo = i if sure[i] > 0 else lo
            ids, got, sure = ids[lo : hi + 1], got[lo : hi + 1], sure[lo : hi + 1]
        return self.track(name, v.pts[ids], got, sure)

    def track(self, id, t, box, sure=None):
        """a Track from boxes you have (n, 4) in source pixels: x, y, w, h"""
        box, t = np.asarray(box, float), np.asarray(t, float)
        c = self.stand(box[:, :2] + box[:, 2:] / 2, t)
        return Track(id, t, c[:, 0], c[:, 1], box[:, 2], box[:, 3], None, sure, "px", self, box)

    def points(self, box=None, t=None, least=10):
        """single points that were followed, as Tracks: good for shaking, turning and stretching. box: only those that start in
        x, y, w, h (source pixels); t: only those that are seen at this time"""
        out = []
        for k, (i, p) in enumerate(self._pts):
            if len(p) < least or (t is not None and not i <= self.index(t) < i + len(p)):
                continue
            q = self._out(p)
            z = q[self.index(t) - i] if t is not None else q[0]
            if box is not None and not (
                box[0] <= z[0] <= box[0] + box[2] and box[1] <= z[1] <= box[1] + box[3]
            ):
                continue
            s = self.stand(q, self.t[i : i + len(p)])
            out.append(
                Track(
                    f"p{k}",
                    self.t[i : i + len(p)],
                    s[:, 0],
                    s[:, 1],
                    unit="px",
                    film=self,
                    box=np.c_[q, 0 * q],
                )
            )
        return out

    def turning(self, track):
        """how a thing turns over the ground, in degrees over time (minus is to the right), from the points on it that do not
        stay with the ground. .seen = share of frames in which enough points agreed. Give it a quick check against the frames"""
        n, roll = len(self.t), self.camera["roll"].y
        H, _ = self._cam
        inside = [[] for _ in range(n)]
        for k, (i, p) in enumerate(self._pts):
            q = self._out(p)
            j = np.arange(i, i + len(p))
            b = np.array([np.interp(self.t[j], track.t, track.box[:, c]) for c in range(4)]).T
            ok = ((q >= b[:, :2] - 2) & (q <= b[:, :2] + b[:, 2:] + 2)).all(1)
            ok &= (self.t[j] >= track.t[0] - 1e-6) & (self.t[j] <= track.t[-1] + 1e-6)
            for z in np.nonzero(ok)[0]:
                inside[i + z].append((k, p[z]))
        inside = [dict(q) for q in inside]
        turn, got = np.zeros(n), np.zeros(n, bool)
        first, last = max(1, self.index(track.t[0]) + 1), self.index(track.t[-1])
        back = first - 1  # turns are measured against an older frame, so that small errors do not add up

        def between(i, j):
            both = [k for k in inside[i] if k in inside[j]]
            if len(both) < 4:
                return None
            p, q = (np.array([inside[z][k] for k in both]) for z in (i, j))
            far = np.linalg.norm(_go(H[i], p) - _go(H[j], q), axis=1)  # over the ground, small pixels
            goes = far > 1.5
            if goes.sum() < max(4, 0.12 * len(both)):
                stayed = len(both) / max(
                    1, len(inside[i])
                )  # when most points were lost, those of the ground remain
                return (0.0, len(both)) if len(both) >= 8 and (j - i > 1 or stayed > 0.7) else None
            p, q = p[goes], q[goes]
            S, o = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.2)
            if S is None or o.sum() < max(4, 0.4 * len(p)):
                return None
            S = self._settle(i, j, S, p[o.ravel() > 0])
            return -np.degrees(np.arctan2(S[1, 0], S[0, 0])) - (roll[j] - roll[i]), len(p)

        for i in range(first, last + 1):
            turn[i] = turn[i - 1]
            for ref in dict.fromkeys((back, i - 1)):
                z = between(ref, i)
                if z is None:
                    continue
                turn[i], got[i] = turn[ref] + z[0], True
                if ref != back or abs(z[0]) > 50 or z[1] < 10:
                    back = i
                break
            if not got[i]:
                z = self._spin(i - 1, i, track)
                if z is not None:
                    turn[i], got[i], back = turn[i - 1] + z - (roll[i] - roll[i - 1]), True, i
            if back < i - 30:
                back = i
        k = slice(first - 1, last + 1)
        s = Series(self.t[k], turn[k], "deg", f"turn of {track.id}")
        s.seen = float(got[first : last + 1].mean()) if last >= first else 0.0
        return s

    def _spin(self, i, j, track):
        """for blurred moments without points: turns the middle of the thing until it looks like the next frame"""
        cut = []
        for z in (i, j):
            b = np.array([np.interp(self.t[z], track.t, track.box[:, c]) for c in range(4)])
            side = max(b[2:]) * self.scale
            c = self._in(b[:2] + b[2:] / 2)
            q = cv2.getRectSubPix(self.grey[z], (int(side * 1.3) + 1,) * 2, tuple(float(v) for v in c))
            cut.append(cv2.resize(q, (130, 130), interpolation=cv2.INTER_AREA).astype(np.float32))
        got = []
        for deg in range(-42, 43, 3):
            R = cv2.getRotationMatrix2D((64.5, 64.5), deg, 1)
            a = cv2.warpAffine(
                cut[0], R, (130, 130), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )[31:99, 31:99]
            got.append(float(cv2.matchTemplate(cut[1], a, cv2.TM_CCOEFF_NORMED)[8:-8, 8:-8].max()))
        k = int(np.argmax(got))
        if got[k] < 0.6 or not 0 < k < len(got) - 1:
            return None
        a, b, c = got[k - 1 : k + 2]
        return -42 + 3 * (k + 0.5 * (a - c) / (a - 2 * b + c - 1e-9))

    def _settle(self, i, j, S, on):
        """points on round or striped things slip a little: lets the patch between them decide, starting from what they say"""
        x, y = np.maximum(np.floor(on.min(0)).astype(int) - 3, 0)
        a = self.grey[i][y : int(on[:, 1].max()) + 4, x : int(on[:, 0].max()) + 4]
        if min(a.shape) < 16:
            return S
        g = np.hypot(S[0, 0], S[1, 0])
        A = np.array([[S[0, 0] / g, S[0, 1] / g, 0], [S[1, 0] / g, S[1, 1] / g, 0]])
        mid = (np.array(a.shape[::-1]) - 1) / 2
        to = S[:, :2] @ (mid + [x, y]) + S[:, 2]
        side = int(np.hypot(*a.shape)) + 4
        b = cv2.getRectSubPix(self.grey[j], (side, side), tuple(float(q) for q in to))
        A[:, 2] = (side - 1) / 2 - A[:, :2] @ mid
        hull = cv2.convexHull(((on - [x, y]) @ A[:, :2].T + A[:, 2]).astype(np.float32)).astype(np.int32)
        m = cv2.erode(cv2.fillConvexPoly(np.zeros(b.shape, np.uint8), hull, 255), np.ones((3, 3)))
        pad = np.zeros_like(b)  # both pictures must be of one size
        pad[: a.shape[0], : a.shape[1]] = a
        try:
            how, B = cv2.findTransformECC(pad, b, np.float32(A), cv2.MOTION_EUCLIDEAN, (3, 40, 1e-5), m, 3)
        except cv2.error:  # it did not settle
            return S
        d = np.degrees(np.arctan2(B[1, 0], B[0, 0]) - np.arctan2(A[1, 0], A[0, 0]))
        return B if how > 0.6 and abs((d + 180) % 360 - 180) < 8 else S

    # ---- numbers from the picture
    def value(self, what="bright", box=None, track=None, size=160):
        """a Series of one number of the picture for EVERY frame, inside a box (x, y, w, h in source pixels) or on a Track.
        what: bright, red, green, blue, colour (strength), change (from frame to frame), sharp, or a function of an RGB array"""
        named = dict(
            bright=lambda a: a.mean(),
            red=lambda a: a[..., 0].mean(),
            green=lambda a: a[..., 1].mean(),
            blue=lambda a: a[..., 2].mean(),
            colour=lambda a: (a.max(2).astype(float) - a.min(2)).mean(),
            sharp=lambda a: cv2.Laplacian(
                cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY), cv2.CV_32F
            ).var(),
        )
        v, out, last = self.v, [], None
        i0, i1 = int(self.ids[0]), int(self.ids[-1]) + 1
        if track is not None:
            i0, i1 = max(i0, v.at(track.t[0])), min(i1, v.at(track.t[-1]) + 1)
            w, h, crop, k = *self._fit(v.W, v.H, 800), None, min(1.0, 800 / max(v.W, v.H))
        else:
            x, y, bw, bh = (int(round(q)) for q in (box or (0, 0, v.W, v.H)))
            x, y = min(max(x, 0), v.W - 2), min(max(y, 0), v.H - 2)
            crop = (x, y, max(2, min(bw, v.W - x)), max(2, min(bh, v.H - y)))
            w, h = self._fit(*crop[2:], size)
        for i, a in v.stream(i0, i1, w, h, crop):
            if track is not None:
                b = [np.interp(v.pts[i], track.t, track.box[:, c]) * k for c in range(4)]
                x, y = max(0, int(b[0])), max(0, int(b[1]))
                a = a[y : max(y + 2, int(np.ceil(b[1] + b[3]))), x : max(x + 2, int(np.ceil(b[0] + b[2])))]
                if not a.size:
                    out.append(np.nan)
                    continue
            if what == "change":
                g = (
                    cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
                    if track is not None
                    else a.astype(float)
                )
                out.append(0.0 if last is None else np.abs(g - last).mean())
                last = g
            else:
                out.append(float((what if callable(what) else named[what])(a)))
        return Series(v.pts[i0 : i0 + len(out)], out, "", what if isinstance(what, str) else "value")

    @staticmethod
    def _fit(w, h, most):
        k = min(1.0, most / max(w, h))
        return max(2, round(w * k)), max(2, round(h * k))

    def like(self, box, t):
        """how much the place in the box looks as it did at time t: a Series from 1 (the same) down to 0 and below. The camera's
        move is taken out and the light is forgiven. Shows when something was taken, put back, opened, covered"""
        ref = self.index(t)
        k = self.scale
        (x, y), (w, h) = self._in(box[:2]), (max(8, round(box[2] * k)), max(8, round(box[3] * k)))
        H, _ = self._cam
        shot = {i: a for a, b in self.shots for i in range(a, b)}
        out, a = [], None
        for i in [ref, *range(len(self.t))]:
            if shot[i] != shot[ref]:
                out.append(np.nan)
                continue
            T = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.0]]) @ np.linalg.inv(H[ref]) @ H[i]
            g = cv2.warpPerspective(
                self.small[i], T, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
            if a is None:
                a = g
            best = -1.0
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):  # a pixel of shake is no change
                p, q = a[2:-2, 2:-2], g[2 + dy : h - 2 + dy, 2 + dx : w - 2 + dx]
                p, q, c = p - p.mean(), q - q.mean(), 9.0 * p.size  # plain grounds are alike too
                best = max(
                    best, float(((p * q).sum() + c) / np.sqrt(((p * p).sum() + c) * ((q * q).sum() + c)))
                )
            out.append(best)
        return Series(self.t, out[1:], "", f"like at {t:.2f}s")

    def slit(self, a, b, path=None, width=3):
        """the line from a to b (source pixels) laid side by side for every frame: time runs to the right. Shows who passed when,
        in which direction, how fast, and any rhythm. Returns the picture and saves it to path"""
        a, b = self._in(a), self._in(b)
        n = max(16, int(np.hypot(*(b - a))))
        p = (a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(np.float32)
        im = np.stack([cv2.remap(f, p[:, :1], p[:, 1:], cv2.INTER_LINEAR)[:, 0] for f in self.small], 1)
        im = np.repeat(im, width, 1)
        if path:
            from PIL import Image

            Image.fromarray(im).save(path)
        return im

    # ---- sound
    @functools.cached_property
    def sound(self):
        """the sound track, or None. .loud, .hits, .pitch() are ready to use; .heard(a, b) names what is heard"""
        from .sound import Ear

        return Ear(self.v) if self.v.audio else None

    # ---- text
    def text(self, times=None, box=None, least=0.5):
        """writing in the picture: [dict(t, text, sure, box)]. times: one, several, or None for one look per second"""
        from .words import read

        return read(self, times, box, least)

    def plane(self, points, real, at=None, unit="cm"):
        """a flat surface: four or more points of the picture at time `at` and where they are in real units"""
        return Plane(self, points, real, self.t[0] if at is None else at, unit)

    # ---- the whole thing at a glance
    def timeline(self, movers=None):
        """the facts in words. movers: list what moves by itself too (default: only when the camera rests and few things move)"""
        from .tell import timeline

        return timeline(self, movers)

    def draw(self, things=(), path="check.png", times=None, box=None, cols=4, notes=None):
        """the second look: tracks, planes and boxes drawn over the frames they were measured in"""
        from .look import draw

        return draw(self, things, path, times, box, cols, notes)
