"""What moves against the background, also when the camera moves."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .track import Track


class _Half:
    """the film at a size that is enough to see what moves"""

    def __init__(self, F, most=480):
        k = min(1.0, most / max(F.small[0].shape))
        self.k, self.t, self.F = k, F.t, F
        w, h = round(F.small[0].shape[1] * k), round(F.small[0].shape[0] * k)
        self.small = (
            np.stack([cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) for a in F.small])
            if k < 1
            else F.small
        )
        self.grey = np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in self.small])
        self.scale, self.stand, self.shots, self.off = F.scale * k, F.stand, F.shots, F.off


def backdrop(F, a, b, H):
    """the scene without what moves, laid out in the first frame's view: (picture, how much it varies, view shift)"""
    h, w = F.grey[0].shape
    pick = np.unique(np.linspace(a, b - 1, min(31, b - a)).astype(int))
    c = np.concatenate([_corners(H[i], w, h) for i in pick])
    lo, hi = np.floor(c.min(0)), np.ceil(c.max(0))
    size = np.minimum(hi - lo, [w * 3, h * 3]).astype(int)
    S = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    P = np.full((len(pick), size[1], size[0], 3), 0, np.uint8)
    on = np.zeros((len(pick), size[1], size[0]), bool)
    for k, i in enumerate(pick):
        P[k] = cv2.warpPerspective(F.small[i], S @ H[i], tuple(int(q) for q in size), flags=cv2.INTER_LINEAR)
        on[k] = (
            cv2.warpPerspective(np.full((h, w), 255, np.uint8), S @ H[i], tuple(int(q) for q in size)) > 250
        )
    X = np.where(on[..., None], P, np.nan).astype(np.float32) if not on.all() else P.astype(np.float32)
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore")
        m = np.nanmedian(X, 0) if not on.all() else np.median(X, 0)
    return np.nan_to_num(m).astype(np.uint8), on.sum(0), S


def _corners(H, w, h):
    q = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]]) @ H.T
    return q[:, :2] / q[:, 2:3]


def find(F):
    H, _ = F._cam
    real, F = F, _Half(F)
    S = np.diag([F.k, F.k, 1.0])
    H = np.array([S @ m @ np.linalg.inv(S) for m in H])
    out, gone = [], []
    for a, b in F.shots:
        if b - a < 4:
            continue
        t, g = _shot(F, a, b, H, real)
        out += t
        gone += g
    out.sort(key=lambda m: -m.worth)
    for k, m in enumerate(out):
        m.id = f"m{k + 1}"
    return out, gone


def _shot(F, a, b, H, real):
    h, w = F.grey[0].shape
    bg, seen, S = backdrop(F, a, b, H)
    r = max(1, round(max(w, h) / 400))
    K = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    hi, lo = cv2.dilate(bg, K), cv2.erode(bg, K)
    least = max(12, w * h * 0.00012)
    # how much frames differ from the backdrop where nothing happens
    still = all(np.abs(H[i] - np.eye(3)).max() < 1e-9 for i in range(a, b))
    seen = np.where(seen > 1, 255, 0).astype(np.uint8)

    def unlike(i):
        """how far each spot is from the backdrop, a shift of a pixel or two forgiven"""
        if still:
            u, v, on = hi, lo, True
        else:
            T = np.linalg.inv(S @ H[i])
            u, v = (cv2.warpPerspective(q, T, (w, h), flags=cv2.INTER_LINEAR) for q in (hi, lo))
            on = cv2.warpPerspective(seen, T, (w, h)) > 250
        f = cv2.GaussianBlur(F.small[i], (3, 3), 0)
        rough = f[::6, ::6].astype(np.int16) - (u[::6, ::6].astype(np.int16) + v[::6, ::6]) // 2
        shift = np.median(rough.reshape(-1, 3), axis=0)
        if np.abs(shift).max() > 3:  # the light changed as a whole
            f = np.clip(f - shift, 0, 255).astype(np.uint8)
        d = cv2.max(cv2.subtract(f, u), cv2.subtract(v, f))
        d = np.minimum(d.astype(np.uint16).sum(2), 255).astype(np.uint8)
        return d if on is True else d * on

    with ThreadPoolExecutor() as ex:
        masks = list(ex.map(unlike, range(a, b)))
    probe = [np.percentile(d[::4, ::4], 60) for d in masks[:: max(1, len(masks) // 40)]]
    cut = max(16, 3.0 * float(np.median(probe)) + 12)
    tracks, live = [], []
    N8 = np.ones((3, 3), np.uint8)
    for k, d in enumerate(masks):
        i = a + k
        m = ((d > cut) * 255).astype(np.uint8)
        m = cv2.morphologyEx(
            cv2.morphologyEx(m, cv2.MORPH_OPEN, N8), cv2.MORPH_CLOSE, np.ones((2 * r + 5,) * 2, np.uint8)
        )
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
        B = [j for j in range(1, n) if st[j, 4] >= least]
        B = sorted(B, key=lambda j: -st[j, 4])[:40]
        blobs = []
        for j in B:
            x, y, ww, hh, area = st[j]
            z = lab[y : y + hh, x : x + ww] == j
            f = F.grey[i][y : y + hh, x : x + ww]
            blobs.append(
                dict(
                    i=i,
                    c=ce[j],
                    box=(x, y, ww, hh),
                    area=int(area),
                    col=F.small[i][y : y + hh, x : x + ww][z].mean(0),
                    edge=_edge(f, z),
                )
            )
        # link to what is already followed
        C = np.full((len(live), len(blobs)), 1e6)
        for p, t in enumerate(live):
            q = t[-1]
            gap = i - q["i"]
            back = [s for s in t[-6:]]
            vel = (
                (back[-1]["c"] - back[0]["c"]) / max(1, back[-1]["i"] - back[0]["i"])
                if len(back) > 1
                else np.zeros(2)
            )
            to = q["c"] + vel * gap
            size = max(8.0, np.sqrt(q["area"]))
            for c, z in enumerate(blobs):
                far = np.linalg.norm(z["c"] - to)
                near = np.linalg.norm(z["c"] - q["c"])
                if min(far, near) > size * (1.2 + 0.25 * gap) + 6:
                    continue
                C[p, c] = (
                    min(far, near + 2) / size
                    + 0.7 * abs(np.log(z["area"] / q["area"]))
                    + np.abs(z["col"] - q["col"]).mean() / 60
                )
        used = set()
        if len(live) and len(blobs):
            for p, c in zip(*linear_sum_assignment(C)):
                if C[p, c] < 4:
                    live[p].append(blobs[c])
                    used.add(c)
        for c, z in enumerate(blobs):
            if c not in used:
                live.append([z])
        far = int(0.5 / max(np.median(np.diff(F.t)), 1e-3)) + 1
        for t in [t for t in live if i - t[-1]["i"] > far]:
            tracks.append(t)
        live = [t for t in live if i - t[-1]["i"] <= far]
    tracks += live
    B = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY)
    out, gone = [], []
    for t in tracks:
        if len(t) < 3:
            continue
        c = np.array([q["c"] for q in t])
        box = np.array([q["box"] for q in t], float)
        idx = np.array([q["i"] for q in t])
        p = F.stand(c / F.scale + F.off, F.t[idx])
        size = np.sqrt(np.median(box[:, 2] * box[:, 3])) / F.scale
        reach = float(
            np.hypot(
                *np.ptp(np.array([np.convolve(p[:, z], np.ones(3) / 3, "valid") for z in (0, 1)]).T, axis=0)
            )
        )
        if (
            reach < 0.25 * size and len(t) >= 6
        ):  # it does not go anywhere: something came, went, or changes on the spot
            q = t[len(t) // 2]
            x, y, ww, hh = q["box"]
            z = S @ H[q["i"]] @ [x + ww / 2, y + hh / 2, 1]
            u, v = int(z[0] / z[2] - ww / 2), int(z[1] / z[2] - hh / 2)
            was = _edge(B[max(0, v) : v + hh, max(0, u) : u + ww], None)
            span = (float(F.t[t[0]["i"]]), float(F.t[t[-1]["i"]]))
            gone.append(
                dict(
                    start=round(span[0], 2),
                    end=round(span[1], 2),
                    box=tuple(int(k / F.scale + o) for k, o in zip(q["box"], (*F.off, 0, 0))),
                    what="empty here, something usually stands here"
                    if was > 1.4 * q["edge"]
                    else "something is here that usually is not",
                )
            )
            if np.std(box[:, 2] * box[:, 3]) < 0.15 * np.mean(box[:, 2] * box[:, 3]):
                continue
        if len(t) < 5 and reach < size:
            continue
        full = np.arange(idx[0], idx[-1] + 1)
        g = lambda y: np.interp(full, idx, y)
        sure = np.isin(full, idx).astype(float)
        bx = np.c_[[g(box[:, z]) for z in range(4)]].T / F.scale + np.r_[F.off, 0, 0]
        m = Track("", F.t[full], g(p[:, 0]), g(p[:, 1]), bx[:, 2], bx[:, 3], None, sure, "px", real, bx)
        m.colour = tuple(int(q) for q in np.median([q["col"] for q in t], 0))
        m.area = float(np.median([q["area"] for q in t])) / F.scale**2
        m.worth = float(np.sqrt(m.area) * min(reach, 20 * size) * len(t) ** 0.5)
        out.append(m)
    return out, sorted(gone, key=lambda g: g["start"])


def _edge(f, z):
    if f.size < 9 or min(f.shape) < 3:
        return 0.0
    g = np.abs(cv2.Laplacian(f, cv2.CV_32F))
    return float(g[z].mean() if z is not None and z.any() else g.mean())
