"""Patterns that editing and encoding faults leave in the picture."""

import math

import numpy as np

from .changes import components, repeats, running_median
from .motion import camera, flow
from .util import calm, clock, compass


class Context:
    """what the detectors share: small copies of every frame and how much each one changed"""

    def __init__(self, video, B, T, events):
        self.video, self.n = video, len(T)
        self.F = T.astype(np.float32)  # block colours, one small picture per frame
        self.B = B.astype(np.float32)  # block changes against the frame before
        self.sx, self.sy = video.W / B.shape[2], video.H / B.shape[1]  # blocks to source px
        self.step = np.concatenate([[0], np.abs(self.F[1:] - self.F[:-1]).mean((1, 2, 3))])
        self.cuts = {x["i"] for x in events if x["kind"] == "cut"}
        self.brightness = self.F.mean((1, 2)).mean(1)

    def distance(self, a, b):
        return float(np.abs(self.F[a] - self.F[b]).mean())


def typical_step(step, i, r=4):
    """the middle size of the steps around frame i"""
    return float(np.median(np.concatenate([step[max(1, i - r) : i], step[i + 1 : i + 1 + r]])))


def there_and_back(ctx):
    """there and back: a patch that differs from both the frame before and the frame after, which agree with each other"""
    v = ctx.video
    n = ctx.n
    F = ctx.F
    sx = ctx.sx
    sy = ctx.sy
    out = []
    cand = []
    for k in range(1, 7):
        if n <= k + 1:
            break
        A, C = F[: -k - 1], F[k + 1 :]
        ac = np.abs(A - C).mean(3)  # frame i-1 against frame i+k
        mid = np.minimum(np.abs(F[1:-k] - A).mean(3), np.abs(F[k:-1] - C).mean(3))  # first and last odd frame
        x = mid - 2.2 * ac - 7
        for q in np.nonzero(x.max((1, 2)) > 0)[0]:
            for c in components(x[q] > 0):
                pk = float(x[q][c[:, 0], c[:, 1]].max()) * math.sqrt(len(c))
                if pk < 16:
                    continue
                y0, x0 = c.min(0)
                y1, x1 = c.max(0) + 1
                cand.append([pk, int(q + 1), k, x0, y0, x1, y1])
    cand.sort(key=lambda z: -z[0])
    kept = []
    for z in cand[:3000]:
        if not any(
            z[1] < p[1] + p[2]
            and p[1] < z[1] + z[2]
            and z[3] < p[5] + 1
            and p[3] < z[5] + 1
            and z[4] < p[6] + 1
            and p[4] < z[6] + 1
            for p in kept
        ):
            kept.append(z)
        if len(kept) > 400:
            break
    w = 0.5 / v.dt
    for z in kept[:60]:
        # something passing through leaves a row of these; a glitch stands alone in time
        crowd = sum(
            p[0] for p in kept if not (p[1] <= z[1] + z[2] and z[1] <= p[1] + p[2]) and abs(p[1] - z[1]) < w
        )
        sc = z[0] * (z[0] / (z[0] + crowd)) ** 1.5
        if sc < 14:
            continue
        out.append(
            dict(
                t=v.pts[z[1]],
                what=f"there and back: a patch is different for {z[2]} frame{'s' * (z[2] > 1)} only",
                box=[int(z[3] * sx), int(z[4] * sy), int((z[5] - z[3]) * sx), int((z[6] - z[4]) * sy)],
                s=min(sc, 999),
                i=z[1],
                k=z[2],
            )
        )
    return out


def uneven_steps(ctx):
    """one step far bigger than the steps around it, while things move: frames lost, or a jump"""
    v = ctx.video
    n = ctx.n
    step = ctx.step
    cuts = ctx.cuts
    out = []
    for i in range(3, n - 3):
        lo = typical_step(step, i)
        if (
            lo > 0.12
            and step[i] > 2.6 * lo
            and step[i] > 1.2 * max(step[i - 1], step[i + 1])
            and i not in cuts
            and min(np.median(step[i - 3 : i]), np.median(step[i + 1 : i + 4])) > 0.1
        ):
            nb = np.r_[step[i - 3 : i], step[i + 1 : i + 4]]
            even = 1 - min(1, float(nb.std() / (nb.mean() + 0.02)))  # 1 = perfectly regular motion around it
            if even > 0.35:
                out.append(
                    dict(
                        t=v.pts[i],
                        what=f"uneven step: {step[i] / lo:.1f}x the steps before and after it. {'about ' + str(max(1, round(step[i] / lo - 1))) + ' frames may be missing here, or something jumped' if step[i] < 11 * lo else 'something jumped or appeared'}",
                        box=None,
                        s=even * (8 + 4 * step[i] / lo),
                        i=i,
                        k=0,
                        times=float(step[i] / lo),
                    )
                )
    return out


def backwards(ctx):
    """a stretch whose ends fit the wrong way round: jumps away, comes back to where it was, jumps to where it jumped before"""
    v = ctx.video
    n = ctx.n
    F = ctx.F
    step = ctx.step
    out = []
    M = min(n - 2, int(1.6 / v.dt))
    J = step
    best = []
    for a in range(2, n - 6):
        if J[a] < 0.06 or J[a] < 1.8 * max(0.02, np.median(J[max(1, a - 4) : a])):
            continue
        for b in range(a + 5, min(n - 1, a + M)):
            if J[b] < 0.5 * J[a] or J[b] > 2 * J[a]:
                continue
            if J[a + 1 : b].max() > 0.75 * min(J[a], J[b]):
                continue
            e = np.abs(F[a - 1] - F[b - 1]).mean() + np.abs(F[a] - F[b]).mean()
            r = e / (J[a] + J[b])
            if r < 0.4 and J[a + 1 : b].sum() > 0.5 * J[a]:
                best.append((r, a, b))
    done = []
    for r, a, b in sorted(best):
        if any(a < q and p < b for p, q in done):
            continue
        done.append((a, b))
        out.append(
            dict(
                t=v.pts[a],
                what=f"may run backwards until {clock(v.pts[b])}: it jumps ahead, moves back to where it was, then jumps ahead again (ends fit {100 * (1 - r):.0f}%)",
                box=None,
                s=75 * (1 - r),
                i=a,
                k=b - a,
            )
        )
    return out


def treated_stretches(ctx):
    """the whole picture changes character for a stretch and changes back: blur, tint, brightness"""
    v = ctx.video
    n = ctx.n
    F = ctx.F
    lum = ctx.brightness
    out = []

    def stretch(y, thr, name):
        """level steps away and comes back to the same level"""
        i = 2
        while i < n - 2:
            a = np.median(y[max(0, i - 6) : i])
            d = y[i] - a
            if abs(d) > thr(a) and abs(y[i] - y[i - 1]) > 0.6 * abs(d):
                for j in range(i + 1, min(n, i + int(2.2 / v.dt))):
                    if abs(y[j] - a) < 0.35 * abs(d) and abs(y[j] - y[j - 1]) > 0.5 * abs(d):
                        q = y[i:j] - a
                        cc = lambda p, r: float(np.corrcoef(lum_(p), lum_(r))[0, 1])
                        if (
                            j - i >= 2
                            and j - i <= 1.5 / v.dt
                            and np.median(np.sign(q) == np.sign(d))
                            and q.std() < 0.4 * abs(d)
                            and cc(i - 1, i) > 0.9
                            and cc(j - 1, j) > 0.9
                        ):
                            out.append(
                                dict(
                                    t=v.pts[i],
                                    what=f"{name(d, a)} for {j - i} frames, until {clock(v.pts[j])}, then back",
                                    box=None,
                                    s=45,
                                    i=i,
                                    k=j - i,
                                )
                            )
                            i = j
                        break
            i += 1

    lum_ = lambda k: F[k].mean(2).ravel()
    m = F.mean((1, 2))
    tone = m / (lum[:, None] + 8)
    if getattr(v, "sharp", None) is not None:
        stretch(
            v.sharp,
            lambda a: 0.3 * a + 0.5,
            lambda d, a: (
                f"whole picture goes {'blurry' if d < 0 else 'extra sharp or noisy'}: detail {100 * (a + d) / a:.0f}% of normal"
            ),
        )
    for c, nm in enumerate(("red", "green", "blue")):
        stretch(tone[:, c], lambda a: 0.045, lambda d, a, nm=nm: f"colour cast: {nm} share {100 * d:+.0f}%")
    return out


def mirrored(ctx):
    """mirrored: a jump whose new picture fits the old one flipped"""
    v = ctx.video
    n = ctx.n
    F = ctx.F
    step = ctx.step
    out = []
    for i in range(1, n):
        if step[i] > 4:
            d0 = step[i]
            dh = np.abs(F[i] - F[i - 1][:, ::-1]).mean()
            dv = np.abs(F[i] - F[i - 1][::-1]).mean()
            if min(dh, dv) < 0.45 * d0:
                out.append(
                    dict(
                        t=v.pts[i],
                        what=f"picture flips {'left-right' if dh < dv else 'upside down'} (fits the mirrored frame before it, {100 * (1 - min(dh, dv) / d0):.0f}% better)",
                        box=None,
                        s=60,
                        i=i,
                        k=1,
                    )
                )
    return out


def wrong_order(ctx):
    """frames in the wrong order: swapping two neighbouring groups makes the motion smooth"""
    v = ctx.video
    n = ctx.n
    step = ctx.step
    distance = ctx.distance
    out = []
    best = []
    for w_ in (1, 2, 3, 4):
        for i in range(1, n - 2 * w_):
            o = step[i] + step[i + w_] + step[i + 2 * w_]
            if o < 0.5:
                continue
            q = distance(i - 1, i + w_) + distance(i + 2 * w_ - 1, i) + distance(i + w_ - 1, i + 2 * w_)
            if q < 0.45 * o:
                best.append((q / o, i, w_, o))
    used = []
    for r_, i, w_, o in sorted(best):
        if all(abs(i - u) > 8 for u in used):
            used.append(i)
            out.append(
                dict(
                    t=v.pts[i],
                    what=f"wrong order: frames {i}-{i + w_ - 1} and {i + w_}-{i + 2 * w_ - 1} fit better swapped ({100 * (1 - r_):.0f}% smoother)",
                    box=None,
                    s=min(90, 130 * (1 - r_)),
                    i=i,
                    k=2 * w_,
                )
            )
    return out


def flicker(ctx):
    """flicker: every second frame is different"""
    v = ctx.video
    n = ctx.n
    step = ctx.step
    lum = ctx.brightness
    distance = ctx.distance
    out = []
    alt = np.zeros(n, bool)
    for i in range(1, n - 1):
        alt[i] = (
            step[i] > 1.5 and step[i + 1] > 1.5 and distance(i - 1, i + 1) < 0.35 * min(step[i], step[i + 1])
        )
    i = 0
    while i < n:
        if alt[i]:
            j = i
            while j < n and alt[j]:
                j += 1
            if j - i >= 4:
                out.append(
                    dict(
                        t=v.pts[i],
                        what=f"flicker: every second frame is different ({lum[i : j + 1 : 2].mean() - lum[i + 1 : j + 1 : 2].mean():+.0f} in brightness) until {clock(v.pts[min(n - 1, j)])}",
                        box=None,
                        s=80,
                        i=i,
                        k=j - i,
                    )
                )
            i = j
        else:
            i += 1
    return out


def frozen_blocks(ctx):
    """a block stands still while everything around it goes on"""
    v = ctx.video
    n = ctx.n
    Bf = ctx.B
    sx = ctx.sx
    sy = ctx.sy
    out = []
    q = Bf < 0.7
    R_ = Bf > 1.6
    run = np.zeros(q.shape[1:], int)
    for i in range(1, n):
        end = (run >= 6) & ~q[i]
        if end.any():
            for L_ in np.unique(run[end]):
                e = end & (run == L_)
                a = i - L_
                if e.sum() < 12 or a < 4 or i > n - 4 or L_ > 1.4 / v.dt:
                    continue
                was = R_[a - 4 : a].mean(0) > 0.5
                now = R_[i : i + 4].mean(0) > 0.4
                e = e & was & now
                for c in components(e, 1):
                    if len(c) < 10:
                        continue
                    y0, x0 = c.min(0)
                    y1, x1 = c.max(0) + 1
                    ring = np.zeros_like(e)
                    ring[max(0, y0 - 3) : y1 + 3, max(0, x0 - 3) : x1 + 3] = True
                    ring[y0:y1, x0:x1] = False
                    if (
                        len(c) > 0.45 * (y1 - y0) * (x1 - x0)
                        and ring.any()
                        and (Bf[a:i][:, ring] > 1.2).mean() > 0.25
                    ):
                        out.append(
                            dict(
                                t=v.pts[a],
                                what=f"a block stands still for {L_} frames, until {clock(v.pts[i])}, while the picture around it moves",
                                box=[int(x0 * sx), int(y0 * sy), int((x1 - x0) * sx), int((y1 - y0) * sy)],
                                s=35 + len(c) * 0.3,
                                i=a,
                                k=int(L_),
                            )
                        )
        run = np.where(q[i], run + 1, 0)
    return out


def catching_up(ctx):
    """slowed down, then rushing: repeated frames spread through moving footage that has none elsewhere"""
    v = ctx.video
    n = ctx.n
    Bf = ctx.B
    step = ctx.step
    cuts = ctx.cuts
    out = []
    rp = repeats(v, Bf)
    W_ = max(6, int(0.35 / v.dt))
    mv = running_median(step[:, None], 5)[:, 0] > 0.1
    if n > 3 * W_:
        c = np.convolve(rp, np.ones(W_), "valid")
        tog = np.convolve(np.abs(np.diff(rp.astype(int), prepend=0)), np.ones(W_), "valid")
        k = int((c * (tog >= W_ * 0.35)).argmax())
        rest = np.r_[rp[: max(0, k - 3)], rp[k + W_ + 12 :]]
        if (
            0.25 * W_ <= c[k] <= 0.8 * W_
            and not any(k - 2 <= z <= k + W_ + 8 for z in cuts)
            and tog[k] >= W_ * 0.35
            and rest.mean() < 0.3 * c[k] / W_
            and mv[k : k + W_].mean() > 0.5
        ):
            nx = step[k + W_ : k + W_ + int(0.6 / v.dt)]
            base_ = np.median(step[step > 0.1]) if (step > 0.1).any() else 1
            out.append(
                dict(
                    t=v.pts[k],
                    what=f"motion stutters: {int(c[k])} of {W_} frames repeat until {clock(v.pts[k + W_ - 1])}, unlike the rest of the clip"
                    + (
                        f", then steps up to {nx.max() / base_:.1f}x normal (slowed down, then catching up)"
                        if len(nx) and nx.max() > 1.6 * base_
                        else ""
                    ),
                    box=None,
                    s=45,
                    i=k,
                    k=W_,
                )
            )
    return out


DETECTORS = (
    there_and_back,
    uneven_steps,
    backwards,
    treated_stretches,
    mirrored,
    wrong_order,
    flicker,
    frozen_blocks,
    catching_up,
)


def faults(v, B, T, events):
    """all leads in the picture, strongest first"""
    ctx = Context(v, B, T, events)
    out = []
    for find in DETECTORS:
        leads = find(ctx)
        for x in leads if find is flicker else ():  # flicker also looks like swapped or stray frames
            out = [
                o
                for o in out
                if not (
                    x["i"] - 3 <= o["i"] <= x["i"] + x["k"] + 1
                    and ("wrong order" in o["what"] or "there and back" in o["what"])
                )
            ]
        out += leads
    return calm(out)


def name_change(v, i):
    """what kind of whole-picture change happens at frame i: inverted, shifted, zoomed, turned"""
    k = 320 / max(v.W, v.H)
    w, h = max(32, int(v.W * k)), max(32, int(v.H * k))
    f = [x.astype(np.float32) for _, x in v.grab([i - 1, i], w, h)]
    if len(f) < 2:
        return ""
    a, b = f
    d = np.abs(a - b).mean()
    if d < 2:
        return ""
    if np.abs(255 - a - b).mean() < 0.35 * d:
        return "colours inverted"
    g = [x @ np.array([0.299, 0.587, 0.114], np.float32) for x in f]
    vec, ok, _, _ = flow(g[0], g[1])
    M, sh, _ = camera(vec, ok)
    if sh < 0.45 or ok.sum() < 12:
        return ""
    dx, dy = (M @ [w / 2, h / 2, 1] - [w / 2, h / 2]) / k
    z = math.hypot(M[0, 0], M[1, 0]) - 1
    r = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    p = []
    if math.hypot(dx, dy) > 3:
        p.append(f"shifted {compass(dx, dy)} {math.hypot(dx, dy):.0f} px")
    if abs(z) > 0.012:
        p.append(f"{'bigger' if z > 0 else 'smaller'} by {abs(z) * 100:.0f}%")
    if abs(r) > 0.6:
        p.append(f"turned {abs(r):.1f} degrees")
    return "whole picture " + ", ".join(p) if p else ""
