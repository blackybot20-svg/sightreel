"""The facts at a glance, in few words."""

import numpy as np


def spans(q):
    return ", ".join(f"{a:.2f}-{b:.2f}" for a, b in q)


def camera(F):
    c = F.camera
    move = max(np.ptp(c[k].y[a:b]) for k in ("pan", "tilt") for a, b in F.shots)
    if c["still"] or (move < 0.004 * max(F.W, F.H) and np.ptp(c["zoom"].y) < 0.006):
        return True, "camera: still" + (" within each shot" if F.cuts else "")
    s = float(np.median(c["sure"].y))
    out = (
        f"camera: moves. pan {np.ptp(c['pan'].y):.0f} px, tilt {np.ptp(c['tilt'].y):.0f} px, zoom {c['zoom'].y.min():.2f}-"
        f"{c['zoom'].y.max():.2f}x, roll {np.ptp(c['roll'].y):.1f}°; {s:.0%} of the points agree"
    )
    if s < 0.75:
        out += (
            ". CAREFUL: a big moving thing may have been taken for the ground. Leave it out with f.ignore(track) before you use"
            " places, turns or f.camera, and check that something fixed stands still"
        )
    return False, out


def timeline(F, movers):
    out = [repr(F)]
    if len(F.t) > 3:
        still, words = camera(F)
        out.append(words)
        if F.cuts:
            out.append("cuts at: " + ", ".join(f"{t:.3f}" for t in F.cuts[:40]))
        if movers or (movers is None and still):
            M = F.movers
            clear = [m for m in M if m.worth > 0.08 * M[0].worth][:8] if M else []
            if len(M) > 40 and not movers:
                out.append(
                    f"moving parts: {len(M)}, too many to be whole things. Point at what matters with f.follow"
                )
            else:
                out.append(f"moves ({len(M)} found, the clearest here; in px of the source):")
                for m in clear:
                    out.append(one(m))
    if F.v.audio:
        e = F.sound
        h = [q for q in e.hits if F.start <= q <= F.end]
        out.append(
            f"sound: {len(h)} hits"
            + (": " + ", ".join(f"{q:.2f}" for q in h[:20]) + (" ..." if len(h) > 20 else "") if h else "")
        )
        t = e.beat(F.start, F.end)
        if t and t[1] > 0.3:
            out.append(f"  steady beat, {t[0]:.1f} a minute (strength {t[1]:.2f})")
        got = e.heard(F.start, F.end, 5)
        if got:
            out.append("  sounds like " + "; ".join(f"{n} {spans(sp[:4])}" for n, _, sp in got))
    else:
        out.append("sound: none")
    try:
        got = F.text(times=np.unique(np.linspace(F.t[0], F.t[-1], 4)), least=0.7) if len(F.t) else []
        seen = {}
        for g in got:
            seen.setdefault(g["text"], []).append(g["t"])
        if seen:
            out.append(
                "writing: "
                + "; ".join(
                    f"'{k}' at {', '.join(f'{x:.1f}' for x in v)}" for k, v in list(seen.items())[:12]
                )
            )
    except RuntimeError:
        pass
    return "\n".join(out)


def one(m):
    v = m.speed()
    r, g, b = m.colour
    line = (
        f"  {m.id} {m.t[0]:6.2f}-{m.t[-1]:6.2f}s  {np.median(m.w):4.0f}x{np.median(m.h):<4.0f} rgb({r},{g},{b})"
        f"  ({m.x[0]:.0f},{m.y[0]:.0f}) -> ({m.x[-1]:.0f},{m.y[-1]:.0f})  top {v.y.max():.0f} px/s at {v.t[v.y.argmax()]:.2f}"
    )
    st = m.stops()
    if st:
        line += "  rests " + spans(st[:3]) + (" ..." if len(st) > 3 else "")
    best = max(
        (q for q in (m.series(k).period() for k in "xy") if q), key=lambda q: q["strength"], default=None
    )
    if best and best["strength"] > 0.5 and best["cycles"] > 2:
        line += f"  repeats every {best['seconds']:.3f}s ({best['cycles']:.0f} times)"
    return line
