"""hear: what a sound tells beyond its name. every mode rests on one law of physics and says so."""

import math

import numpy as np
from PIL import Image, ImageDraw

from .. import measure as M
from ..audio import SR, load
from ..sheets import save
from ..util import clock, die, font, parse_time, turbo
from ..video import Video
from .common import report_image, time_range

WHITE, GOLD, GREY, DARK = (255, 255, 255), (255, 225, 90), (170, 170, 180), (16, 16, 20)
LONGEST = {"bounce": 60, "fill": 60, "turn": 60, "pass": 30, "gap": 300}


def cmd_hear(v, a):
    s, e = time_range(v, a)
    if not v.audio:
        return print("this video has no audio track")
    if v.dur > 1e8:
        e = s + len(load(v.path, 8000)) / 8000
    most = LONGEST.get(a.what, 600)
    if e - s > most:
        e = s + most
        print(f"only {clock(s)}-{clock(e)} is measured; choose another part with --start and --end")
    x = piece(v, s, e)
    if len(x) < 0.3 * SR:
        die("that stretch is too short")
    if np.abs(x).max() < 1e-5:
        return print("that stretch is silent")
    MODES[a.what](v, a, x, s, s + len(x) / SR)


def piece(v, s, e):
    """the sound from s to e by itself"""
    return load(v.path, SR, (s, e, e))[round(s * SR) :]


# ---------------------------------------------------------------- pictures


def ticks(a, b, room):
    """round numbers from a to b, at most about `room` of them"""
    s = next(
        s for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 60, 300, 1200, 1e9) if (b - a) / s <= room
    )
    return [k * s for k in range(math.ceil(a / s - 1e-6), int(b / s + 1e-6) + 1)]


def chart(Z, t, g, title, curve=(), marks=(), w=1000, h=380, low=-0.5, high=2.0):
    """a picture of Z (times x pitches): brighter = stands out more. curve = [(times, pitches, colour)] drawn as dots
    just under the band so that it stays visible; marks = [(time, words)]"""
    L, T, B = 52, 40, 22
    pw, ph = w - L - 8, h - T - B
    im = Image.new("RGB", (w, h), DARK)
    d = ImageDraw.Draw(im)
    f, a, b = font(12), float(t[0]), float(t[-1])
    c = np.clip(np.searchsorted(t, np.linspace(a, b, pw)), 0, len(t) - 1)
    r = np.clip(np.round(np.linspace(len(g) - 1, 0, ph)).astype(int), 0, len(g) - 1)
    z = np.clip((Z[np.ix_(c, r)].T - low) / (high - low), 0, 1)
    im.paste(Image.fromarray((turbo(z) * np.clip(z * 3, 0, 1)[..., None]).astype(np.uint8)), (L, T))
    X = lambda q: L + (q - a) / max(b - a, 1e-9) * pw
    Y = lambda q: T + ph * (1 - math.log(q / g[0]) / math.log(g[-1] / g[0]))
    for hz in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if g[0] <= hz <= g[-1]:
            d.line((L - 4, Y(hz), L, Y(hz)), fill=GREY)
            d.text((L - 6, Y(hz)), f"{hz}" if hz < 1000 else f"{hz // 1000}k", font=f, fill=GREY, anchor="rm")
    for q in ticks(a, b, pw / 60):
        d.line((X(q), T + ph, X(q), T + ph + 4), fill=GOLD)
        d.text((X(q), T + ph + 13), f"{q:g}", font=f, fill=GOLD, anchor="mm")
    for ts, fs, col in curve:
        k = max(1, len(ts) // 110)
        for q, hz in zip(ts[::k], fs[::k]):
            if g[0] < hz < g[-1]:
                d.ellipse((X(q) - 2, Y(hz) - 2, X(q) + 2, Y(hz) + 2), fill=col)
    for q, words in marks:
        d.line((X(q), T - 4, X(q), T + ph), fill=WHITE)
        d.text((X(q), T - 11), words, font=f, fill=WHITE, anchor="mm")
    d.text((L, 10), title, font=font(13), fill=GOLD, anchor="lm")
    return im


def view(x, a, lo=60, hi=9000, n=1024, hop=220, own=False):
    """a spectrogram for `chart`: level over the noise, or with own=True over the rest of its moment"""
    Z, t, g = M.bright(x, SR, lo, hi, n, hop, 1e-7)
    if own:
        return Z, t + a, g
    P, t, f = M.stft(x, SR, n, hop, 2)
    L = np.log(np.stack([np.interp(g, f, p) for p in P]) + 1e-7)
    return (L - np.percentile(L, 30, 0)) / 2.5, t + a, g


# ---------------------------------------------------------------- the modes


def size(m):
    return f"{m * 1000:.0f} mm" if m < 0.02 else f"{m * 100:.0f} cm" if m < 1 else f"{m:.2f} m"


def bounce(v, a, x, s, e):
    print("law: a thing that is in the air for T seconds between two hits rose 9.81 x T x T / 8 metres")
    d = v.outdir(a.out)
    free = parse_time(a.released) if a.released else None
    if a.hits:
        found = [(99.0, np.array([parse_time(q) for q in a.hits.split(",")]))]
    else:
        t, db, _ = M.strikes(x, SR)
        found, t = [], t + s
        for _ in range(3):
            c = M.chain(t, db)
            # the longer the stretch, the more often chance finds a chain; in a long one only good ones are told
            sure = c[0] - math.log(max(1, (e - s) / 5)) if c else 0
            if sure < (2 if e - s <= 6 and not found else 5):
                break
            found.append((sure, t[c[1]]))
            keep = (t < t[c[1][0]] - 0.02) | (t > t[c[1][-1]] + 0.02)
            t, db = t[keep], db[keep]
    if not found:
        return print(
            "no hits whose gaps shrink by a constant ratio: nothing is heard bouncing to rest here. fewer than 4 "
            "bounces can't be told from chance. choose a few seconds around the drop with --start and --end; if you see two or more hits yourself, give their times with --hits"
        )
    found.sort(key=lambda q: q[1][0])
    rows = []
    for score, h in found:
        print(
            f"{'given' if a.hits else 'CLEAR' if score >= 7.5 else 'FAIR: use it only if you see something bounce' if score >= 5 else 'WEAK, may well be chance: use it only if you see something bounce'}: "
            f"{len(h)} hits at "
            + ", ".join(clock(q) for q in h)
            + ("" if a.hits else f" (evidence {score:.1f})")
        )
        gaps = np.diff(h)
        print("  rose between the hits: " + ", ".join(size(M.G * g * g / 8) for g in gaps[:8]))
        if free is not None and free < h[0]:
            fall = h[0] - free
            top = M.G * fall**2 / 2
            slip = 0.02 / fall * 2
            print(
                f"  let go at {clock(free)}, first hit {fall:.3f} s later: fell {size(top)} (give or take {slip * 100:.0f}% for one frame of doubt)"
                + (f"; first bounce keeps {gaps[0] / 2 / fall * 100:.0f}% of the speed" if len(gaps) else "")
            )
        if len(gaps) < 2:
            if free is None:
                print(
                    "  one gap gives no bounce factor, so not the height of the drop; add --released TIME if it is seen"
                )
            continue
        o = M.bounce(h)
        print(
            "  each bounce keeps "
            + ", ".join(f"{q * 100:.0f}%" for q in o["each"][:8])
            + f" of the speed; the first one about {o['e'] * 100:.0f}%, so {o['e'] ** 2 * 100:.0f}% of the height"
        )
        print(
            f"  DROPPED FROM about {size(o['drop'])} (likely {size(o['lo'])} to {size(o['hi'])}) above where it hits, let go near "
            f"{clock(max(0, o['release']))} ({clock(max(0, o['early']))} to {clock(max(0, o['late']))}). it comes to rest near {clock(o['rest'])}"
        )
        if len(gaps) == 2 and not a.hits:
            print("  with only 3 hits nothing checks the ratio")
        rows.append((h, o))
    if v.n:
        print(
            "check: `read --start --end` around the time it is let go. seen there, give it as --released for a direct measure"
        )
    print(
        "holds for a ball or coin that is let go, not thrown, and lands on the same hard floor each time. thrown up or down: "
        "the height it would have needed. a light ball in the air (table tennis, paper) falls slower: true height a few % more"
    )
    if rows:
        report_image(*save(path_picture(x, s, e, rows), d, f"bounce_{s:.2f}-{e:.2f}.png"))


def path_picture(x, s, e, rows):
    """the spectrogram with the hits, and over it the path the thing took"""
    a = max(s, min(max(s, o["early"]) for _, o in rows) - 0.3)
    b = min(e, max(h[-1] for h, _ in rows) + 0.5)
    Z, t, g = view(x[int((a - s) * SR) : int((b - s) * SR)], a, n=512, hop=max(44, int((b - a) * SR / 900)))
    im = chart(
        Z,
        t,
        g,
        "what is heard, with the hits",
        marks=[(q, "") for h, _ in rows for q in h[:14]],
        h=250,
        low=0.1,
    )
    top = Image.new("RGB", (im.width, im.height + 200), DARK)
    top.paste(im, (0, 200))
    d, L, pw = ImageDraw.Draw(top), 52, im.width - 60
    X = lambda q: L + (q - a) / (b - a) * pw
    high = max(o["drop"] for _, o in rows)
    Y = lambda m: 190 - m / high * 150
    for m in ticks(0, high, 4):
        d.line((L, Y(m), L + pw, Y(m)), fill=(50, 50, 60))
        d.text((L - 6, Y(m)), f"{m:g}", font=font(12), fill=GREY, anchor="rm")
    for h, o in rows:
        q = np.linspace(max(a, o["release"]), h[0], 60)
        pts = [(X(z), Y(max(0, o["drop"] - M.G * (z - o["release"]) ** 2 / 2))) for z in q]
        for p, r in zip(h, h[1:]):
            u = np.linspace(p, r, 40)
            pts += [(X(z), Y(M.G / 2 * (z - p) * (r - z))) for z in u]
        d.line(pts, fill=(90, 230, 90), width=2)
        d.text(
            (X(q[0]) + 6, Y(o["drop"]) - 2),
            f"let go: {size(o['drop'])}",
            font=font(13),
            fill=WHITE,
            anchor="lb",
        )
    d.text(
        (L, 10),
        "height in metres, worked out from the gaps between the hits",
        font=font(13),
        fill=GOLD,
        anchor="lm",
    )
    return top


def fill(v, a, x, s, e):
    print(
        "law: the air left above the liquid rings at 343 / (4 x (its depth + 0.3 x the opening's width)) Hz, so the tone climbs as it fills"
    )
    o = M.filling(x, SR, 0, e - s)
    if not o or len(o["t"]) < 20:
        return print("nothing that climbs steadily is heard here")
    level = (
        "CLEAR"
        if o["s"] >= 2
        else "FAIR: believe it only if the dots lie on a bright band"
        if o["s"] >= 0.7
        else "NOT FOUND: the numbers below are noise unless the picture shows a climbing band"
    )
    print(
        f"climbing resonance: {level} (evidence {o['s']:.1f}; other things that slide upwards, like a siren or a voice, reach 1.5)"
    )
    t, f = o["t"] + s, o["f"]
    wide = a.width or 7.5
    left = np.maximum(0, M.AIR / 4 / f * 100 - 0.3 * wide)
    slack = 0.3 * (0 if a.width else 1.5) + 0.04 * M.AIR / 4 / f * 100
    print(
        f"  opening {wide:g} cm wide"
        + ("" if a.width else " (a guess, for a glass or mug: give the real one with --width)")
    )
    print("  time      tone     air above the liquid" + ("   full" if a.height else ""))
    for i in np.linspace(0, len(t) - 1, min(9, max(3, int((t[-1] - t[0]) / 0.25) + 1))).astype(int):
        full = f"   {np.clip(1 - left[i] / a.height, 0, 1) * 100:3.0f}%" if a.height else ""
        print(f"  {clock(t[i]):>7} {f[i]:6.0f} Hz   {left[i]:4.1f} cm (+-{slack[i]:.1f}){full}")
    n = max(5, len(t) // 5)
    p, q = left[:n].mean(), left[-n:].mean()
    print(
        f"  the level rose {p - q:.1f} cm from {clock(t[0])} to {clock(t[-1])}. "
        + (
            ""
            if a.height
            else f"IF it was empty at the start, it ends about {np.clip(1 - left[-1] / max(left[0], 0.1), 0, 1) * 100:.0f}% full in height; --height CM (inside) gives the share at every moment"
        )
    )
    s1, c1 = np.polyfit(t, left, 1)
    if s1 < 0:
        end = -c1 / s1
        print(
            f"  at this pace the rim is reached near {clock(end)}"
            + (", so it was stopped before" if end > t[-1] + 0.3 else "")
        )
    print(
        "  straight-sided glasses, cups, cans, buckets. a bottle or jar with a neck rings lower and climbs slowly, then fast at the neck: "
        "use only WHEN the climb ends. if a second bright band lies at a third of the dots' pitch, that one is the real tone"
    )
    Z, ts, g = M.bright(x, SR, 180, 7000, 2048, SR // 60)
    im = chart(
        M.smooth(Z, 7),
        ts + s,
        g,
        "Hz: a bright band that climbs = a vessel filling up; white dots = the band that was measured",
        [(t, f / 1.07, WHITE)],
    )
    report_image(*save(im, v.outdir(a.out), f"fill_{s:.2f}-{e:.2f}.png"))


def one_turn(x):
    """everything `turn` measures of one recording"""
    o = M.turning(x, SR)
    o["mean"] = float(np.median(o["f"]))
    o["knocks"], o["table"] = M.knocks(x, SR, o)
    o["lines"] = M.lines(o["orders"]) if o["orders"] else []
    P, _, f = M.stft(x, SR, 2048, 1024)
    p = np.median(P, 0)
    e = [31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 11000]
    o["bands"] = {
        (lo, hi): 10 * math.log10(p[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in zip(e, e[1:])
    }
    return o


def share(r):
    """a ratio in words: 1/2, 1/3 or 2.47"""
    for n in (1, 2, 3, 4, 6, 8):
        k = round(r * n)
        if k and k / n < 8 and abs(r * n / k - 1) < 0.005:
            return f"{k}" if n == 1 else f"{k}/{n}"
    return f"{r:.2f}"


def turn(v, a, x, s, e):
    print(
        "law: whatever turns repeats, so its sound is a stack of tones at multiples of one base rate; what goes wrong adds its own rate"
    )
    if len(x) < 2 * SR:
        die("a turning rate needs at least 2 seconds, better 10")
    o = one_turn(x)
    sure = "CLEAR" if o["clear"] > 1.0 else "FAIR" if o["clear"] > 0.55 else "NOT FOUND"
    f = o["f"]
    print(
        f"base rate: {sure} (evidence {o['clear']:.1f}): {o['mean']:.1f} a second, {f.min():.1f} to {f.max():.1f}"
    )
    if o["clear"] <= 0.55:
        print(
            "  nothing here turns evenly and loudly enough, or it is slower than 14 beats a second: then use `beat`, or a stretch where it runs steadily"
        )
        w, same, agree = M.whole(x, SR)
        if same > 0.5 and agree > 0.6:
            print(f"  but the whole waveform comes back {w:.1f} times a second ({same * 100:.0f}% alike)")
        return report_image(
            *save(turn_picture(x, s, o, "sound"), v.outdir(a.out), f"turn_{s:.2f}-{e:.2f}.png")
        )
    n = min(8, max(2, int((e - s) / 1.5)))
    print(
        "  over time: "
        + ", ".join(f"{clock(o['t'][i] + s)} {f[i]:.1f}" for i in np.linspace(0, len(f) - 1, n).astype(int))
    )
    drift = (np.median(f[-max(3, len(f) // 6) :]) / np.median(f[: max(3, len(f) // 6)]) - 1) * 100
    if abs(drift) > 1.5:
        print(f"  {'speeds up' if drift > 0 else 'slows down'} by {abs(drift):.0f}% from start to end")
    if a.cylinders:
        per, why = (
            2 / a.cylinders * (0.5 if a.twostroke else 1),
            f"{a.cylinders} cylinders, {'two' if a.twostroke else 'four'}-stroke, base rate = firing",
        )
    elif a.blades:
        per, why = 1 / a.blades, f"{a.blades} blades or teeth, base rate = blades passing"
    else:
        per = None
    grid = min((50, 60, 100, 120), key=lambda q: abs(o["mean"] / q - 1))
    if abs(o["mean"] / grid - 1) < 0.006 and f.max() / f.min() < 1.02:
        print(
            f"  this is {grid} Hz, the power line: electric hum or a mains motor's magnets, not proof that anything turns so fast"
        )
    for q in (60, 50, 30, 25):
        if 0.95 < o["mean"] / q < 0.9935 and np.std(f) < 0.015 * o["mean"]:
            print(
                f"  just under {q}: what a mains motor does on a {q if q > 30 else 2 * q} Hz grid (fridge, pump, washer), so likely one, turning {o['mean'] * 60:.0f} times a minute"
            )
    w, same, agree = M.whole(x, SR)
    if same > 0.5 and agree > 0.6:
        n = o["mean"] / w
        print(
            f"  the whole waveform comes back {w:.1f} times a second ({same * 100:.0f}% alike)"
            + (
                ""
                if n < 1.5
                else f": {n:.1f} base beats. for a four-stroke engine that is one full cycle, so {w * 120:.0f} turns a minute"
                + (
                    f" and {round(n)} cylinders"
                    if abs(n - round(n)) < 0.08 * n / 4 + 0.05 and round(n) < 13
                    else ""
                )
                + f"; for a rotor or fan one blade passing or one turn ({w * 60:.0f} a minute)"
            )
        )
    if per:
        print(f"  TURNS: {o['mean'] * per * 60:.0f} a minute ({why})")
    else:
        q = o["mean"] * 60
        print(
            f"  turns a minute, if the base rate is one thing a turn: {q:.0f}; a four-stroke engine firing with 1, 2, 3, 4, 6, 8 cylinders: "
            + ", ".join(f"{q * 2 / c:.0f}" for c in (1, 2, 3, 4, 6, 8))
            + f"; a fan with 3, 4, 5, 7 blades: {q / 3:.0f}, {q / 4:.0f}, {q / 5:.0f}, {q / 7:.0f}. say which: --cylinders or --blades"
        )
    strong = sorted(o["lines"], key=lambda q: -q[2])[:10]
    if strong:
        top = strong[0][2]
        print(
            "  tones at these multiples of it (dB under the strongest): "
            + ", ".join(f"{share(m)} ({d - top:.0f})" for m, _, d in sorted(strong))
        )
        part = [
            q for q in strong if q[2] > top - 20 and any(abs(q[0] * n - 1) < 0.04 for n in (2, 3, 4, 6, 8))
        ]
        if part and o["clear"] > 0.55:
            m = min(q[0] for q in part)
            print(
                f"  tones BELOW the base rate, down to {share(m)} of it: every {1 / m:.0f}. beat differs from the others. usually one cylinder that "
                "fires weakly or not at all, one bent or dirty blade, or the base rate is really this lower one"
            )
    print("repeated knocks and swells (how often against the base rate, how deep the loudness swings):")
    if not o["knocks"]:
        print("  none stand out")
    for k in o["knocks"][:4]:
        print(
            f"  {k['rate'] * o['mean']:6.1f} a second = {share(k['rate'])} x base, {k['band'][0]}-{k['band'][1]} Hz, evidence {k['clear']:.1f}, swing {k['deep'] * 100:.0f}%: {meaning(k, per)}"
        )
    print(
        "  leads, not a diagnosis: the same pattern can have a harmless cause. compare with a good machine or an older recording: --against FILE"
    )
    ims = [turn_picture(x, s, o, "now")]
    if a.against:
        w = Video(a.against)
        if not w.audio:
            die("--against: that file has no sound")
        y = load(w.path, SR)[: 60 * SR]
        b = one_turn(y)
        against(o, b, per)
        ims.insert(0, turn_picture(y, 0, b, "before: " + a.against.split("/")[-1][:40]))
    im = Image.new("RGB", (ims[0].width, sum(i.height for i in ims)), DARK)
    for k, i in enumerate(ims):
        im.paste(i, (0, sum(q.height for q in ims[:k])))
    report_image(*save(im, v.outdir(a.out), f"turn_{s:.2f}-{e:.2f}.png"))


def meaning(k, per):
    """what a repetition rate usually points to"""
    r = k["rate"]
    part = lambda q: abs(1 / q - round(1 / q)) < 0.025 / q if q < 1 else abs(q - round(q)) < 0.012 * q
    faint_ = "" if k["clear"] > 2 else " (weakly heard)"
    if abs(r - 1) < 0.015:
        return "the base rate itself: normal"
    if per:
        q = r / per
        if abs(q - 1) < 0.015:
            return (
                "once a turn: something on the shaft itself, a loose or worn part, a knock at the crank, a blade that touches"
                + faint_
            )
        if abs(q - 0.5) < 0.008:
            return (
                "once every two turns: valve gear, camshaft or one cylinder of a four-stroke that differs. a small swing is normal, a big or new one is not"
                + faint_
            )
        if part(q) and q > 1:
            return f"{round(q)} times a turn: teeth, blades or normal firing" + faint_
        if q > 1:
            return (
                f"{q:.2f} times a turn, NOT a whole number: typical of a rolling bearing (balls passing a worn spot) or a belt"
                + faint_
            )
        return f"once every {1 / q:.1f} turns: a belt or a slower shaft" + faint_
    if part(r):
        return (
            f"one beat in {round(1 / r)} is different: one cylinder, blade or side"
            if r < 1
            else "locked to the base rate"
        ) + faint_
    if any(part(r * n) for n in (2, 3, 4)):
        return "locked to the turning; --cylinders or --blades says how often a turn" + faint_
    return (
        "NOT locked to the base rate: a rolling bearing, a belt, a second machine or something loose" + faint_
    )


def against(o, b, per):
    """what is new in o against the older or healthy recording b"""
    print(f"against the other recording: base rate {o['mean']:.1f} now, {b['mean']:.1f} there")
    d = {k: o["bands"][k] - b["bands"][k] for k in o["bands"]}
    mid = float(np.median(list(d.values())))
    print(
        "  loudness by band, with the overall difference taken out: "
        + ", ".join(f"{lo}-{hi} Hz {q - mid:+.0f} dB" for (lo, hi), q in d.items())
    )
    big = [(k, q - mid) for k, q in d.items() if abs(q - mid) >= 6]
    if not big:
        print("  no band differs by 6 dB or more")
    old = lambda m: max((q[1] for q in b["lines"] if abs(q[0] / m - 1) < 0.02), default=0)
    new = [(m, c - max(old(m), 5)) for m, c, _ in o["lines"] if c - max(old(m), 5) > 7]
    if new:
        print(
            "  tones that are new or stand out more: "
            + ", ".join(f"{share(m)} x base (+{q:.0f} dB)" for m, q in new[:8])
        )
    fresh, seen = False, []
    # the usual rates are compared even where another pattern hides them
    usual = (per, per / 2, 1) if per else (1, 1 / 2, 1 / 3, 1 / 4)
    more = [
        dict(rate=q, band=z, clear=9.0, deep=M.swing(o["table"], z, q)) for q in usual for z in o["table"]
    ]
    for k in o["knocks"] + sorted(more, key=lambda k: M.swing(b["table"], k["band"], k["rate"]) - k["deep"]):
        if any(abs(k["rate"] / q - 1) < 0.02 for q in seen):
            continue
        was = M.swing(b["table"], k["band"], k["rate"])
        if k["deep"] > max(2 * was, was + 0.1):
            fresh = True
            seen.append(k["rate"])
            print(
                f"  NEW OR STRONGER REPETITION: {k['rate'] * o['mean']:.1f} a second = {share(k['rate'])} x base, {k['band'][0]}-{k['band'][1]} Hz, "
                f"swing {was * 100:.0f}% there, {k['deep'] * 100:.0f}% now: {meaning(k, per)}"
            )
    if not new and not fresh:
        print("  no new tone and no new repetition")
    print(
        "  fair only with the same place, distance, phone and speed; another room or automatic gain changes the bands, not the repetition rates"
    )


def turn_picture(x, s, o, name):
    P, t, f = M.stft(x, SR, 8192, max(1, int(len(x) / 500)))
    g = 15 * 2 ** (np.arange(int(48 * math.log2(3000 / 15))) / 48)
    U = M.upright(P[:, : f.searchsorted(3300)], 14)
    Z = np.stack([np.interp(g, f[: U.shape[1]], u) for u in U])
    dots = [(o["t"] + s, o["f"], WHITE)] if o["clear"] > 0.55 else []
    return chart(
        Z,
        t + s,
        g,
        f"{name}: level lines = turning" + (f"; white = base rate {o['mean']:.1f} a second" if dots else ""),
        dots,
        h=300,
        low=0.3,
        high=3.5,
    )


def passing(v, a, x, s, e):
    print(
        "law: what comes closer sounds higher by (speed / 343), what goes away lower: the fall of all its tones gives the speed"
    )
    if len(x) < 2 * SR:
        die("this needs the sound from before to after it passes, at least 2 seconds")
    o = M.past(x, SR)
    if o["gain"] < 0.4:
        print(
            f"NOT FOUND (evidence {o['gain']:.1f}, needs 0.4): no tones that fall together. tyre and wind noise alone has none; an engine, siren, horn or propeller does"
        )
    else:
        k = 3.6
        print(
            f"SPEED about {o['v'] * k:.0f} km/h ({o['lo'] * k:.0f} to {o['hi'] * k:.0f}), {o['v']:.1f} m/s; nearest at {clock(o['tc'] + s)}, roughly {o['d']:.0f} m away (that is much less sure). evidence {o['gain']:.1f}"
        )
        if abs(o["own"]) > 0.003:
            print(
                f"  its own pitch {'climbs' if o['own'] > 0 else 'falls'} by {abs(o['own']) * 100:.1f}% of an octave a second besides: it speeds up or slows down, so trust the range, not the number"
            )
    print(
        "  holds for an even speed past a microphone that stands still. a wailing siren or a gear change can fake or hide it: check that ALL tones fall together, once"
    )
    c = M.AIR / np.sqrt(o["d"] ** 2 + (o["v"] * (o["t"] - o["tc"])) ** 2)
    away = o["v"] ** 2 * (o["t"] - o["tc"]) * c / M.AIR
    top = o["g"][int(o["Z"].mean(0).argmax())]
    fit = [(o["t"] + s, top / (1 + away / M.AIR), WHITE)] if o["gain"] >= 0.4 else []
    im = chart(
        o["Z"],
        o["t"] + s,
        o["g"],
        "Hz: tones that all fall together at one moment = passing by; white = the fall this speed gives",
        fit,
        [(o["tc"] + s, "nearest")] if fit else (),
    )
    report_image(*save(im, v.outdir(a.out), f"pass_{s:.2f}-{e:.2f}.png"))


def gap(v, a, x, s, e):
    print("law: light comes at once, sound at 343 m a second (3 s = 1 km)")
    if a.seen:
        seen = [parse_time(q) for q in a.seen.split(",")]
    elif v.n:
        from ..light import patches

        t, P = patches(v, v.at(s), v.at(e - 1e-3) + 1)
        y = np.log(P.mean((1, 2, 3)) + 1e-4)
        up = np.concatenate([[0, 0], y[2:] - y[:-2]])
        least, back = (
            max(0.12, 8 * float(np.median(np.abs(up)))),
            int(0.6 / max(1e-3, float(np.median(np.diff(t))))),
        )
        seen = []
        for i in np.argsort(-up):
            if up[i] < least or len(seen) >= 4:
                break
            if t[i] - t[0] < 0.25:
                continue  # the encoder's first frames
            before = y[max(0, i - 2)]
            if y[i : i + back + 1].min() - before > 0.5 * (y[i : i + 3].max() - before):
                continue  # it stays bright: a cut, a lamp or the camera's own exposure
            if all(abs(t[i] - q) > 0.7 for q in seen):
                seen.append(float(t[i]))
        seen.sort()
        print(
            "flashes in the picture: "
            + (
                ", ".join(clock(q) for q in seen)
                or "none that is short and lights up the whole picture; give the moment you see it with --seen"
            )
        )
    else:
        die("this file has no picture: give the moment of the flash with --seen")
    if not seen:
        return
    # a far bang arrives dull and slowly: loudness over 0.1 s, all pitches
    n = SR // 50
    P, t, f = M.stft(x, SR, 2048, n)
    db = 10 * np.log10(M.smooth(P[:, (f > 30) & (f < 4000)].sum(1), 5) + 1e-9)
    for k, q in enumerate(seen):
        if a.heard:
            h = parse_time(a.heard.split(",")[min(k, a.heard.count(","))])
        else:
            i = int((q - s) * SR / n)
            calm = np.median(db[max(0, i - 150) : i + 3]) if i > 5 else np.percentile(db, 20)
            on = np.flatnonzero(db[i + 1 :] > calm + 8)
            if not len(on):
                print(
                    f"  seen {clock(q)}: nothing gets 8 dB louder after it"
                    + (
                        f", so it was more than {(t[-1] + s - q) * 0.343:.1f} km away, or too faint"
                        if e - q > 3
                        else ""
                    )
                )
                continue
            h = float(t[i + 1 + on[0]] + s)
        g = h - q
        if g < 0:
            print(f"  seen {clock(q)}, heard {clock(h)}: the sound comes first, so this is another bang")
            continue
        m, slip = g * M.AIR, 0.06 + 0.02 * g
        far = lambda z: f"{z:.0f} m" if z < 1000 else f"{z / 1000:.1f} km"
        print(
            f"  seen {clock(q)}, heard {clock(h)}: {g:.2f} s, so {far(m)} away ({far(max(0, m - slip * M.AIR))} to {far(m + slip * M.AIR)})"
        )
    print(
        "  thunder starts at the nearest end of the flash. files can have sound and picture shifted by 0.05 s (17 m): for near bangs check with `sync`. check that the sound belongs to that flash"
    )


def room(v, a, x, s, e):
    print(
        "law: a room swallows sound at an even rate, so the tail after a clap falls in a straight line of dB; a far wall sends it back after 2 x distance / 343 s"
    )
    t, db, _ = M.strikes(x, SR)
    t = t[db > db.max() - 10] if len(t) else t
    if not len(t):
        return print("no sharp hits to listen to: clap a few times")
    r = M.fading(x, SR, t)
    if r:
        m = float(np.median([q[1] for q in r]))
        kind = (
            "outdoors or a small furnished room"
            if m < 0.3
            else "a furnished living room or office"
            if m < 0.6
            else "a bare room, kitchen or classroom"
            if m < 1.0
            else "a bathroom, stairwell or hall"
            if m < 2
            else "a church, large hall or tunnel"
        )
        print(
            f"tail: {m:.2f} s for 60 dB ({min(q[1] for q in r):.2f} to {max(q[1] for q in r):.2f} over {len(r)} hits). usual for {kind}"
        )
        print(
            "  the hits' own ringing sets the least it can show: use claps, a balloon or a slammed book, not glass or metal"
        )
    else:
        print("tail: can't be measured, no hit stands 20 dB over the noise and dies away undisturbed")
    q = M.echo(x, SR, t)
    if q and q[0] > 0.105 and q[1] >= 3.5 and q[2] >= max(2, 0.6 * q[3]):
        print(
            f"ECHO after {q[0]:.3f} s, in {q[2]} of {q[3]} hits (evidence {q[1]:.1f}): a wall or cliff about {q[0] * M.AIR / 2:.0f} m away"
        )
    else:
        print(
            "no separate echo"
            + (
                " (needs two hits or more)"
                if not q
                else " between 0.11 and 2.5 s, so no single far wall from 19 to 430 m"
            )
        )


def beat(v, a, x, s, e):
    print(
        "law: a clock, pump, drip or pendulum keeps one period; a pendulum of length L takes 2 x pi x sqrt(L / 9.81) s there and back"
    )
    t, db, _ = M.strikes(x, SR)
    o = M.ticking(t, db) if len(t) else None
    if not o or o["clear"] < 0.4:
        return print(
            "no even beat"
            + (
                f" (best guess {o['period']:.3f} s, evidence {o['clear']:.1f}, needs 0.4)"
                if o and o["clear"] > 0.1
                else ""
            )
            + ". for uneven hits use `audio`, which counts them"
        )
    p, w = o["period"], 1.6 * o["err"]
    print(
        f"EVEN BEAT every {p:.4f} s (+-{p * w:.4f}), {60 / p:.2f} a minute, evidence {o['clear']:.1f}: {o['heard']} of {o['of']} beats heard, {o['other']} other hits; single beats stray by {o['jitter'] * 1000:.1f} ms"
    )
    if (
        abs(o["split"]) > max(0.002, 2.5 * o["jitter"] / math.sqrt(o["heard"]))
        and abs(o["split"]) > 0.4 * o["jitter"]
    ):
        print(
            f"  tick and tock are uneven: gaps {p + o['split']:.3f} and {p - o['split']:.3f} s in turn ({abs(o['split']) * 1000:.0f} ms out of beat)"
        )
    if o["jitter"] < 0.02 * p:
        near = min((1, 0.5, 0.4, 1 / 3, 0.25, 0.2, 1 / 6, 0.125, 0.1, 2), key=lambda q: abs(q / p - 1))
        off = (near / p - 1) * 86400
        if abs(near / p - 1) < 0.01:
            print(
                f"  a clock with {1 / near:g} ticks a second would run {abs(off):.0f} s a day {'fast' if off > 0 else 'slow'}, +-{max(w, 5e-5) * 86400:.0f} s (the recorder's own clock is out by up to 4 s a day)"
            )
        print(
            f"  a pendulum that ticks at each end: {M.G * (p / math.pi) ** 2 * 100:.1f} cm long; that ticks once there and back: {M.G * (p / 2 / math.pi) ** 2 * 100:.1f} cm"
        )
    print(f"  drops: {60 / p:.0f} a minute; at 20 drops to a millilitre {60 / p * 60 / 20:.0f} ml an hour")


def hum(v, a, x, s, e):
    print(
        "law: power lines swing 50 times a second in most of the world, 60 in North America, parts of South America and Asia; transformers and lamps hum at twice that"
    )
    o = M.mains(x, SR)
    if not o or o[2] < 11 or o[3] < 4:
        return print(
            "no clear mains hum"
            + (
                f" (best guess {o[0]} Hz, only {o[2]:.0f} dB out of the noise, {o[3]:.0f} dB better than the other)"
                if o
                else ": too short"
            )
        )
    print(
        f"MAINS HUM: {o[0]} Hz grid, measured {o[1]:.3f} Hz, {o[2]:.0f} dB out of the noise, {o[3]:.0f} dB better than the other grid, {o[4]} multiples"
    )
    print(
        "  a steady lowest tone that is NOT on 50 or 60 is a motor: see `turn`. phones cut the low tones off, so silence here says nothing"
    )


def quiet_mean(sc, still, step):
    """the network's scores over time, the least disturbed moments counted most"""
    from ..names import PATCH, STEP

    w = [still[int(k * STEP / step) : int((k * STEP + PATCH) / step) + 1] for k in range(len(sc))]
    w = np.array([q.mean() if len(q) else 0 for q in w]) + 1e-3
    w = (w / w.max()) ** 6
    return (sc * w[:, None]).sum(0) / w.sum()


def faint(v, a, x, s, e):
    print(
        "law: what goes on all the time is what is left at the quietest moments of every pitch; whatever rises over that is taken down"
    )
    from ..names import RATE, best_names, scores

    y, f, C, still, step = M.underneath(x, SR)
    calm = float((still > 0.7).mean())
    level = 10 * math.log10(float(np.mean(y**2)) + 1e-12)
    full = 10 * math.log10(float(np.mean(x**2)) + 1e-12)
    print(
        f"background {level:.0f} dB, the whole {full:.0f} dB; it is undisturbed {calm * 100:.0f}% of the time"
    )
    if level < -80:
        return print("  practically silent: a gated or muted recording has no background to lift")
    tot = C[f > 40].sum()
    print(
        "  where it sits: "
        + ", ".join(
            f"{n} {10 * math.log10(C[(f >= lo) & (f < hi)].sum() / tot + 1e-9):.0f} dB"
            for n, lo, hi in (
                ("40-250 Hz", 40, 250),
                ("250-1000", 250, 1000),
                ("1-4 kHz", 1000, 4000),
                ("4-11 kHz", 4000, 11000),
            )
        )
    )
    P, _, g = M.stft(y, SR, 16384, 8192)
    U = M.upright(np.median(P, 0)[None], 40)[0] * 4.34
    ks = [
        k for k in range(4, len(U) - 4) if U[k] == U[k - 4 : k + 5].max() and U[k] > 9 and 40 < g[k] < 10000
    ]
    ks = sorted(sorted(ks, key=lambda k: -U[k])[:8])
    print("  steady tones in it: " + (", ".join(f"{g[k]:.0f} Hz (+{U[k]:.0f} dB)" for k in ks) or "none"))
    n = int(len(y) / SR * RATE)
    z = np.interp(np.arange(n) / RATE, np.arange(len(y)) / SR, M.smooth(y, 2))
    z = (z / (np.sqrt(np.mean(z**2)) + 1e-9) * 0.05).astype(np.float32)
    sc, _ = scores(z)
    if sc is not None:
        got = best_names(quiet_mean(sc, still, step), 6, 0.03)
        print(
            "  sounds most like: "
            + (", ".join(f"{n} {p:.2f}" for n, p in got) or "nothing the network knows")
            + ". a background seldom scores over 0.3: read it as a family"
        )
    # does the background itself change: a fan or a fridge switched on or off
    P, t, q = M.stft(x, SR, 2048, 1024)
    for name, lo, hi in (
        ("40-250 Hz", 40, 250),
        ("250-1000 Hz", 250, 1000),
        ("1-4 kHz", 1000, 4000),
        ("4-11 kHz", 4000, 11000),
    ):
        b = 10 * np.log10(P[:, (q >= lo) & (q < hi)].sum(1) + 1e-9)
        w = int(3 * SR / 1024)
        if len(b) < 2 * w + 4:
            continue
        r = np.array(
            [np.percentile(b[i : i + w], 25) - np.percentile(b[i - w : i], 25) for i in range(w, len(b) - w)]
        )
        i = int(np.abs(r).argmax())
        if abs(r[i]) >= 6:
            print(
                f"  {name}: the background itself goes {'up' if r[i] > 0 else 'down'} by {abs(r[i]):.0f} dB near {clock(t[i + w] + s)}: something is switched {'on' if r[i] > 0 else 'off'}, a long sound {'begins' if r[i] > 0 else 'ends'}, or the recording is cut"
            )
    Z, t, g = M.bright(x, SR, 50, 9000, 2048, max(1, len(x) // 700))
    Pf, _, q = M.stft(y, SR, 2048, max(1, len(x) // 700))
    L = np.log(np.stack([np.interp(g, q, p) for p in Pf]) + 1e-12)
    L -= M.smooth(np.median(L, 0), 96)
    im = chart(
        L,
        t + s,
        g,
        "the background alone, louder things taken out, raised: level lines = motors, hum, beeps",
        low=-1.5,
        high=2.5,
        h=340,
    )
    report_image(*save(im, v.outdir(a.out), f"faint_{s:.2f}-{e:.2f}.png"))


MODES = {
    "bounce": bounce,
    "fill": fill,
    "turn": turn,
    "pass": passing,
    "gap": gap,
    "room": room,
    "beat": beat,
    "hum": hum,
    "faint": faint,
}
