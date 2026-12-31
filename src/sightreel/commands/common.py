"""Helpers shared by the commands."""

import math
import os

import numpy as np

from ..audio import HOPS_PER_SECOND, NFFT, SR, Sound, pitch
from ..changes import stalls
from ..heard import alike, rhythm
from ..names import best_names, fits, known
from ..screen import outside, recording, short_stall
from ..sound_words import match
from ..util import clock, die, parse_time


def time_range(v, a):
    if getattr(a, "scene", None):
        from ..scenes import scene_span

        try:
            return scene_span(v, a.scene)
        except ValueError as e:
            die(f"--scene is a scene number of `index`, 12 or 12-14 ({e})")
    s = parse_time(a.start) if a.start is not None else 0.0
    e = parse_time(a.end) if a.end is not None else v.dur
    if s >= v.dur:
        die(f"--start {clock(s)} is past the end ({clock(v.dur)})")
    e = min(e, v.dur)
    if e <= s:
        die("--end must be after --start")
    return s, e


def report_image(p, tok):
    print(f"IMAGE {p}  (~{tok} tokens)")


def sound(v, a=None, b=None):
    """the whole track, or in a long file the stretch from a to b and a little around it"""
    if not v.audio:
        return None
    if a is None or v.dur < 120 or b - a > 0.5 * v.dur or v.dur > 1e8:
        if not hasattr(v, "sound"):
            v.sound = Sound(v.path)
        return v.sound
    return Sound(v.path, (max(0.0, a - 3), min(v.dur, b + 3), v.dur))


def info(v):
    a = v.audio
    if not v.n:
        print(f"{os.path.basename(v.path)}: {v.dur:.3f} s, sound only, {v.size / 1e6:.1f} MB")
        return print(f"audio: {a['codec_name']} {a['sample_rate']} Hz, {a['channels']} ch")
    print(
        f"{os.path.basename(v.path)}: {v.dur:.3f} s, {v.W}x{v.H}{' (rotated ' + str(v.rot) + ')' if v.rot else ''}, {v.fps:.3f} fps"
        f"{' VARIABLE' if v.vfr else ''}, {v.n} frames, {v.vs['codec_name']}{', HDR (tone-mapped here)' if v.hdr else ''}, {v.size / 1e6:.1f} MB"
    )
    if v.sar:
        x, y = map(int, v.sar.split(":"))
        print(
            f"pixels are {v.sar}, not square: a player shows this {round(v.W * x / y)}x{v.H}, pictures here keep {v.W}x{v.H}"
        )
    print(f"audio: {a['codec_name']} {a['sample_rate']} Hz, {a['channels']} ch" if a else "audio: none")


def print_recording(v):
    """says when the file is a screen recording, and where on the screen the video is. gives that on"""
    r = recording(v)
    if not r:
        return None
    print(f"most likely a screen recording: {', '.join(r['why'])}")
    rate = f", which shows about {r['rate']:.3g} new pictures a second" if r["rate"] else ""
    if r["box"]:
        print(
            f"  the video inside it{rate}: add --crop {','.join(map(str, r['box']))} to read, stills, edges, motion and "
            "timeline"
            + (
                ""
                if r["firm"]
                else ". its edges are not clear, so look at one full frame before you use the box"
            )
        )
    else:
        print(f"  no still frame round the video found, so no --crop{rate}")
    print(
        "  repeated or dropped frames, a sound a little late and player buttons come from the recording. they are no "
        "faults of the video. the first and last second may show the recorder itself: --start and --end leave them out"
    )
    return r


def find_stalls(v, rec, B, g, ev, s, e):
    """(stalls that start between s and e, how many more there are that a recorder makes by itself). in a recording of a
    screen only the video in it counts, not the clock and the progress bar beside it"""
    every = 1.0
    if rec and rec["rate"]:
        every = max(1.0, (v.n - 1) / (v.pts[-1] - v.pts[0]) / rec["rate"])
    if rec and rec["box"]:
        x, y, w, h = rec["box"]
        sx, sy = v.W / B.shape[2], v.H / B.shape[1]
        B = B[:, math.ceil(y / sy) : max(1, int((y + h) / sy)), math.ceil(x / sx) : max(1, int((x + w) / sx))]
        if not B.size:
            return [], 0
    found = [x for x in stalls(v, B, g, ev, every) if s <= v.pts[x[0]] < e]
    keep = [x for x in found if not (rec and short_stall(v, rec, x))]
    return keep, len(found) - len(keep)


MAYBE = " (a recorder or a loading player can do this too)"
BESIDE = " (beside the video: the player's or the system's own)"


def beside(rec, box):
    return BESIDE if outside(rec, box) else ""


def describe_event(v, e):
    t, u = v.pts[e["i"]], v.pts[min(e["j"], v.n - 1)]
    when = clock(t) if e["j"] == e["i"] else f"{clock(t)}-{clock(u)}"
    box = " at x,y,w,h=" + ",".join(map(str, e["box"])) if e["box"] else ""
    return f"  {when:>15}  f{e['i']:<5} {e['kind']:<6}{box}  {e['note']}"


def pick_events(ev, a, b, v, top):
    ins = [e for e in ev if v.pts[e["j"]] >= a and v.pts[e["i"]] < b]
    big = [e for e in ins if e["kind"] not in ("local", "blip")]
    loc = sorted([e for e in ins if e["kind"] in ("local", "blip")], key=lambda e: -e["score"])
    keep = sorted(big + loc[:top], key=lambda e: e["i"])
    return keep, len(loc) - min(top, len(loc))


def curve(d, box, y, col, top=None):
    x0, y0, x1, y1 = box
    m = top or max(float(y.max()), 1e-6)
    n = len(y)
    w = x1 - x0
    for k in range(w):
        s = int(k * n / w)
        u = y[s : max(s + 1, int((k + 1) * n / w))].max()
        d.line((x0 + k, y1, x0 + k, y1 - min(1, u / m) * (y1 - y0)), fill=col)


def scan_size(v, crop, long):
    w, h = crop[2:] if crop else (v.W, v.H)
    s = min(1.0 if not crop else 3.0, long / max(w, h))
    return max(16, int(w * s)), max(16, int(h * s)), w / max(16, int(w * s))


def print_sound(S, a, b, brief=False):
    sil, thr = S.silences(a, b)
    db = S.db[int(a * HOPS_PER_SECOND) : max(int(a * HOPS_PER_SECOND) + 1, int(b * HOPS_PER_SECOND))]
    sp = [(max(a, p), min(b, q)) for p, q in S.speech or [] if q > a and p < b]
    print(
        f"sound: loudest {db.max():.0f} dB at {clock(a + db.argmax() / HOPS_PER_SECOND)}, average {10 * np.log10(np.mean(10 ** (db / 10))):.0f} dB"
        + (
            f"; quiet (under {thr:.0f} dB): " + ", ".join(f"{clock(p)}-{clock(q)}" for p, q in sil[:10])
            if sil
            else "; no silence"
        )
    )
    if S.speech is None:
        print("speech spans: need onnxruntime (pip install onnxruntime)")
    else:
        print(
            f"speech: {len(sp)} spans, {sum(q - p for p, q in sp):.1f} s"
            + (": " + ", ".join(f"{clock(p)}-{clock(q)}" for p, q in sp[:30]) if sp else "")
        )
    got = S.like(a, b, 6 if brief else 14, 0.45 if brief else 0.3)
    if got is not None:
        if got:
            print(
                "sounds like (a network's guess, sureness of 1; check it against the picture): "
                + "; ".join(
                    f"{n} {p:.2f} at "
                    + ", ".join(f"{clock(x)}-{clock(y)}" for x, y in sp[:4])
                    + (f" and {len(sp) - 4} more" if len(sp) > 4 else "")
                    for n, p, sp in got
                )
            )
        else:
            print("sounds like: nothing the network knows stands out")
    hits = [o for o in S.onsets if a <= o["t"] < b]
    non = [o for o in hits if o["jump"] >= 3 and not o["speech"] or (o["low"] > 0.55 and o["jump"] > 6)]
    n = 10 if brief else 40
    big = sorted(sorted(non, key=lambda o: -(o["s"] + o["jump"] * 0.3))[:n], key=lambda o: o["t"])
    if big:
        print(
            f"hits outside speech, strongest {len(big)} of {len(non)}: "
            + "; ".join(
                f"{clock(o['t'])} {o['kind']}{' (' + str(round(o['hz'])) + ' Hz)' if o['kind'].startswith('tone') else ''}{' under speech' if o['speech'] else ''} {o['jump']:+.0f}dB"
                for o in big
            )
        )
    tp = S.tempo(a, b)
    if tp and tp[1] > 0.22:
        print(
            f"steady pulse: {tp[0]:.1f} per minute ({60 / tp[0]:.3f} s apart), strength {tp[1]:.2f} of 1. it may be half or double the musical tempo"
        )
    reg = [o["t"] for o in hits if not o["speech"]]
    gp = np.diff(reg)
    if len(gp) >= 8 and np.percentile(gp, 90) < 1.5 * np.percentile(gp, 10):
        c = max(3, len(gp) // 4)
        f0, f1 = gp[:c].mean(), gp[-c:].mean()
        print(
            f"evenly spaced hits: {60 / f0:.0f} per minute at the start, {60 / f1:.0f} at the end"
            + (" (speeds up)" if f1 < 0.97 * f0 else " (slows down)" if f1 > 1.03 * f0 else " (steady)")
        )
    if brief:
        return
    if sp:
        print("voice, per span: pitch (middle, low-high), end movement, loudness, brightness")
        for p, q in sp[:40]:
            f = pitch(S.x, [(p, q)])
            f = f[~np.isnan(f)]
            i, j = int(p * HOPS_PER_SECOND), max(int(p * HOPS_PER_SECOND) + 1, int(q * HOPS_PER_SECOND))
            if len(f) < 8:
                print(f"  {clock(p)}-{clock(q)}: no clear pitch")
                continue
            m = np.median(f)
            tail, mid = (
                np.median(f[-max(4, len(f) // 6) :]),
                np.median(f[len(f) // 3 : -max(4, len(f) // 6)] if len(f) > 12 else f),
            )
            mv = 12 * math.log2(tail / mid)
            pw = (S.S[i:j] ** 2).mean(0)
            fq = np.fft.rfftfreq(NFFT, 1 / SR)
            br = (pw * fq).sum() / pw.sum()
            print(
                f"  {clock(p)}-{clock(q)}: {m:.0f} Hz ({np.percentile(f, 5):.0f}-{np.percentile(f, 95):.0f}), {'rises' if mv > 1.5 else 'falls' if mv < -1.5 else 'level'} at the end, {10 * np.log10(np.mean(10 ** (S.db[i:j] / 10))):.0f} dB, {br:.0f} Hz"
            )
    # holes and pops
    x = S.x[int(a * SR) : int(b * SR)]
    z = np.abs(x) < 1e-5
    hol = []
    e = np.flatnonzero(np.diff(np.concatenate([[0], z.view(np.int8), [0]])))
    for p, q in zip(e[::2], e[1::2]):
        if 0.008 < (q - p) / SR < 5 and p > 0 and q < len(x):
            hol.append(f"{clock(a + p / SR)} for {(q - p) / SR * 1000:.0f} ms")
    if hol:
        print("complete digital silence: " + ", ".join(hol[:12]))
    cl = int((np.abs(x) > 0.995).sum())
    if cl > 20:
        print(f"clipping: {cl} samples at full scale")


def print_heard(ev, S, a, b, most):
    """one line per sound: when, how loud, how it is built, what it resembles"""
    if not ev:
        return print("no single sound stands out from the background here")
    print(
        "sounds one by one, each louder than what is around it. 'names' are guesses, best fit first, each with the network's sureness of 1; under 0.3 trust only the family. energy = share under 250 Hz / 250-1000 / 1000-4000 / above:"
    )
    top = {o["n"]: best_names(o["scores"]) if o["scores"] is not None else [] for o in ev}
    alone = lambda o: o["hits"] < 2 and o["stop"] - o["start"] < 0.6
    twin = lambda o, q: (
        alone(o)
        and alone(q)
        and abs(o["db"] - q["db"]) < 8
        and {n for n, _ in top[o["n"]][:2]} & {n for n, _ in top[q["n"]][:2]}
    )
    first, again = {}, {}
    for o, q in zip(ev, ev[1:]):  # a row of the same sound over and over takes one line
        if twin(o, q):
            first[q["n"]] = first.get(o["n"], o["n"])
            again.setdefault(first[q["n"]], []).append(q)
    shut = {q["n"] for r in again.values() if len(r) > 2 for q in r}
    for o in ev:
        if o["n"] in shut:
            continue
        low, lomid, himid, high = o["bands"]
        n, dur = o["hits"], o["stop"] - o["start"]
        how = f"{dur:.2f} s" if dur >= 0.1 else f"{dur * 1000:.0f} ms"
        if n >= 2:
            how += f", {n} hits" + (f", even, {1 / o['gap']:.1f} a second" if o["even"] else "")
        tone = ""
        if o["voiced"] > 0.4 and o["pitch"]:
            tone = f", pitch {o['pitch']:.0f} Hz" + (
                f" sliding over {o['glide']:.0f} semitones" if o["glide"] > 3 else ""
            )
        elif o["tonal"] > 0.45 and o["peaks"]:
            tone = ", rings at " + "+".join(f"{f:.0f}" for f, _ in o["peaks"][:3]) + " Hz"
        if len(o["lines"]) >= 2:
            tone += ", level lines at " + "+".join(f"{f:.0f}" for f in o["lines"][:6]) + " Hz"
        if o["speech"] > 0.4:
            tone += ", speech"
        names = top[o["n"]]
        print(
            f"  #{o['n']} {clock(o['start'])}-{clock(o['stop'])} ({how}) {o['db']:.0f} dB, {o['up']:.0f} over the background | {o['family']} | "
            f"energy {low * 100:.0f}/{lomid * 100:.0f}/{himid * 100:.0f}/{high * 100:.0f}%{tone} | "
            + ("names: " + ", ".join(f"{q} {p:.2f}" for q, p in names) if names else "no name fits")
        )
        if o["parts"] and len(o["parts"]) > 1:
            print(
                "      it changes: "
                + "; ".join(
                    f"{clock(p)}-{clock(q)} "
                    + (", ".join(f"{m} {z:.2f}" for m, z in best_names(v, 3)) or "nothing clear")
                    for p, q, v in o["parts"]
                )
            )
        if len(again.get(o["n"], [])) > 2:
            r = again[o["n"]]
            print(
                f"      the same again (#{r[0]['n']}-#{r[-1]['n']}): "
                + ", ".join(f"{clock(q['start'])} {q['db']:.0f} dB" for q in r)
            )
    if len(ev) >= most - 2:
        print(f"these are the {most} strongest; for more give a shorter --start/--end or a higher --most")
    for t in alike(S, a, b)[:6]:
        print(
            f"{len(t)} hits that sound alike: "
            + ", ".join(clock(x) for x in t[:30])
            + (" ..." if len(t) > 30 else "")
            + f". {rhythm(t)}"
        )


def print_among(ev, S, text):
    """which of the given options fits each sound, and where each option fits best"""
    if not ev or ev[0]["parts"] is None:
        return print(
            "--among needs onnxruntime" if ev else "no sound stands out here, so nothing to choose from"
        )
    labels = known()
    opts = [o.strip() for o in text.split(";" if ";" in text else ",") if o.strip()]
    sets = {o: match(o, labels) for o in opts}
    for o, ix in sets.items():
        print(
            f"option {o.split('=')[0]!r} = "
            + (
                ", ".join(labels[i] for i in ix[:12]) + (" ..." if len(ix) > 12 else "")
                if ix
                else "NO name of the network fits. say which with option=Name+Name"
            )
        )
    use = [o for o in opts if sets[o]]
    if not use:
        return
    rows = [(e, p, q, v) for e in ev for p, q, v in e["parts"]]
    F = np.array([[fits(v, sets[o]) for o in use] for _, _, _, v in rows])
    print("best options for each sound (fit: 0 = none, 1 = as sure as the network gets on everyday sounds):")
    dull = []
    for (e, p, q, v), f in zip(rows, F):
        k = np.argsort(-f)[:3]
        if f[k[0]] < 0.25:
            dull.append(f"#{e['n']} at {clock(p)}")
            continue
        ahead = len(k) < 2 or f[k[0]] > 2 * f[k[1]]
        lead = "unsure"
        if ahead and f[k[0]] > 0.6:  # ahead of the others says little when the network barely knows the sound
            lead = "clear" if v[sets[use[k[0]]]].max() >= 0.3 else "ahead of the others, but a weak guess"
        print(
            f"  #{e['n']} {clock(p)}-{clock(q)} {e['db']:.0f} dB: "
            + ", ".join(f"{use[i].split('=')[0]} {f[i]:.2f}" for i in k if f[i] > 0.1 or i == k[0])
            + f" ({lead})"
        )
    if dull:
        print("  no option fits: " + ", ".join(dull))
    print("where each option fits best:")
    for i in np.argsort(-F.max(0)):
        k = np.argsort(-F[:, i])[:3]
        print(
            f"  {use[i].split('=')[0]}: "
            + ", ".join(
                f"#{rows[q][0]['n']} at {clock(rows[q][1])} ({F[q, i]:.2f})" for q in k if F[q, i] > 0.1
            )
            if F[:, i].max() > 0.1
            else f"  {use[i].split('=')[0]}: nowhere"
        )
