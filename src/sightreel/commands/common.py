"""Helpers shared by the commands."""

import math
import os

import numpy as np

from ..audio import HOPS_PER_SECOND, NFFT, SR, Sound, pitch
from ..util import clock, die, parse_time


def time_range(v, a):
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


def sound(v):
    if not v.audio:
        return None
    return Sound(v.path)


def info(v):
    a = v.audio
    print(
        f"{os.path.basename(v.path)}: {v.dur:.3f} s, {v.W}x{v.H}{' (rotated ' + str(v.rot) + ')' if v.rot else ''}, {v.fps:.3f} fps"
        f"{' VARIABLE' if v.vfr else ''}, {v.n} frames, {v.vs['codec_name']}{', HDR (tone-mapped here)' if v.hdr else ''}, {v.size / 1e6:.1f} MB"
    )
    print(f"audio: {a['codec_name']} {a['sample_rate']} Hz, {a['channels']} ch" if a else "audio: none")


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
    hits = [o for o in S.onsets if a <= o["t"] < b]
    non = [o for o in hits if not o["speech"] or (o["low"] > 0.55 and o["jump"] > 6)]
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
