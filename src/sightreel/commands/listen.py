"""audio, speech, sync: what is in the sound."""

import os

import numpy as np

from ..audio import lufs, speech_spans
from ..changes import events, scan, steps
from ..heard import closeups, heard
from ..scenes import CACHE, long_scan
from ..sheets import save
from ..speech import align_script, have, local_whisper_model, transcribe_sphinx, transcribe_whisper
from ..util import beside, clock, die
from .common import print_among, print_heard, print_sound, report_image, sound, time_range


def cmd_audio(v, a):
    s, e = time_range(v, a)
    d = v.outdir(a.out)
    seen = beside(lambda: scan(v)) if v.audio and v.n and v.dur <= 90 else None
    S = sound(v, s, e)
    if not S:
        return print("this video has no audio track")
    if a.lufs:
        print("integrated loudness %s LUFS, range %s LU, true peak %s dBFS (whole file)" % lufs(v.path))
    print_sound(S, s, min(e, S.dur))
    e = min(e, S.dur)
    ev = heard(S, s, e, a.most)
    print_heard(ev, S, s, e, a.most)
    if a.among:
        print_among(ev, S, a.among)
    if v.n and v.dur > 90:
        known = os.path.exists(os.path.join(v.outdir(), CACHE))
        cuts = [v.pts[int(i)] for i in long_scan(v)["cuts"]] if known or e - s > 0.5 * v.dur else []
    else:
        cuts = [v.pts[x["i"]] for x in events(v, *seen.result())[0] if x["kind"] == "cut"] if v.n else []
    report_image(*save(S.picture(s, e, marks=cuts), d, f"audio_{s:.2f}-{e:.2f}.png"))
    if a.close and ev:
        print("close-ups: one sound each, own time axis and brightness, the steady background taken out")
        report_image(*save(closeups(S, ev), d, f"close_{s:.2f}-{e:.2f}.png"))


def cmd_speech(v, a):
    if not v.audio:
        return print("this video has no audio track")
    s, e = time_range(v, a)
    if a.script:
        if not have("pocketsphinx"):
            die("--script needs PocketSphinx: install sightreel[speech]")
        txt = open(a.script).read() if os.path.exists(a.script) else a.script
        w, miss = align_script(v.path, txt, s, e)
        print(
            "placing words you gave, NOT hearing them: it will place wrong words too. check against the speech spans"
        )
        if miss:
            print("not in its dictionary, skipped: " + ", ".join(miss))
        if not w:
            return print("could not fit that text to the sound: the text and the audio probably differ")
        line = []
        for q in w:
            if line and (q[0] - line[-1][1] > 0.3 or len(line) >= 9):
                print(f"  {clock(line[0][0])}-{clock(line[-1][1])}  " + " ".join(z[2] for z in line))
                line = []
            line.append(q)
        print(f"  {clock(line[0][0])}-{clock(line[-1][1])}  " + " ".join(z[2] for z in line))
        return
    if (a.model or local_whisper_model()) and have("faster_whisper"):
        print("engine: Whisper")
        rows = transcribe_whisper(v.path, s, e, a.lang, a.model)
    elif have("pocketsphinx") and not a.model:
        print(
            "engine: PocketSphinx, English only, ROUGH: most words can be wrong over music. use it for when and roughly what; read burned-in captions for the real words"
        )
        sp = speech_spans(v.path)
        sp = [(p, q) for p, q in (sp if sp is not None else [(s, e)]) if q > s and p < e]
        rows = transcribe_sphinx(v.path, sp)
    else:
        die(
            "no speech engine. install sightreel[whisper] and add --model small, or install sightreel[speech] (rough)"
        )
    for p, q, t, ws in rows:
        print(
            f"  {clock(p)}-{clock(q)}  {t}"
            + ("   [" + " ".join(f"{x[1]}@{x[0]:.2f}" for x in ws) + "]" if a.words else "")
        )
    if not rows:
        print("  no speech found")


def cmd_sync(v, a):
    """does the sound land on the picture? offsets in ms"""
    s, e = time_range(v, a)
    if not v.audio:
        return print("this video has no audio track")
    listen = beside(lambda: sound(v, s, e))
    B, T = scan(v)
    S = listen.result()
    ev, g = events(v, B, T)
    st = [(t, w) for t, w in steps(v, B) if s <= t < e]
    vis = [x for x in ev if x["kind"] in ("cut", "flash", "local", "blip") and s <= v.pts[x["i"]] < e]
    vis = sorted(vis, key=lambda x: -x["score"])[: max(12, int((e - s) * 3))]
    hits = [o for o in S.onsets if s <= o["t"] < e]
    if len(st) < 4 or len(hits) < 4:
        print("too few sudden picture changes or hits here to measure an overall offset")
    else:
        # every pair votes for its offset, counted three ways; trust it only when two ways agree and it stands out
        tv, wv = np.array(st).T
        ta = np.array([o["t"] for o in hits])
        lags = np.arange(-0.5, 0.5001, 0.005)
        wa = np.array(
            [
                max(
                    0.5,
                    (o["s"] + 0.6 * max(0, o["jump"]))
                    * (0.4 if o["kind"].startswith("tone") else 1)
                    * (1.5 if o["low"] > 0.55 else 1),
                )
                for o in hits
            ]
        )
        K = np.exp(-0.5 * ((ta[None] - tv[:, None])[..., None] - lags) ** 2 / 0.022**2)
        got = []
        for pw, pc in ((0.5, 90), (1, 98), (1.5, 98)):
            W = (
                np.minimum(wv, np.percentile(wv, pc))[:, None] * np.minimum(wa, np.percentile(wa, pc))[None]
            ) ** pw
            c = (W[..., None] * K).sum((0, 1)) / (1 + 0.5 * (lags / 0.2) ** 2)
            k = c.argmax()
            got.append((lags[k] * 1000, c[k] / (c[np.abs(lags - lags[k]) > 0.07].max() + 1e-9)))
        near = max(
            ([q for q in got if abs(q[0] - p[0]) <= 40] for p in got),
            key=lambda z: (len(z), sum(q[1] for q in z)),
        )
        ms, q = float(np.mean([z[0] for z in near])), max(z[1] for z in near)
        big = [x for x in vis if abs(ta - v.pts[x["i"]]).min() < 0.5][:14]
        agree = np.mean([np.abs(ta - v.pts[x["i"]] - ms / 1000).min() < 0.045 for x in big]) if big else 0
        zero = np.mean([np.abs(ta - v.pts[x["i"]]).min() < 0.045 for x in big]) if big else 0
        good = (
            len(near) >= 2
            and q > 1.35
            and agree >= 0.3
            and (abs(ms) < 60 or abs(ms) <= 300 and agree > zero + 0.1)
        )
        print(
            "overall fit: "
            + (
                f"sound {abs(ms):.0f} ms {'after' if ms > 0 else 'before'} the picture ({'clear' if len(near) == 3 and q > 1.5 else 'fair'}; this offset scores {q:.1f}x the next best, {agree * 100:.0f}% of the big changes have a hit there, {zero * 100:.0f}% have one at 0 ms)"
                if good
                else f"no single offset stands out, go by the pairs (best guess {ms:+.0f} ms, but only {agree * 100:.0f}% of the big changes fit it, {zero * 100:.0f}% fit 0 ms{'; offsets this big are usually chance' if abs(ms) > 300 else ''})"
            )
        )
        if good and agree >= 0.6:
            odd = [x for x in vis[:18] if np.abs(ta - v.pts[x["i"]] - ms / 1000).min() > 0.07]
            if odd:
                print(
                    "breaks the pattern, a picture change whose hit is missing or elsewhere: "
                    + ", ".join(
                        f"{clock(v.pts[x['i']])} {x['kind']}" for x in sorted(odd, key=lambda x: x["i"])
                    )
                )
    # voice starts after a quiet moment, against the picture change nearest to them (captions, cuts)
    al = np.array([t for t, _ in st])
    vo = [
        p + 0.04
        for k, (p, q) in enumerate(S.speech or [])
        if s < p < e and (k == 0 or p - S.speech[k - 1][1] > 0.12) and p > 0.1
    ]
    pr = [(p, float(al[np.abs(al - p).argmin()])) for p in vo if len(al) and np.abs(al - p).min() < 0.3]
    if pr:
        dv = np.array([p - q for p, q in pr]) * 1000
        print(
            "voice starts against the nearest picture change: "
            + ", ".join(f"{clock(p)} {z:+.0f}" for (p, _), z in zip(pr, dv))
            + f" ms. middle {np.median(dv):+.0f} ms"
            + (
                ", and they agree: read it as the offset"
                if len(dv) >= 3 and np.median(np.abs(dv - np.median(dv))) < 25
                else ""
            )
        )
    print("biggest picture changes and the nearest hit (+ = sound comes later):")
    for x in sorted(vis[: a.top], key=lambda x: x["i"]):
        t = v.pts[x["i"]]
        o = min(hits, key=lambda o: abs(o["t"] - t), default=None)
        far = o is None or abs(o["t"] - t) > 0.5
        print(
            f"  {clock(t):>8} {x['kind']:<6} "
            + (
                "no hit within 500 ms"
                if far
                else f"{(o['t'] - t) * 1000:+5.0f} ms  {o['kind']}{' (speech)' if o['speech'] else ''}"
            )
            + (f"   x,y,w,h={','.join(map(str, x['box']))}" if x["box"] else "")
        )
    print("loudest hits and the nearest picture change:")
    for o in sorted(
        sorted(
            [o for o in hits if not o["speech"] or o["low"] > 0.55], key=lambda o: -(o["s"] + 0.3 * o["jump"])
        )[: a.top],
        key=lambda o: o["t"],
    ):
        x = min(ev, key=lambda x: abs(v.pts[x["i"]] - o["t"]), default=None)
        dd = (o["t"] - v.pts[x["i"]]) * 1000 if x else 9e9
        print(
            f"  {clock(o['t']):>8} {o['kind']:<18} "
            + (
                f"{dd:+5.0f} ms from {x['kind']} at {clock(v.pts[x['i']])}"
                if abs(dd) < 500
                else "nothing sudden in the picture within 500 ms"
            )
        )
    print(f"limits: hits are timed to about 12 ms, pictures to one frame ({v.dt * 1000:.0f} ms)")
