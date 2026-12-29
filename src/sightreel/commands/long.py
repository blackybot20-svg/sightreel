"""index: a long video on a few sheets, to look things up in."""

import contextlib
import io
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..audio import load, speech_spans
from ..names import PATCH, STEP, named, scores
from ..scenes import CACHE, Progress, index, long_scan, same_places
from ..sheets import layout, places, save, sheet
from ..util import die
from .common import info, report_image
from .look import when


def long_sound(v):
    """(name scores, labels, speech spans) of the whole track, cached"""
    if not v.audio:
        return None, [], []
    f = os.path.join(v.outdir(), "heard1.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["sc"], [str(x) for x in z["labels"]], z["speech"].tolist()
    x = load(v.path, 16000)
    parts, labels = [], []
    n = int(240 * 16000 / (STEP * 16000)) * int(STEP * 16000)  # four minutes at a time
    say = Progress("listening", len(x))
    for a in range(0, max(1, len(x)), n):
        sc, labels = scores(x[a : a + n + int((PATCH - STEP) * 16000)])
        if sc is None:
            return None, [], speech_spans(v.path) or []
        parts.append(sc[: -(-min(n, len(x) - a) // int(STEP * 16000))])
        say(a + n)
    sc = np.concatenate(parts).astype(np.float16)
    sp = speech_spans(v.path) or []
    np.savez(f, sc=sc, labels=np.array(labels), speech=np.array(sp, float).reshape(-1, 2))
    return sc, labels, sp


def span(a, b):
    return f"{a:.1f}-{b:.1f}"


def find_sound(v, word):
    """every stretch in which a sound whose name holds the word is at least possible, scene by scene"""
    sc, labels, _ = long_sound(v)
    k = [i for i, n in enumerate(labels) if word.lower() in n.lower()]
    if not k:
        die(f"the network knows no sound called {word!r}")
    print("sounds: " + ", ".join(labels[i] for i in k[:12]))
    st = [0.0] + [float(v.pts[c]) for c in long_scan(v)["cuts"]] + [v.dur]
    top = sc[:, k].max(1).astype(np.float32)
    rows = []
    for n in range(len(st) - 1):
        p, q = int(np.ceil(st[n] / STEP)), max(int(np.ceil(st[n] / STEP)) + 1, int(st[n + 1] / STEP))
        part = top[p:q]
        if len(part) and part.max() >= 0.05:
            on = np.flatnonzero(part >= max(0.05, 0.4 * part.max()))
            t = [st[n]] if not len(on) else [(p + i) * STEP + PATCH / 2 for i in on]
            rows.append((float(part.max()), n + 1, t))
    for s, n, t in sorted(rows, reverse=True)[:25]:
        print(
            f"  {s:.2f}  scene {n}: around "
            + ", ".join(f"{x:.1f}" for x in t[:8])
            + (" ..." if len(t) > 8 else "")
        )
    print("a weak score can still be the sound, under others or far away. look at the picture there")


def cmd_index(v, a):
    """scenes, things there only for a moment, sounds and places that come back: read once, look things up later"""
    if a.find:
        return find_sound(v, a.find)
    d = v.outdir(a.out)
    keep = os.path.join(d, f"index-{CACHE[4:-4]}_{a.most}_{a.size or 0}_{a.brief}_{a.min:g}.txt")
    if not os.path.exists(keep):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            make_index(v, a, d)
        with open(keep, "w", encoding="utf-8") as f:
            f.write(out.getvalue())
    with open(keep, encoding="utf-8") as f:
        print(f.read() + f"this text is kept in {keep}")


def make_index(v, a, d):
    info(v)
    with ThreadPoolExecutor(1) as side:  # listen while the picture is read
        ears = side.submit(long_sound, v)
        z, got, starts = index(v, a.most)
        sc, labels, speech = ears.result()
    st = [float(v.pts[i]) for i in starts] + [v.dur]
    many = len(starts)
    at = lambda t: int(np.searchsorted(st, t + 1e-3, "right"))
    brief, per = [], {}
    for x in z["brief"].tolist():  # strongest first, but one restless scene must not push out the others
        n = at(v.pts[int(x[0])])
        per[n] = per.get(n, 0) + 1
        if x[2] >= a.min and per[n] <= 3 and len(brief) < a.brief:
            brief.append(x)
    heard = []  # (scene, names, score, spans)
    if sc is not None:
        for n in range(many):
            same = {}  # names that peak together are one sound
            for name, p, sp in named(sc.astype(np.float32), labels, st[n], st[n + 1], 10, 0.3):
                sp = [x for x in sp if x[1] - x[0] > 0.3]  # less is the edge of the scene next door
                if not sp:
                    continue
                k = round(sp[0][0] / 2)
                near = next((q for q in (k - 1, k, k + 1) if q in same), None)
                if near is None:
                    same[k] = [[name], p, sp]
                elif len(same[near][0]) < 2:
                    same[near][0].append(name)
            heard += [(n + 1, "/".join(q[0]), q[1], q[2]) for q in same.values()]
    print(f"{many} scenes. times in seconds; pictures: how many tiles below show the scene")
    print(
        "scene  start-end | pictures | speech | sounds like (a network's guess, sureness of 1; `--find dog` lists more)"
    )
    for n in range(many):
        p, q = st[n], st[n + 1]
        pics = sum(g[3] == n + 1 for g in got)
        talk = sum(max(0, min(q, y) - max(p, x)) for x, y in speech)
        s = "; ".join(
            f"{h[1]} {h[2]:.2f} at {span(*h[3][0])}" for h in heard if h[0] == n + 1 and h[2] >= 0.4
        )
        s = "; ".join(s.split("; ")[:3])
        print(
            f"{n + 1:>4}  {span(p, q)} | {pics}"
            + (f" | speech {talk:.0f} s" if talk >= 0.5 else "")
            + (f" | {s}" if s else "")
        )
    k = np.searchsorted(z["ids"], [g[0] for g in got]).clip(0, len(z["T"]) - 1)
    twins = same_places(z["T"][k], [g[3] for g in got])
    apart = [t for t in twins if t[2] - t[1] > 1][:12]
    if apart:
        print(
            "scenes that may show the same place (likeness of 1; over 0.7 is likely, the rest are leads: compare the pictures): "
            + "; ".join(f"{p} and {q} {s:.2f}" for s, p, q in apart)
        )
    close = sorted({(p, q) for s, p, q in twins if q == p + 1 and s > 0.7})
    if close:
        print("neighbours that may be one scene: " + "; ".join(f"{p} and {q}" for p, q in close))
    size = a.size or 300
    c, r, tw, th, _ = layout(len(got), v.W, v.H, a.budget, size)
    pics = dict(v.grab([g[0] for g in got], tw, th))
    print("pictures, [scene] time:")
    for k in range(0, len(got), c * r):
        part = got[k : k + c * r]
        im = sheet([(f"[{g[3]}] " + when(v.pts[g[0]]), pics[g[0]], None) for g in part], c, tw, th)
        name = "index.png" if len(got) <= c * r else f"index_{k // (c * r) + 1}.png"
        report_image(*save(im, d, name, places([g[0] for g in part], c, tw, th, None, (v.W, v.H))))
    if len(brief):
        show_brief(v, z, brief, at, d, len(z["brief"]))
    print(
        "next: --scene 12 or --scene 12-14 with stills, read, audio and the other commands looks at those scenes only"
    )


def show_brief(v, z, brief, at, d, found):
    """patches there for under two seconds, each with what is around it"""
    gh, gw = z["T"].shape[1:3]
    brief = sorted(brief)
    print(
        "there for a moment, then gone (captions, pop-ups, wrong frames, but also quick hands and lights)."
        f" {len(brief)} of {found}, at most 3 a scene; --brief shows more:"
    )
    tiles, src = [], []
    c, r, tw, th, _ = layout(len(brief), v.W, v.H, 2600, 260)
    for n, (i, j, score, x, y, w, h) in enumerate(brief):
        i, j = int(i), int(j)
        x, y, w, h = x / gw * v.W, y / gh * v.H, w / gw * v.W, h / gh * v.H
        k = min(
            1.0, max(0.3, 1.5 * w / v.W, 1.5 * h / v.H)
        )  # the patch and its surroundings, in the video's shape
        W, H = v.W * k, v.H * k
        X, Y = np.clip(x + w / 2 - W / 2, 0, v.W - W), np.clip(y + h / 2 - H / 2, 0, v.H - H)
        crop = (int(X), int(Y), int(W), int(H))
        m = (i + j) // 2
        tiles.append((f"{n + 1}: {when(v.pts[m])}", v.grab([m], tw, th, crop)[0][1], None))
        src.append(dict(frame=m, source=list(crop)))
        whole = w * h > 0.6 * v.W * v.H
        print(
            f"  {n + 1}: {v.pts[i]:.1f}-{v.pts[min(v.n - 1, j + 1)]:.1f} scene {at(v.pts[i])}, "
            + ("the whole picture" if whole else f"x,y,w,h={int(x)},{int(y)},{int(w)},{int(h)}")
            + f", {score:.2f}"
        )
    per = c * r
    for k in range(0, len(tiles), per):
        pl = places([s["frame"] for s in src[k : k + per]], c, tw, th, None, (v.W, v.H))
        for p, s in zip(pl, src[k : k + per]):
            p["source"] = s["source"]
        name = "brief.png" if len(tiles) <= per else f"brief_{k // per + 1}.png"
        report_image(*save(sheet(tiles[k : k + per], c, tw, th), d, name, pl))
