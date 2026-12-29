"""drive: a robot filmed from the hand over a flat mat: what each move really was."""

import json
import math
import os
import re

import numpy as np

from ..util import die
from .common import report_image


def cmd_drive(v, a):
    try:
        import cv2
        import scipy  # noqa: F401
    except ImportError:
        die("drive needs two more packages: pip install 'sightreel[lab]'")
    from ..drive import body, moves, phone, show
    from ..drive.geometry import View

    if not os.path.exists(a.mat):
        die(f"no such picture of the mat: {a.mat}")
    plan = None
    if a.plan:
        try:
            plan = moves.read_plan(a.plan)
        except ValueError as e:
            die(
                f"--plan is the program's own moves in order, mm and degrees: '850 L90 -200 R45' (not clear: {e})"
            )
    cv2.setNumThreads(max(1, os.cpu_count() or 1))
    N, t, z, _, every = phone.load(v.path)
    keep = [
        i
        for i, x in enumerate(t)
        if (a.start is None or x >= float(a.start)) and (a.end is None or x < float(a.end))
    ]
    if len(keep) < 15:
        die("too short: drive needs at least a second of film")
    first, N, t = keep[0], [N[i] for i in keep], t[keep]
    pins = None
    if a.pin:
        pairs = [[float(x) for x in re.split(r"[,=]", p)] for p in a.pin.split()]
        if len(pairs) < 4 or any(len(p) != 4 for p in pairs):
            die("--pin takes four or more points: 'x,y=X,Y x,y=X,Y ...', film pixels = mm on the mat")
        q = np.array(pairs)
        pins = (int(np.argmin(abs(t - float(a.pin_at or t[0])))), q[:, :2] * z, q[:, 2:])
    im = cv2.imread(a.mat)
    size = (a.width, a.width * im.shape[0] / im.shape[1])
    try:
        M, _ = phone.place(N, a.mat, a.width, pins)
    except phone.NotFound as e:
        die(
            f"{e}. Find four points of the mat in one frame (`read --times T`), then --pin-at T --pin 'x,y=X,Y ...'"
        )
    placed = sum(m is not None for m in M)
    Q, f, k1, c, miss = phone.solve(M, (N[0].shape[1], N[0].shape[0]))
    V = View(phone.fill(Q), f, k1, c)
    try:
        P, lost, cen, rad = body.rough(N, V, size)
    except body.NothingMoves as e:
        die(f"{e}: is the robot in the picture, and is it the right mat?")
    P, B, cnt, bodymiss, obs = body.refine(N, V, P, cen, rad, lost)
    lost = [i for i in range(len(P)) if cnt[i] < 5]
    face, at = moves.axle(P)
    turned = at is not None
    X, H = moves.path(P, face, np.median(B[:, :2], 0) if at is None else at)
    twice = [
        moves.path(p, face, np.median(B[:, :2], 0) if at is None else at) for p in body.halves(V, P, obs)
    ]
    seen = moves.moves(X, H, t, twice)
    ahead = plan[0][1] > 0 if plan and plan[0][0] == "straight" else True
    lead = next((m for m in seen if m["kind"] != "turn"), None)
    if lead and (lead["mm"] > 0) != (ahead != bool(a.backwards)):
        H, twice = H + math.pi, [(x, y + math.pi) for x, y in twice]
        seen = moves.moves(X, H, t, twice)
    for m in seen:
        m["at"] = int(np.argmin(abs(t - (m["start"] + m["end"]) / 2)))
    print(
        f"the mat was found in {placed} of {len(M)} frames (it fits within {miss / z:.1f} px); the robot was followed in"
        f" {len(P) - len(lost)} of {len(P)}{f' within {bodymiss / z:.1f} px' if bodymiss == bodymiss else ''}"
    )
    if lost:
        print("not seen well, so check these moments:", spans(t[lost]))
    if not turned:
        print(
            "it never turned, so distances are for the middle of what is seen, not for the point between the wheels"
        )
    worst = (max((m["mm_pm"] for m in seen), default=0), max((m["deg_pm"] for m in seen), default=0))
    print(
        f"checked by itself: worked out twice more, each time from one half of the robot's points. Every move agrees within"
        f" {worst[0]:.1f} mm and {worst[1]:.1f}°. On drawn films with a known path it was within 0.3% and 0.4°"
    )
    pairs = moves.pair(plan, seen) if plan else [(None, j) for j in range(len(seen))]
    told = {}
    for i, j in pairs:
        want = (
            "" if i is None else ("%g mm" % plan[i][1] if plan[i][0] == "straight" else "%+g°" % plan[i][1])
        )
        if j is None:
            print(f"  --  {'':13}  asked for {want}: not seen")
            continue
        m = seen[j]
        told[j] = plan[i][1] if i is not None else None
        slid = (
            f"  slid {abs(m['side']):.0f} mm to the {'right' if m['side'] > 0 else 'left'}"
            if abs(m["side"]) >= 6 and m["kind"] != "curve"
            else ""
        )
        bent = (
            f"  drifted {abs(m['deg']):.1f}° {'left' if m['deg'] > 0 else 'right'}"
            if m["kind"] == "straight" and abs(m["deg"]) >= 1
            else ""
        )
        extra = "" if not plan else f"  asked for {want}" if i is not None else "  not in the plan"
        print(f"  {j + 1:2d}  {m['start']:6.2f}-{m['end']:6.2f}s  {moves.words(m):24}{extra}{bent}{slid}")
    rep = dict(moves=seen, lost=len(lost), frames=len(P))
    if plan:
        s = moves.settings(plan, seen, pairs, a.wheel, a.track)
        rep["settings"] = s
        if s["straight_ratio"]:
            print(f"straights came out at {100 * s['straight_ratio']:.1f}% of what was asked", end="")
            print(f", turns at {100 * s['turn_ratio']:.1f}%" if s["turn_ratio"] else "")
        if "wheel" in s:
            print(f"type in: wheel diameter {s['wheel']} (was {a.wheel:g})", end="")
            print(
                f", axle track {s['track']} (was {a.track:g}; only if turns are made by wheel angle, not by gyro)"
                if "track" in s
                else ""
            )
        for i, d, u in s["odd"]:
            print(
                f"move {next(j for q, j in pairs if q == i) + 1} is off by itself: {d:+g} {'mm' if u == 'mm' else '°'} against what the other moves suggest"
            )
    if a.against:
        other = json.load(open(a.against))
        prev = [("turn", m["deg"]) if m["kind"] == "turn" else ("straight", m["mm"]) for m in other["moves"]]
        print(f"against {os.path.basename(a.against)}:")
        same = True
        for i, j in moves.pair(prev, seen):
            if i is None or j is None:
                print(
                    f"  move {(j if i is None else i) + 1} is only in {'this' if i is None else 'the other'} run"
                )
                same = False
                continue
            k, w = prev[i]
            d = seen[j]["deg" if k == "turn" else "mm"] - w
            if abs(d) > (1.0 if k == "turn" else max(4, 0.015 * abs(w))):
                print(f"  move {j + 1}: {d:+.1f} {'°' if k == 'turn' else 'mm'}")
                same = False
        if same:
            print("  every move is the same, within 1.5% or 4 mm and 1°")
    if a.code:
        print("the same run as a program (Pybricks DriveBase, right is plus):")
        for m in seen:
            if m["kind"] == "turn":
                print(f"    robot.turn({-m['deg']:.0f})")
            elif m["kind"] == "curve" and abs(m["deg"]) > 3:
                print(f"    robot.curve({m['mm'] / math.radians(abs(m['deg'])):.0f}, {-m['deg']:.0f})")
            else:
                print(f"    robot.straight({m['mm']:.0f})")
    name = os.path.join(v.outdir(a.out), "drive")
    rep["path"] = [[round(float(q), 3) for q in (tt, *x, math.degrees(h))] for tt, x, h in zip(t, X, H)]
    json.dump(rep, open(name + ".json", "w"))
    other = np.array(json.load(open(a.against))["path"])[:, 1:3] if a.against else None
    show.still(name + ".png", a.mat, size, X, H, seen, other)
    report_image(name + ".png", 1500)
    print(f"NUMBERS {name}.json")
    if not a.no_film:
        run = dict(V=V, z=z, every=every, first=first, P=P, body=B, X=X, H=H, t=t, moves=seen)
        show.film(v.path, name + ".mp4", a.mat, size, run, told if plan else None)
        print(f"FILM {name}.mp4  (the run seen from straight above, beside your film)")


def spans(t):
    out = []
    for x in t:
        if out and x - out[-1][1] < 0.3:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{p:.1f}-{q:.1f}s" for p, q in out)
