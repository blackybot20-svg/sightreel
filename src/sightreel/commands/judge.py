"""check, ask, doctor: is something broken, a second opinion, what is installed."""

import os
import re
import shutil
import subprocess
import sys

from ..changes import events, scan, stall_text
from ..faults import faults, name_change
from ..screen import outside
from ..second_reader import ask, config_path
from ..sound_faults import sound_faults
from ..speech import have
from ..util import beside, clock
from .common import MAYBE, describe_event, find_stalls, info, print_recording, sound, time_range

MOVEMENT = (
    "NOT looked at: whether people and things move right (throws, hits, steps, hands, things passing through each other)."
    " In an animation, a game clip or a generated video that is where most mistakes are: run review, and don't say"
    ' "nothing wrong" before you have gone through its sheets'
)


def cmd_check(v, a):
    """leads on faults in picture and sound, strongest first"""
    info(v)
    leads(v, a)
    print(MOVEMENT)


def leads(v, a):
    """what is technically odd in picture and sound"""
    s, e = time_range(v, a)
    rec = print_recording(v)
    listen = beside(lambda: (S := sound(v)) and (S, sound_faults(S)))  # while the picture is read
    B, T = scan(v)
    ev, g = events(v, B, T)
    print(
        "leads, not verdicts. normal edits, captions and effects also show up here: look at each one with read, timeline or audio"
    )
    F = [x for x in faults(v, B, T, ev) if s <= x["t"] < e]
    lost = [x for x in F if rec and (x.get("times", 9) < 4.5 or x["what"].startswith("motion stutters"))]
    aside = [x for x in F if x not in lost and outside(rec, x["box"])]
    F = [x for x in F if x not in lost and x not in aside]
    fz, own = find_stalls(v, rec, B, g, ev, s, e)
    fz = [x for x in fz if x[2] > 1.9 or x[3] > 0.6 and x[1] - x[0] >= 4]
    print("picture:" + ("" if F or fz else " nothing stands out"))
    if own or lost or aside:
        print(
            f"  left out as the recording's own: {own} short stalls, {len(lost)} leads on lost or repeated frames, "
            f"{len(aside)} beside the video"
        )
    for x in sorted(fz, key=lambda x: -x[2] * x[3])[:8]:
        print("  stall " + stall_text(v, x) + (MAYBE if rec else ""))
    for x in [x for x in ev if x["kind"] in ("flash", "cut", "black") and s <= v.pts[x["i"]] < e][:20]:
        print(describe_event(v, x))
    for x in F[:3] + [x for x in F[3 : a.top] if x["what"].startswith("uneven")][:2]:
        if x["what"].startswith(("there", "uneven")):
            nm = name_change(v, x["i"])
            x["what"] += f" [{nm}]" if nm else ""
    for x in F[: a.top]:
        print(
            f"  {clock(x['t']):>8} f{x['i']:<5} [{x['s']:.0f}] {x['what']}"
            + (f" at x,y,w,h={','.join(map(str, x['box']))}" if x["box"] else "")
            + (f" (+{x['like']} more of this kind)" if x.get("like") else "")
        )
    if not v.audio:
        return
    S, Q = listen.result()
    Q = [x for x in Q if s <= x["t"] < e]
    print("sound:" + ("" if Q else " nothing stands out"))
    for x in Q[: a.top]:
        print(
            f"  {clock(x['t']):>8} [{x['s']:.0f}] {x['what']}"
            + (" (inside speech)" if S.in_speech(x["t"]) else "")
            + (f" (+{x['like']} more of this kind)" if x.get("like") else "")
        )
    print("sound against picture: run sync")


def cmd_ask(v, a):
    ask(v, a, *time_range(v, a))


def ffmpeg_version():
    """(major, minor) of the ffmpeg on PATH, None when it is missing or can't be told"""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return None
    first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    m = re.search(r"version n?(\d+)\.(\d+)", first)
    return (int(m[1]), int(m[2])) if m else (99, 0)  # builds from git carry no number


def cmd_doctor(a):
    """what is installed, and what each missing part would add"""

    def line(ok, name, hint=""):
        print(("ok       " if ok else "missing  ") + name + ("" if ok else f"  ({hint})"))

    ff = ffmpeg_version()
    line(ff and ff >= (5, 1), "FFmpeg 5.1 or newer", "required: https://ffmpeg.org/download.html")
    line(have("onnxruntime"), "onnxruntime: where someone speaks", "pip install onnxruntime")
    line(
        have("pocketsphinx"),
        "pocketsphinx: rough speech to text, word timing",
        "optional: install sightreel[speech]",
    )
    line(
        have("faster_whisper"),
        "faster-whisper: better speech to text",
        "optional: install sightreel[whisper]",
    )
    line(os.path.exists(config_path()), "a second reader for ask", "optional: see docs/second-reader.md")
    if not ff or ff < (5, 1):
        sys.exit(1)
