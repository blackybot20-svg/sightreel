"""sightreel: read a video through pictures and numbers.

Start with:  sightreel overview FILE
Every command prints facts and the path of the picture it saved. It never changes the video."""

import argparse
import signal
import warnings

from . import __version__
from .commands.judge import cmd_ask, cmd_check, cmd_doctor
from .commands.listen import cmd_audio, cmd_speech, cmd_sync
from .commands.look import cmd_changes, cmd_info, cmd_overview, cmd_read
from .commands.move import cmd_count, cmd_motion, cmd_pen, cmd_timeline, cmd_track, cmd_turns
from .video import Video


def main():
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # so that "| head" ends quietly
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # empty windows at the ends of short clips
    p = argparse.ArgumentParser(
        prog="sightreel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=f"sightreel {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, crop=False):
        q = sub.add_parser(name, help=help)
        q.set_defaults(fn=fn)
        q.add_argument("file")
        q.add_argument("--start", help="seconds or m:ss, included")
        q.add_argument("--end", help="not included")
        q.add_argument("--out", help="folder for the pictures (default: one per video in the temp folder)")
        if crop:
            q.add_argument("--crop", help="x,y,w,h in source pixels, or 0-1 fractions")
        return q

    add("info", cmd_info, "size, length, frame rate, audio")
    q = add("overview", cmd_overview, "first look: frames, cuts, sudden changes, sound")
    q.add_argument("--frames", type=int, default=20)
    q.add_argument("--budget", type=int, default=2600)
    q.add_argument("--top", type=int, default=12)
    q = add("read", cmd_read, "frames from a range, with their times", True)
    q.add_argument("--fps", type=float)
    q.add_argument("--times", help="exact moments: 1.2,3.45")
    q.add_argument("--frames", help="frame numbers: 120-135")
    q.add_argument("--size", type=int, help="tile long edge in px (else: as big as --budget allows)")
    q.add_argument("--budget", type=int, default=2600, help="visual tokens for the sheet")
    q.add_argument("--all", action="store_true", help="keep repeated frames")
    q.add_argument("--audio", action="store_true", help="sound picture under the frames")
    q = add("changes", cmd_changes, "every frame compared: cuts, flashes, blips, stalls")
    q.add_argument("--top", type=int, default=25)
    q = add("motion", cmd_motion, "arrows, trail and speeds", True)
    q.add_argument("--rows", type=int, default=8)
    q.add_argument("--step", type=float, help="seconds between the compared frames")
    q.add_argument("--gain", type=float, default=2)
    q = add("timeline", cmd_timeline, "every frame as slices over time, with change and sound", True)
    q.add_argument("--row", type=int)
    q.add_argument("--col", type=int)
    q.add_argument("--width", type=int, default=1400)
    q = add("track", cmd_track, "follow one thing: path, speed, stops, jumps")
    q.add_argument("--box", help="x,y,w,h around it at --start")
    q.add_argument("--rows", type=int, default=14)
    q.add_argument("--min", type=float, default=0.55)
    q = add("pen", cmd_pen, "redraw what a hidden pen tip wrote, from two spots on the pen")
    q.add_argument(
        "--pen",
        help="x0,y0,x1,y1,width on the frame at --start: from the end that shows, down to where the pen goes out of sight. follows the whole pen",
    )
    q.add_argument(
        "--also",
        action="append",
        help="with --pen: TIME:x0,y0,x1,y1, where the pen is at another time, for when it gets lost",
    )
    q.add_argument("--top", help="x,y,w,h around the pen's very end, on the frame at --start")
    q.add_argument(
        "--low",
        help="x,y,w,h around a second spot as far down the pen as shows in every frame: print, a clip, where it leaves the hand",
    )
    q.add_argument(
        "--still",
        action="append",
        help="x,y,w,h on textured background that is never covered; takes the camera's movement out. give two or more",
    )
    q.add_argument(
        "--reach",
        help="how far along the pen the tip is: (end to tip) / (end to the low spot). several are drawn (default 1.8,2.1,2.5,3; with --pen three round the likeliest)",
    )
    q.add_argument(
        "--turn",
        default="auto",
        help="degrees clockwise, or auto to level the line. with --pen: turned that much further",
    )
    q.add_argument("--cuts", help="times that split the path into rows: 1.2,2.0")
    q = add("audio", cmd_audio, "loudness, hits, silence, voice pitch, spectrogram")
    q.add_argument("--lufs", action="store_true")
    q = add(
        "check",
        cmd_check,
        "leads on faults: glitches, stalls, lost frames, reversed stretches, sound cuts, steps, pitch shifts",
    )
    q.add_argument("--top", type=int, default=10)
    q = add("count", cmd_count, "count on-off pulses in one spot")
    q.add_argument("--box", help="x,y,w,h on the spot")
    q = add("turns", cmd_turns, "count turns and direction of something round")
    q.add_argument("--box", help="x,y,w,h, tight around it")
    q = add("speech", cmd_speech, "speech to text")
    q.add_argument("--words", action="store_true")
    q.add_argument("--script", help="known text (or a file) to place in time")
    q.add_argument("--lang", help="language code for Whisper, such as en")
    q.add_argument("--model", help="Whisper model name or folder for faster-whisper")
    q = add("sync", cmd_sync, "sound against picture, in ms")
    q.add_argument("--top", type=int, default=12)
    q = add("ask", cmd_ask, "ask a second model that takes video itself (needs setting up)")
    q.add_argument("--question", "-q", required=True)
    q.add_argument("--reader")
    q.add_argument("--allow-remote", action="store_true")
    q = sub.add_parser("doctor", help="what is installed")
    q.set_defaults(fn=None)
    a = p.parse_args()
    if a.cmd == "doctor":
        return cmd_doctor(a)
    a.fn(Video(a.file), a)
