"""sightreel: read a video through pictures and numbers.

Start with:  sightreel overview FILE
FILE is a path, `latest` for the video that was just saved or recorded, or an https link straight to a video file.
Every command prints facts and the path of the picture it saved. It never changes the video."""

import argparse
import signal
import warnings

from . import __version__
from .commands.drive import cmd_drive
from .commands.hidden import cmd_layers, cmd_order, cmd_reveal
from .commands.judge import cmd_ask, cmd_check, cmd_doctor
from .commands.lab import cmd_all, cmd_blocks, cmd_run
from .commands.latest import cmd_latest
from .commands.light import cmd_light, cmd_match
from .commands.listen import cmd_audio, cmd_speech, cmd_sync
from .commands.long import cmd_index
from .commands.look import cmd_changes, cmd_compare, cmd_info, cmd_overview, cmd_read, cmd_stills
from .commands.measure import MODES, cmd_hear
from .commands.move import (
    cmd_count,
    cmd_edges,
    cmd_follow,
    cmd_motion,
    cmd_pen,
    cmd_timeline,
    cmd_track,
    cmd_turns,
)
from .commands.review import cmd_review, cmd_things
from .latest import resolve
from .util import die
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
        q.add_argument("file", help="a path, latest, or an https link straight to a video file")
        q.add_argument("--start", help="seconds or m:ss, included")
        q.add_argument("--end", help="not included")
        q.add_argument("--scene", help="instead of --start and --end: a scene number of `index`, 12 or 12-14")
        q.add_argument("--out", help="folder for the pictures (default: one per video in the temp folder)")
        if crop:
            q.add_argument("--crop", help="x,y,w,h in source pixels, or 0-1 fractions")
        return q

    add("info", cmd_info, "size, length, frame rate, audio")
    q = add(
        "all",
        cmd_all,
        "a first look with facts: twelve frames, the camera, cuts, sounds, writing, with times",
    )
    q.add_argument("--movers", action="store_true", help="also list and draw what moves by itself")
    q = add("overview", cmd_overview, "first look: frames, cuts, sudden changes, sound")
    q.add_argument("--frames", type=int, default=20)
    q.add_argument("--budget", type=int, default=2600)
    q.add_argument("--top", type=int, default=12)
    q = add("read", cmd_read, "frames from a range, with their times", True)
    q.add_argument("--fps", type=float)
    q.add_argument("--times", help="moments, and ranges filled at --fps: 1.2,3.45,8-10,95.5-97")
    q.add_argument("--frames", help="frame numbers: 120-135")
    q.add_argument("--size", type=int, help="tile long edge in px (else: as big as --budget allows)")
    q.add_argument("--budget", type=int, default=2600, help="visual tokens for the sheet")
    q.add_argument("--all", action="store_true", help="keep repeated frames")
    q.add_argument("--audio", action="store_true", help="sound picture under the frames")
    q.add_argument("--on", help="--crop is measured on this picture (its path) instead of the source")
    q.add_argument("--sharp", action="store_true", help="take the sharpest frame near each one asked for")
    q.add_argument(
        "--pieces",
        type=int,
        help="cut each frame (or --crop) into this many overlapping pieces, enlarged: a fan of cards, a long line",
    )
    q.add_argument("--bright", action="store_true", help="raise brightness and local contrast")
    q.add_argument(
        "--turn", type=int, choices=(0, 90, 180, 270), default=0, help="turn the pictures clockwise"
    )
    q = add(
        "stills",
        cmd_stills,
        "one sharp frame for every settled moment: things shown, put down, taken away",
        True,
    )
    q.add_argument("--most", type=int, default=24, help="at most this many moments (default %(default)s)")
    q.add_argument("--size", type=int, help="tile long edge in px")
    q.add_argument("--budget", type=int, default=2600)
    q = add("index", cmd_index, "a long video: its scenes, brief things, sounds and places that come back")
    q.add_argument("--most", type=int, default=150, help="at most this many pictures (default %(default)s)")
    q.add_argument("--size", type=int, help="tile long edge in px (default 300)")
    q.add_argument("--budget", type=int, default=2600)
    q.add_argument(
        "--brief", type=int, default=24, help="at most this many brief things (default %(default)s)"
    )
    q.add_argument("--find", help="only list where a kind of sound is heard: clap, dog, water")
    q.add_argument("--min", type=float, default=0, help="brief things under this strength are left out")
    q = add("compare", cmd_compare, "what changed between two moments, with the camera's move taken out")
    q.add_argument("--times", help="the two moments: 1.5,10.4 (default: first and last settled moment)")
    q.add_argument("--top", type=int, default=10)
    q.add_argument(
        "--min", type=float, default=22, help="how different counts, in grey levels (default %(default)s)"
    )
    q = add("changes", cmd_changes, "every frame compared: cuts, flashes, blips, stalls")
    q.add_argument("--top", type=int, default=25)
    q = add("motion", cmd_motion, "arrows, trail and speeds", True)
    q.add_argument("--rows", type=int, default=8)
    q.add_argument("--step", type=float, help="seconds between the compared frames")
    q.add_argument("--gain", type=float, default=2)
    q = add(
        "edges",
        cmd_edges,
        "when one action starts and ends: frames close together, how much moves, hits",
        True,
    )
    q.add_argument("--at", help="a moment inside the action, instead of --start/--end")
    q.add_argument(
        "--around", type=float, default=3.5, help="seconds on each side of --at (default %(default)s)"
    )
    q.add_argument("--fps", type=float, default=5, help="frames shown per second (default %(default)s)")
    q.add_argument("--whole", action="store_true", help="show the full picture, not only the part that moves")
    q.add_argument("--budget", type=int, default=2900)
    q = add("timeline", cmd_timeline, "every frame as slices over time, with change and sound", True)
    q.add_argument("--row", type=int)
    q.add_argument("--col", type=int)
    q.add_argument("--width", type=int, default=1400)
    q = add("track", cmd_track, "follow one thing: path, speed, stops, jumps")
    q.add_argument("--box", help="x,y,w,h around it at --start")
    q.add_argument("--rows", type=int, default=14)
    q.add_argument("--min", type=float, default=0.55)
    q = add(
        "follow", cmd_follow, "keep one thing through a whole clip, also behind hands and beside look-alikes"
    )
    q.add_argument(
        "--at",
        action="append",
        help="TIME:x,y,w,h, the thing's box at that moment (or fN:x,y,w,h for a frame number). give several, more = surer. for more than one thing put a name before it: 'cup@3.2:410,220,90,120 7:300,220,90,120'",
    )
    q.add_argument(
        "--on",
        action="append",
        help="the --at boxes are in the pixels of this picture; the tile gives the time: 'cup@410,220,90,120 800,220,90,120'. with several pictures name the frame too: 'cup@f30:410,220,90,120'",
    )
    q.add_argument(
        "--every", default="1", help="seconds between the rows, or frames: 30f (default %(default)s)"
    )
    q.add_argument("--frames", help="rows at these frame numbers instead of --every: 0,30,60")
    q.add_argument(
        "--hidden",
        action="append",
        help="[NAME@]A-B: covered between these times, so don't search there, only say the likely place. fA-fB for frame numbers",
    )
    q.add_argument(
        "--in",
        dest="inside",
        action="append",
        help="THING=CARRIER@A-B: between these times it is out of sight in, under or behind another thing you gave boxes for, and moves with it (a ball under a cup). A: when it is covered, B: when it is uncovered",
    )
    q.add_argument(
        "--away", action="append", help="[NAME@]A-B: not in the scene between these times, so give no box"
    )
    q.add_argument(
        "--more",
        action="store_true",
        help="keep the boxes, --hidden, --in, --away and --frames of the last run on this video; the new ones are added or replace them",
    )
    q.add_argument(
        "--drop", action="append", help="[NAME@]TIME,TIME: with --more, forget the boxes given there"
    )
    q.add_argument("--json", help="write every row to this file")
    q.add_argument("--budget", type=int, default=2600)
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
    q.add_argument(
        "--tip",
        action="append",
        help="with --pen: TIME:x,y, where the tip is at a moment that shows it. then the reach is measured, not guessed",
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
    q = add(
        "reveal",
        cmd_reveal,
        "a word or shape in moving noise: no single picture holds it, only what moves another way than the rest",
        crop=True,
    )
    q.add_argument("--seconds", type=float, default=1.5, help="how much of the film to use")
    q = add("layers", cmd_layers, "count thin layers seen edge on; read how two packets are woven together")
    q.add_argument("--at", help="a moment when the stack lies still")
    q.add_argument(
        "--box",
        action="append",
        help="x,y,w,h: a narrow upright strip over the stack's edge. several = several packets",
    )
    q.add_argument(
        "--left", help="x,y,w,h: a strip just left of the overlap, where only the left packet's layers show"
    )
    q.add_argument("--right", help="the same just right of the overlap")
    q.add_argument(
        "--count", help="how many layers there are in all: 52 for a deck, or 26,26 for left and right"
    )
    q.add_argument(
        "--falls",
        action="store_true",
        help="with --start, --end, --left, --right: two held packets drop their layers one by one, in which order?",
    )
    q = add("audio", cmd_audio, "loudness, hits, silence, voice pitch, spectrogram")
    q.add_argument("--lufs", action="store_true")
    q.add_argument(
        "--among", help="which of these is it: 'door,clapping,pouring water' (or 'door=Slam+Knock')"
    )
    q.add_argument("--close", action="store_true", help="a close-up picture of every single sound")
    q.add_argument("--most", type=int, default=24, help="at most this many sounds (default %(default)s)")
    q = add(
        "review",
        cmd_review,
        "is anything wrong in it? the whole film shown densely, sudden moments close up, technical leads, a list to judge by",
    )
    q.add_argument(
        "--budget", type=int, help="tokens for all sheets together (else: by length, 26000 at most)"
    )
    q.add_argument("--top", type=int, default=5, help="technical leads to list")
    q.add_argument(
        "--since",
        metavar="OLD",
        help="the version you have reviewed already: shows only what is different now, which costs far fewer tokens",
    )
    q.add_argument(
        "--paths", action="store_true", help="also draw where the parts of everything that moves went"
    )
    q = add(
        "things",
        cmd_things,
        "follow every thing you name: one row of pictures each, and measured stops, jumps, turns, sizes and distances",
    )
    q.add_argument("thing", nargs="+", help="NAME@TIME=x,y,w,h: where it is at that time, in source pixels")
    q = add(
        "check",
        cmd_check,
        "leads on faults: glitches, stalls, lost frames, reversed stretches, sound cuts, steps, pitch shifts",
    )
    q.add_argument("--top", type=int, default=10)
    q = add(
        "match",
        cmd_match,
        "which of these videos lit this wall, paper or room, and from which second: only light is compared",
    )
    q.add_argument("videos", nargs="+", help="the videos it could be")
    q.add_argument(
        "--box",
        help="x,y,w,h on the lit surface, without the screen or things that move (default: whole picture)",
    )
    q.add_argument(
        "--speed",
        default="1,1.0417",
        help="playing speeds to try; each is searched 1%% to both sides (default %(default)s)",
    )
    q.add_argument(
        "--picture",
        action="store_true",
        help="compare the pictures, not the light: where a clip comes from in a longer video, also cropped, recoloured or mirrored",
    )
    q = add("light", cmd_light, "when a lamp or the room light goes on or off, which spot blinks and how")
    q.add_argument(
        "--box",
        action="append",
        help="[NAME=]x,y,w,h tight on one lamp or a wall it lights; give several to compare them",
    )
    q = add("count", cmd_count, "count on-off pulses in one spot")
    q.add_argument("--box", help="x,y,w,h on the spot")
    q = add("turns", cmd_turns, "count turns and direction of something round")
    q.add_argument("--box", help="x,y,w,h, tight around it")
    q = add(
        "drive",
        cmd_drive,
        "a robot filmed from the hand over a flat mat: each move as it really was, against the program or another run",
    )
    q.add_argument("--mat", required=True, help="flat picture of the mat, cut at its edges")
    q.add_argument(
        "--width", type=float, required=True, help="real width of that picture in mm (2362 for a WRO mat)"
    )
    q.add_argument("--plan", help="what the program asks for, in order: '850 L90 -200 R45' (mm, degrees)")
    q.add_argument("--wheel", type=float, help="the wheel diameter typed into the program")
    q.add_argument("--track", type=float, help="the axle track typed into the program")
    q.add_argument("--against", help="drive.json of another run, to see which move differs")
    q.add_argument("--code", action="store_true", help="print the run as a DriveBase program")
    q.add_argument("--backwards", action="store_true", help="its first move was backwards")
    q.add_argument(
        "--pin", help="if the mat isn't found: 'x,y=X,Y ...', four film points and their mm on the mat"
    )
    q.add_argument("--pin-at", help="the time of the frame the --pin points are from")
    q.add_argument("--no-film", action="store_true", help="skip the film from above")
    q = add("speech", cmd_speech, "speech to text")
    q.add_argument("--words", action="store_true")
    q.add_argument("--script", help="known text (or a file) to place in time")
    q.add_argument("--lang", help="language code for Whisper, such as en")
    q.add_argument("--model", help="Whisper model name or folder for faster-whisper")
    q = add(
        "hear",
        cmd_hear,
        "measure with sound: height of a drop, how full a glass gets, turning rate and knocks, speed of a passing vehicle, distance of a bang",
    )
    q.add_argument(
        "what",
        choices=list(MODES),
        help="bounce: height of a drop, bounce factor. fill: level in a vessel. turn: engines, fans, knocks. pass: speed of something driving by. gap: flash to bang distance. room: tail and echo. beat: clocks, drips, pendulums. hum: 50 or 60 Hz. faint: what goes on under the louder things",
    )
    q.add_argument("--hits", help="bounce: the times of the hits, if you read them yourself: 1.21,1.46,1.66")
    q.add_argument("--released", help="bounce: the moment it is let go, if it is seen")
    q.add_argument("--height", type=float, help="fill: inside height of the vessel in cm")
    q.add_argument("--width", type=float, help="fill: width of its opening in cm (default 7.5)")
    q.add_argument("--cylinders", type=int, help="turn: how many cylinders the engine has")
    q.add_argument("--twostroke", action="store_true", help="turn: it is a two-stroke")
    q.add_argument("--blades", type=int, help="turn: blades or teeth that pass each turn")
    q.add_argument("--against", help="turn: an older or healthy recording to compare with")
    q.add_argument("--seen", help="gap: when the flash is seen (else found in the picture)")
    q.add_argument("--heard", help="gap: when its bang is heard (else the next loud sound)")
    q = add("sync", cmd_sync, "sound against picture, in ms")
    q.add_argument("--top", type=int, default=12)
    q = add("ask", cmd_ask, "ask a second model that takes video itself (needs setting up)")
    q.add_argument("--question", "-q", required=True)
    q.add_argument("--reader")
    q.add_argument("--allow-remote", action="store_true")
    q = sub.add_parser("order", help="keep the order of cards, cups or tiles through a shuffle, from notes")
    q.set_defaults(fn=None)
    q.add_argument("file", help="text file with the notes, or - to read them from the pipe")
    q.add_argument("--ask", help="places and things: '1 5 10-14 7H' (or an `ask` line in the notes)")
    q.add_argument("--tries", type=int, default=20000)
    q.add_argument("--seed", type=int, default=1)
    q = sub.add_parser(
        "run",
        help="run your own few lines of Python on a video, with the lab's building blocks (guide: lab.md)",
    )
    q.set_defaults(fn=None)
    q.add_argument("script")
    q.add_argument("args", nargs="*")
    q = sub.add_parser("blocks", help="code that proved itself on earlier questions and was kept")
    q.set_defaults(fn=None)
    q = sub.add_parser("latest", help="the newest video in Downloads, Desktop, Movies, Videos and the like")
    q.set_defaults(fn=None)
    q.add_argument("--folder", help="look in this folder instead")
    q.add_argument("--within", type=float, help="only videos changed in the last so many minutes")
    q.add_argument("--list", action="store_true", help="the ten newest")
    q = sub.add_parser("doctor", help="what is installed")
    q.set_defaults(fn=None)
    a = p.parse_args()
    if a.cmd == "doctor":
        return cmd_doctor(a)
    if a.cmd == "order":
        return cmd_order(a)
    if a.cmd in ("run", "blocks"):
        return dict(run=cmd_run, blocks=cmd_blocks)[a.cmd](a)
    if a.cmd == "latest":
        return cmd_latest(a)
    v = Video(resolve(a.file))
    if a.cmd == "match":
        a.videos = [resolve(p) for p in a.videos]
    if not v.n and a.cmd not in ("info", "audio", "speech", "hear"):
        die(f"this file has sound but no picture: {a.cmd} can't read it. use audio, hear or speech")
    a.fn(v, a)
