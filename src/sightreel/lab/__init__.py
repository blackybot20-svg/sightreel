"""Building blocks to answer any question about a video with a few lines of Python.

from sightreel import lab
f = lab.open("clip.mp4")            # or lab.open("clip.mp4", start=3, end=9)
print(f.timeline())                 # everything that moves, sounds, cuts, the camera, text: with ids and sureness
m = f.movers[0]                     # a Track: .t .x .y .w .h .deg, .speed(), .stops(), .crosses(line), ...
s = m.series("y"); s.period(), s.peaks(), s.steps(), s.fit("fall")
g = f.plane([(x, y), ...4], [(0, 0), (90, 0), (90, 50), (0, 50)])    # real sizes: m.on(g) is in cm
f.draw([m], "check.png")            # the second look: what was measured, drawn over the frames
"""

from .film import Film, Plane
from .heard import heard_from, same_sound
from .keep import blocks, keep
from .keep import shelf as keep_folder
from .look import plot, sheet
from .series import Series, line_up
from .source import source
from .steady import Steady, draw_strips
from .track import Track


def open(path, start=None, end=None, rate=30.0, size=800, box=None):
    """box: read only this part of the picture (x, y, w, h in source pixels), finer and faster. Places stay in source pixels"""
    return Film(path, start, end, rate, size, box)


def steady(path, start=None, end=None, rate=15.0, at=None, leave_out=(), only=None):
    """a film of any length held still on one of its frames. only / leave_out: boxes that rest / that move (x, y, w, h)"""
    return Steady(path, start, end, rate, at, leave_out, only)


__all__ = [
    "Film",
    "Plane",
    "Series",
    "Steady",
    "Track",
    "blocks",
    "draw_strips",
    "heard_from",
    "keep",
    "keep_folder",
    "line_up",
    "open",
    "plot",
    "same_sound",
    "sheet",
    "source",
    "steady",
]
