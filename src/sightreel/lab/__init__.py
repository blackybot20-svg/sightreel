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
from .keep import blocks, keep
from .keep import shelf as keep_folder
from .look import plot
from .series import Series, line_up
from .track import Track


def open(path, start=None, end=None, rate=30.0, size=800, box=None):
    """box: read only this part of the picture (x, y, w, h in source pixels), finer and faster. Places stay in source pixels"""
    return Film(path, start, end, rate, size, box)


__all__ = ["Film", "Plane", "Series", "Track", "blocks", "keep", "keep_folder", "line_up", "open", "plot"]
