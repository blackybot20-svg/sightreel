"""Which parts of a pen's path are ink, and which are moves in the air.

A small network looks at how the visible part of the pen moves. It learned the difference from simulated pens that write
the letters of 60 people and copy quick sketches (see THIRD_PARTY_NOTICES.md). It never sees a picture.
"""

import math
import os

import numpy as np

from .pen_path import RATE, calm, even, upright

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pen_ink.onnx")


def signals(end, lean, reach, turn=0.0):
    """what the network gets for every moment: the tip's path, set level and to one size, and the pen's end beside it.

    end: the pen's end; lean: from there to the lower spot. both at RATE samples a second"""
    tip = end + reach * lean
    m = upright(tip)
    c, s = math.cos(turn), math.sin(turn)
    m = np.array([[c, -s], [s, c]]) @ m
    tip, end = ((q - q.mean(0)) @ m.T for q in (tip, end))
    f = np.zeros((len(tip), 17), np.float32)
    f[:, 0:2] = np.gradient(tip, axis=0)
    f[:, 2:4] = (tip - calm(tip, 1.0)) * 0.12
    f[:, 4] = (tip[:, 1] - calm(tip[:, 1], 3.0)) * 0.08
    f[:, 5] = np.gradient(calm(tip[:, 0], 0.5))
    f[:, 6:8] = np.gradient(end, axis=0)
    f[:, 8:10] = (end - calm(end, 1.0)) * 0.12
    return np.clip(f, -6, 6)  # 10 to 16, the hand and the sound, stay empty


def look(t, end, low, reach):
    """(ink, reach, straight): how sure it is of ink at each time in t, 0 to 1, the reach set right by what the network
    saw, and a 2 x 2 matrix that stands the letters up once pen_path.upright has levelled the path.

    None when onnxruntime or the model is missing, or the clip is too short to tell"""
    if len(t) < 8 or t[-1] - t[0] < 0.7 or not os.path.exists(MODEL):
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    net = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    e = even(t, end)
    lean = even(t, low) - e
    turns = [k * math.pi / 2 for k in range(4)]  # the page can lie any way round, so look from four sides
    run = lambda r: net.run(None, {"signals": np.stack([signals(e, lean, r, q) for q in turns])})
    # the pen's width says more about its length than the way it moves, so the network only gets a third of the say
    reach = float(np.clip(reach * math.exp(0.35 * run(reach)[1][:, 0].mean()), 1.05, 25))
    says, page = run(reach)
    says = says[:, : len(e), 0]
    sure = np.abs(says).mean(1)
    weight = np.exp(2 * (sure - sure.max()))  # the side it is surest from counts most
    ink = 1 / (1 + np.exp(-(weight @ says) / weight.sum()))
    straight = page[0, 1:].reshape(2, 2).astype(float)
    size = float(np.linalg.det(straight))
    straight = straight / math.sqrt(size) if size > 0.3 else np.eye(2)  # unsure answers come out small
    return np.interp(t, t[0] + np.arange(len(e)) / RATE, ink), reach, straight


def tidy(t, ink):
    """True where there is ink, with the shortest gaps and specks gone"""
    on = np.asarray(ink) > 0.5
    for want in (True, False):  # first close the gaps, then drop the specks
        edge = np.flatnonzero(np.diff(np.r_[want, on, want].astype(int)))
        for a, b in zip(edge[::2], edge[1::2]):
            if a > 0 and b < len(on) and t[b] - t[a] < 0.045:
                on[a:b] = want
    return on
