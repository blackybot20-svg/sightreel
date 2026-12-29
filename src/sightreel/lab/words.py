"""Writing in the picture. Needs rapidocr-onnxruntime (pip install 'sightreel[text]'); without it, look at the crops yourself."""

import functools

import numpy as np


@functools.lru_cache(1)
def _reader():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def read(F, times=None, box=None, least=0.5):
    r = _reader()
    if r is None:
        raise RuntimeError(
            "no reader for writing is installed (pip install 'sightreel[text]'). Look at f.frame(t, box) yourself"
        )
    if times is None:
        times = np.arange(F.t[0], F.t[-1] + 1e-6, max(1.0, (F.t[-1] - F.t[0]) / 40))
    times = [float(t) for t in np.atleast_1d(times)]
    k = 1.0
    w = box[2] if box is not None else F.W
    if w < 640:
        k = min(4.0, 640 / w)
    out = []
    for t, f in zip(times, F.frames(times, box, int(w * k))):
        got, _ = r(f[:, :, ::-1])
        for q, s, c in got or []:
            if float(c) < least:
                continue
            q = np.array(q) / k + (np.array(box[:2]) if box is not None else 0)
            x, y = q.min(0)
            out.append(
                dict(
                    t=round(t, 3),
                    text=s,
                    sure=round(float(c), 2),
                    box=(int(x), int(y), int(np.ptp(q[:, 0])), int(np.ptp(q[:, 1]))),
                )
            )
    return out
