"""What a sound probably is: YAMNet, a small network that knows 521 kinds of sound."""

import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
RATE, PATCH, STEP = 16000, 0.96, 0.48  # the network hears 0.96 s at a time; one answer every 0.48 s
# too general to say anything, or covered better elsewhere (speech spans, silences)
VAGUE = {
    "Silence",
    "Inside, small room",
    "Inside, large room or hall",
    "Inside, public space",
    "Outside, urban or manmade",
    "Outside, rural or natural",
    "Sound effect",
    "Noise",
    "Environmental noise",
    "Reverberation",
    "Echo",
    "Field recording",
    "Single-lens reflex camera",
    "White noise",
    "Pink noise",
    "Static",
    "Mains hum",
}
# a parent only says what its child already says
CHILDREN = {
    "Animal": None,
    "Domestic animals, pets": None,
    "Wild animals": None,
    "Livestock, farm animals, working animals": None,
    "Vehicle": None,
    "Motor vehicle (road)": None,
    "Hands": None,
    "Domestic sounds, home sounds": None,
    "Liquid": None,
    "Music": {"Musical instrument"},
}


_NET = {}  # the network, loaded once


def _mel():
    f = lambda hz: 1127 * np.log1p(hz / 700)
    e = np.linspace(f(125), f(7500), 66)
    s = f(np.linspace(0, RATE / 2, 257))[:, None]
    lo, c, hi = e[:-2], e[1:-1], e[2:]
    m = np.maximum(0, np.minimum((s - lo) / (c - lo), (hi - s) / (hi - c)))
    m[0] = 0
    return m.astype(np.float32)


def known():
    """the 521 names, in the network's order"""
    if "labels" not in _NET:
        with open(os.path.join(HERE, "yamnet_labels.txt"), encoding="utf-8") as f:
            _NET["labels"] = [line.strip() for line in f if line.strip()]
    return _NET["labels"]


def scores(x):
    """(patches, 521) scores for mono sound at 16 kHz, and the labels. None when onnxruntime is missing"""
    try:
        import onnxruntime as ort
    except ImportError:
        return None, []
    if "run" not in _NET:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1  # small nets: more threads only wait for each other on a busy machine
        o.log_severity_level = 3
        file = os.path.join(HERE, "yamnet_int8.onnx")
        _NET["run"] = ort.InferenceSession(file, o, providers=["CPUExecutionProvider"]).run
        _NET["bank"] = _mel()
    labels, bank = known(), _NET["bank"]
    n, hop = 15600, int(STEP * RATE)
    x = np.pad(x, (0, n + max(0, -(-(len(x) - n) // hop)) * hop - len(x)))
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)
    out = []
    k = 1 + (len(x) - n) // hop
    for a in range(0, k, 256):  # four minutes a time bounds the memory
        b = min(k, a + 256)
        part = x[a * hop : (b - 1) * hop + n]
        fr = np.lib.stride_tricks.sliding_window_view(part, 400)[::160] * win
        mel = np.log(np.abs(np.fft.rfft(fr, 512)).astype(np.float32) @ bank + 0.001)
        out.append(_NET["run"](None, {"mel": np.stack([mel[i * 48 : i * 48 + 96] for i in range(b - a)])})[0])
    return np.concatenate(out), labels


def usual():
    """how high each name's score gets over everyday recordings. some names come easily, some hardly ever"""
    if "usual" not in _NET:
        _NET["usual"] = np.loadtxt(os.path.join(HERE, "yamnet_usual.txt"), dtype=np.float32)
    return _NET["usual"]


def event_scores(x, clean, spans):
    """(spans, 521) scores of each stretch of sound by itself: as recorded, raised to a normal level, and
    raised with the steady background taken out (clean). None without onnxruntime"""
    out = np.zeros((len(spans), 521), np.float32)
    for k, (a, b) in enumerate(spans):
        i, j = max(0, int((a - 0.15) * RATE)), int((max(b, a + 0.5) + 0.15) * RATE)
        got = []
        for y, up in ((x, False), (x, True), (clean, True)):
            y = y[i : min(j, i + 6 * RATE)]
            if len(y) < 800:
                continue
            if up:
                n = min(len(y), 1600)
                y = y * min(
                    0.12 / (float(np.sqrt(np.convolve(y**2, np.ones(n) / n, "same").max())) + 1e-7), 300
                )
            sc = scores(y)[0]
            if sc is None:
                return None
            got.append((sc.max(0) + sc.mean(0)) / 2)
        if got:
            out[k] = np.mean(got, 0)
    return out


def fit(p, hold=0.5):
    """scores with the names that come easily held back"""
    return p / usual() ** hold


def fits(p, ix):
    """how well one stretch of sound fits an option made of the names ix. the best three count, so that an
    option with many names doesn't win just by having many"""
    f = np.sort(fit(p)[ix])[::-1][:3]
    return float((f[0] + f.mean()) / 2)


def best_names(p, top=5, low=0.08):
    """[(name, score)] for one stretch of sound, best fit first"""
    labels, f = known(), fit(p, 0.3)
    names = [i for i in np.argsort(-f)[:40] if labels[i] not in VAGUE and p[i] > low]
    kids = [i for i in names if labels[i] not in CHILDREN]
    names = [i for i in names if labels[i] not in CHILDREN or not any(f[j] > 0.5 * f[i] for j in kids)]
    return [(labels[i], float(p[i])) for i in names[:top]]


def named(sc, labels, a, b, top=12, low=0.3):
    """[(name, best score, [(start, end), ...])] between a and b seconds, strongest first"""
    t = np.arange(len(sc)) * STEP
    m = (t + PATCH > a) & (t < b)
    if not m.any():
        return []
    s, t = sc[m], t[m]
    peak = s.max(0)
    order = [i for i in np.argsort(-peak) if peak[i] >= low and labels[i] not in VAGUE]
    names = [labels[i] for i in order]
    out = []
    for i in order:
        if labels[i] in CHILDREN and any(
            n not in CHILDREN and np.abs(np.argmax(s[:, labels.index(n)]) - np.argmax(s[:, i])) <= 2
            for n in names
        ):
            continue
        on = s[:, i] >= max(low, 0.4 * peak[i])
        sp = []
        for k in np.nonzero(on)[0]:
            # the middle half of a window is what it is surest about
            p, q = max(a, t[k] + 0.24), min(b, t[k] + PATCH - 0.24)
            if q <= p:  # only the edge of the window reaches into a..b
                p, q = (a, min(b, a + 0.24)) if t[k] < a else (max(a, b - 0.24), b)
            if sp and p - sp[-1][1] < 0.6:
                sp[-1][1] = q
            else:
                sp.append([p, q])
        out.append((labels[i], float(peak[i]), sp))
        if len(out) >= top:
            break
    return out
