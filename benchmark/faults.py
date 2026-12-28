"""Plant one known fault in a clip. Every function takes frames, sound and a random source and returns
(frames, sound, start, end, note)."""

import subprocess

import numpy as np
from PIL import Image

FPS, SR = 30, 44100


def activity(F):
    """how much each frame differs from the one before"""
    f = F[:, ::16, ::16].astype(np.int16)
    return np.concatenate([[0], np.abs(np.diff(f, axis=0)).mean((1, 2, 3))])


def spot(F, r, n, lively=True):
    """a start frame for an n-frame defect, away from the ends, where something moves"""
    g = activity(F)
    lo, hi = (25, len(F) - n - 25)
    c = [
        i
        for i in range(lo, hi)
        if not lively
        or (
            g[i - 2 : i + n + 2].min() > 0.12
            and np.median(g[i - 2 : i + n + 2]) > 0.35
            and (g[i - 3 : i + n + 3].max() < 12)
        )
    ]
    return r.choice(c or sorted(range(lo, hi), key=lambda i: -np.median(g[i : i + n]))[:8])


def loudspot(A, r, n):
    """a start sample for an n-sample fault, where something is playing"""
    k = int(0.02 * SR)
    e = np.sqrt((A[: len(A) // k * k].reshape(-1, k) ** 2).mean(1))
    m = max(1, n // k)
    c = [i for i in range(40, len(e) - m - 40) if e[i : i + m].mean() > np.percentile(e, 45)]
    return r.choice(c) * k


def ff(x, af):
    """run a piece of sound through an ffmpeg filter"""
    return np.frombuffer(
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(SR),
                "-ac",
                "1",
                "-i",
                "-",
                "-af",
                af,
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-",
            ],
            input=x.astype(np.float32).tobytes(),
            capture_output=True,
            check=True,
        ).stdout,
        np.float32,
    )


def fade(n):
    """0 to 1 and back, with 4 ms edges"""
    return np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.004 * SR))


def flash_frame(F, A, r):
    """one or two wrong frames"""
    F = F.copy()
    n = len(F)
    k = r.choice([1, 1, 2])
    i = spot(F, r, k, False)
    j = (i + n // 2) % (n - 3)
    F[i : i + k] = (
        F[j : j + 1]
        if r.random() < 0.5 and np.abs(F[j].astype(int) - F[i]).mean() > 15
        else 255 - F[i : i + k]
    )
    return (F, A, i / 30, (i + k) / 30, f"{k} wrong frame(s)")


def small_glitch(F, A, r):
    """a small patch is wrong for one to three frames"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.choice([1, 2, 3])
    i = spot(F, r, k, False)
    s = int(min(H, W) * r.uniform(0.09, 0.16))
    y, x = (r.randrange(H // 8, H - s - H // 8), r.randrange(W // 10, W - s - W // 10))
    oy, ox = ((y + H // 3) % (H - s), (x + W // 3) % (W - s))
    p = F[i, oy : oy + s, ox : ox + s].copy()
    p = (
        p
        if np.abs(p.astype(int) - F[i, y : y + s, x : x + s]).mean() > 25
        else 255 - F[i, y : y + s, x : x + s]
    )
    F[i : i + k, y : y + s, x : x + s] = p
    return (F, A, i / 30, (i + k) / 30, f"{s}px block wrong for {k} frame(s) at {x},{y}")


def freeze(F, A, r):
    """the picture stands still, then jumps on"""
    F = F.copy()
    k = r.randint(5, 14)
    i = spot(F, r, k)
    F[i : i + k] = F[i - 1]
    return (F, A, i / 30, (i + k) / 30, f"frozen {k} frames")


def picture_jump(F, A, r):
    """the picture is shoved aside and comes back"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.randint(2, 6)
    i = spot(F, r, k, False)
    d = int(W * r.uniform(0.02, 0.05)) * r.choice([-1, 1])
    ax = r.choice([1, 2])
    F[i : i + k] = np.roll(F[i : i + k], d, ax)
    return (F, A, i / 30, (i + k) / 30, f"picture shifted {d}px for {k} frames")


def skip(F, A, r):
    """frames and their sound are cut out"""
    F = F.copy()
    k = r.randint(6, 12)
    i = spot(F, r, k)
    F = np.concatenate([F[:i], F[i + k :]])
    A = None if A is None else np.concatenate([A[: int(i / 30 * SR)], A[int((i + k) / 30 * SR) :]])
    return (F, A, i / 30, i / 30, f"{k} frames cut out")


def reverse(F, A, r):
    """a stretch of the picture runs backwards"""
    F = F.copy()
    k = r.randint(14, 26)
    i = spot(F, r, k)
    F[i : i + k] = F[i : i + k][::-1].copy()
    return (F, A, i / 30, (i + k) / 30, f"{k} frames play backwards")


def av_shift(F, A, r):
    """the whole sound track is early or late"""
    A = A.copy()
    n = len(F)
    ms = r.choice([-1, 1]) * r.randint(110, 280)
    k = int(abs(ms) / 1000 * SR)
    z = np.zeros(k, np.float32)
    A = np.concatenate([z, A[:-k]]) if ms > 0 else np.concatenate([A[k:], z])
    return (F, A, 0, n / 30, f"sound {('late' if ms > 0 else 'early')} by {abs(ms)} ms")


def dropout(F, A, r):
    """the sound is gone for a moment"""
    A = A.copy()
    k = int(r.uniform(0.07, 0.28) * SR)
    i = loudspot(A, r, k)
    A[i : i + k] = 0
    return (F, A, i / SR, (i + k) / SR, f"sound gone for {k / SR * 1000:.0f} ms")


def level_drop(F, A, r):
    """the sound is suddenly 14 dB quieter"""
    A = A.copy()
    k = int(r.uniform(0.8, 1.6) * SR)
    i = loudspot(A, r, k)
    A[i : i + k] *= 0.2
    return (F, A, i / SR, (i + k) / SR, "14 dB quieter")


def foreign_sound(F, A, r):
    """a beep or a burst that doesn't belong"""
    A = A.copy()
    k = int(r.uniform(0.05, 0.2) * SR)
    i = loudspot(A, r, k)
    t = np.arange(k) / SR
    a = np.sqrt((A[i : i + k] ** 2).mean()) * 1.6 + 0.02
    A[i : i + k] += (
        (
            np.sin(2 * np.pi * r.choice([1000, 1500, 2200]) * t)
            if r.random() < 0.5
            else np.random.default_rng(r.randrange(999)).standard_normal(k) * 0.7
        )
        * a
        * np.minimum(1, np.minimum(t, t[::-1]) / 0.004)
    )
    return (F, A, i / SR, (i + k) / SR, "extra beep or burst")


def pitch(F, A, r):
    """the sound shifts in pitch for about a second"""
    A = A.copy()
    k = int(r.uniform(0.8, 1.5) * SR)
    i = loudspot(A, r, k)
    st = r.choice([-5, -4, 4, 5])
    f = 2 ** (st / 12)
    x = A[i : i + k].tobytes()
    y = np.frombuffer(
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(SR),
                "-ac",
                "1",
                "-i",
                "-",
                "-af",
                f"asetrate={int(SR * f)},aresample={SR},atempo={1 / f}",
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-",
            ],
            input=x,
            capture_output=True,
            check=True,
        ).stdout,
        np.float32,
    )
    m = min(k, len(y))
    A[i : i + m] = y[:m]
    return (F, A, i / SR, (i + k) / SR, f"pitch {st:+d} semitones")


def tint(F, A, r):
    """a colour cast"""
    F = F.copy()
    k = r.randint(8, 20)
    i = spot(F, r, k, False)
    c = r.choice([(1.12, 1, 0.82), (0.82, 1, 1.15), (0.85, 1.1, 0.85)])
    F[i : i + k] = np.clip(F[i : i + k] * np.array(c), 0, 255).astype(np.uint8)
    return (F, A, i / 30, (i + k) / 30, f"colour cast {c} for {k} frames")


def local_freeze(F, A, r):
    """one area stands still while the rest goes on"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.randint(10, 20)
    i = spot(F, r, k)
    g = np.abs(np.diff(F[i : i + k].astype(np.int16), axis=0)).mean((0, 3))
    h, w = (H // 3, W // 2)
    best = max(
        ((y, x) for y in range(0, H - h, H // 12) for x in range(0, W - w + 1, W // 8)),
        key=lambda q: g[q[0] : q[0] + h, q[1] : q[1] + w].mean(),
    )
    y, x = best
    F[i : i + k, y : y + h, x : x + w] = F[i - 1, y : y + h, x : x + w]
    return (F, A, i / 30, (i + k) / 30, f"area {x},{y},{w},{h} frozen for {k} frames while the rest goes on")


def speed_change(F, A, r):
    """half speed, then a rush to catch up"""
    F = F.copy()
    k = r.randint(20, 30)
    i = spot(F, r, k)
    u = np.linspace(0, 1, k)
    m = np.where(u < 0.6, u * 0.3 / 0.6, 0.3 + (u - 0.6) * 0.7 / 0.4)
    F[i : i + k] = F[i + np.round(m * (k - 1)).astype(int)]
    return (F, A, i / 30, (i + k) / 30, f"{k} frames: half speed, then rushes to catch up")


def mirror(F, A, r):
    """mirrored left to right"""
    F = F.copy()
    k = r.randint(3, 8)
    i = spot(F, r, k, False)
    F[i : i + k] = F[i : i + k, :, ::-1].copy()
    return (F, A, i / 30, (i + k) / 30, f"picture mirrored left-right for {k} frames")


def order(F, A, r):
    """two groups of three frames in the wrong order"""
    F = F.copy()
    i = spot(F, r, 6)
    F[i : i + 6] = F[[i + 3, i + 4, i + 5, i, i + 1, i + 2]].copy()
    return (F, A, i / 30, (i + 6) / 30, "two groups of 3 frames in the wrong order")


def lowres(F, A, r):
    """blurry for a moment"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.randint(8, 16)
    i = spot(F, r, k, False)
    for j in range(i, i + k):
        F[j] = np.asarray(
            Image.fromarray(F[j]).resize((W // 9, H // 9), Image.BOX).resize((W, H), Image.BILINEAR)
        )
    return (F, A, i / 30, (i + k) / 30, f"blurry, low detail for {k} frames")


def muffle(F, A, r):
    """the highs are gone for a while"""
    A = A.copy()
    k = int(r.uniform(0.8, 1.5) * SR)
    i = loudspot(A, r, k)
    w = fade(k)
    A[i : i + k] = ff(A[i : i + k], "lowpass=f=600,lowpass=f=600")[:k] * w + A[i : i + k] * (1 - w)
    return (F, A, i / SR, (i + k) / SR, "muffled, no highs")


def stutter(F, A, r):
    """a short piece of sound plays four times"""
    A = A.copy()
    c = int(r.uniform(0.09, 0.15) * SR)
    i = loudspot(A, r, 4 * c)
    A[i : i + 4 * c] = np.tile(A[i : i + c] * fade(c), 4)
    return (F, A, i / SR, (i + 4 * c) / SR, f"{c / SR * 1000:.0f} ms piece plays 4 times")


def reverse_sound(F, A, r):
    """a stretch of sound plays backwards"""
    A = A.copy()
    k = int(r.uniform(0.8, 1.5) * SR)
    k = int(k * 0.65)
    i = loudspot(A, r, k)
    w = fade(k)
    A[i : i + k] = A[i : i + k][::-1].copy() * w
    return (F, A, i / SR, (i + k) / SR, "sound plays backwards")


def small_shift(F, A, r):
    """the sound is early or late by about 100 ms"""
    A = A.copy()
    n = len(F)
    ms = r.choice([-1, 1]) * r.randint(85, 120)
    k = int(abs(ms) / 1000 * SR)
    q = A[:k][::-1] * 0.3
    A = np.concatenate([q, A[:-k]]) if ms > 0 else np.concatenate([A[k:], A[-k:][::-1] * 0.3])
    return (F, A, 0, n / 30, f"sound {('late' if ms > 0 else 'early')} by {abs(ms)} ms")


def hit_removed(F, A, r):
    """one low hit is missing"""
    A = A.copy()
    c = int(0.4 * SR)
    L_ = ff(A, "lowpass=f=140")
    e = np.sqrt(np.convolve(L_**2, np.ones(2205) / 2205, "same"))
    g = e[4410:] - e[:-4410]
    i = int(np.argmax(g[c + 2205 : -c * 2])) + c + 2205
    f_ = fade(c)
    A[i : i + c] = A[i - c : i] * f_ + A[i : i + c] * (1 - f_)
    return (F, A, i / SR, (i + c) / SR, "a boom is gone, covered with the sound before it")


def echo(F, A, r):
    """an echo is added"""
    A = A.copy()
    k = int(r.uniform(0.8, 1.5) * SR)
    i = loudspot(A, r, k)
    w = fade(k)
    d = int(0.17 * SR)
    q = A[i : i + k].copy()
    A[i + d : i + k] += q[:-d] * 0.7 * w[d:]
    A[i + 2 * d : i + k] += q[: -2 * d] * 0.5 * w[2 * d :]
    return (F, A, i / SR, (i + k) / SR, "echo added")


def zoom_pop(F, A, r):
    """the picture is slightly bigger for a few frames"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.randint(5, 12)
    z = r.uniform(1.04, 1.07)
    i = spot(F, r, k, False)
    a, b = (int(W * (1 - 1 / z) / 2), int(H * (1 - 1 / z) / 2))
    for j in range(i, i + k):
        F[j] = np.asarray(Image.fromarray(F[j]).crop((a, b, W - a, H - b)).resize((W, H), Image.BICUBIC))
    return (F, A, i / 30, (i + k) / 30, f"picture {100 * z - 100:.0f}% bigger for {k} frames")


def flicker(F, A, r):
    """every second frame is darker"""
    F = F.copy()
    k = r.randint(8, 16)
    i = spot(F, r, k, False)
    F[i : i + k : 2] = (F[i : i + k : 2] * 0.8).astype(np.uint8)
    return (F, A, i / 30, (i + k) / 30, f"every second frame 20% darker for {k} frames")


def area_vanish(F, A, r):
    """what is in one area disappears for a few frames"""
    F = F.copy()
    H, W = F.shape[1:3]
    k = r.randint(8, 16)
    i = spot(F, r, k, False)
    med = np.median(F[::6], 0)
    d = np.abs(F[i : i + k].astype(np.float32) - med).mean((0, 3))
    h, w = (H // 7, W // 4)
    y, x = max(
        ((y, x) for y in range(H // 10, H - h - H // 10, H // 20) for x in range(0, W - w, W // 16)),
        key=lambda q: d[q[0] : q[0] + h, q[1] : q[1] + w].mean(),
    )
    F[i : i + k, y : y + h, x : x + w] = med[y : y + h, x : x + w].astype(np.uint8)
    return (F, A, i / 30, (i + k) / 30, f"what is in area {x},{y},{w},{h} disappears for {k} frames")


def volume_spike(F, A, r):
    """suddenly much louder"""
    A = A.copy()
    k = int(r.uniform(0.6, 1.2) * SR)
    i = loudspot(A, r, k)
    w = fade(k)
    A[i : i + k] = np.clip(A[i : i + k] * (1 + 3.5 * w), -1, 1)
    return (F, A, i / SR, (i + k) / SR, "13 dB louder, distorted")


def hiss(F, A, r):
    """noise under the sound"""
    A = A.copy()
    k = int(r.uniform(0.6, 1.2) * SR)
    i = loudspot(A, r, k)
    w = fade(k)
    A[i : i + k] += np.random.default_rng(r.randrange(999)).standard_normal(k).astype(np.float32) * 0.03 * w
    return (F, A, i / SR, (i + k) / SR, "hiss under the sound")


def tremolo(F, A, r):
    """the sound chops on and off"""
    A = A.copy()
    k = int(r.uniform(0.6, 1.2) * SR)
    i = loudspot(A, r, k)
    w = fade(k)
    A[i : i + k] *= 1 - 0.75 * w * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 14 * np.arange(k) / SR)))
    return (F, A, i / SR, (i + k) / SR, "sound chops on and off 14 times a second")


PICTURE = (
    flash_frame,
    small_glitch,
    freeze,
    picture_jump,
    skip,
    reverse,
    tint,
    local_freeze,
    speed_change,
    mirror,
    order,
    lowres,
    zoom_pop,
    flicker,
    area_vanish,
)
SOUND = (
    av_shift,
    dropout,
    level_drop,
    foreign_sound,
    pitch,
    muffle,
    stutter,
    reverse_sound,
    small_shift,
    hit_removed,
    echo,
    volume_spike,
    hiss,
    tremolo,
)
