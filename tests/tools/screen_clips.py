"""Makes screen recordings of a player, and ordinary clips that must not be taken for one. Every right answer is known.

python tests/tools/screen_clips.py FOLDER    writes the whole set and truth.json, then scores sightreel on it"""

import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw


def texture(w, h, seed, cell=6, lo=30, hi=225):
    r = np.random.default_rng(seed)
    a = Image.fromarray(r.integers(lo, hi, (h // cell + 2, w // cell + 2, 3), np.uint8))
    return np.asarray(a.resize((w, h), Image.BICUBIC))


class Film:
    """the video that is played: frame n of it. busy: a camera on the move, with cuts. talk: only a figure moves before a still
    wall. slow: a slow pan"""

    def __init__(self, w, h, kind, seed=1):
        self.w, self.h, self.kind = w, h, kind
        self.big = [texture(w + 700, h, seed + q, 14 if kind == "busy" else 30) for q in range(3)]
        yy, xx = np.mgrid[:h, :w]
        self.xx, self.yy = xx, yy
        self.head = texture(w, h, seed + 9, 10, 90, 250)

    def frame(self, n, fps):
        t = n / fps
        if self.kind == "busy":
            q = int(t / 1.3)
            x = int((t % 1.3) * 260) + 20
            return self.big[q % 3][:, x : x + self.w]
        if self.kind == "slow":
            x = int(t * 60)
            return self.big[0][:, x : x + self.w]
        a = self.big[1][:, : self.w].copy()
        cx = self.w * (0.5 + 0.1 * np.sin(2.1 * t))
        cy = self.h * (0.55 + 0.05 * np.sin(5 * t))
        m = ((self.xx - cx) / (0.17 * self.w)) ** 2 + ((self.yy - cy) / (0.33 * self.h)) ** 2 < 1
        dx, dy = int(cx), int(cy)
        a[m] = np.roll(self.head, (dy, dx), (0, 1))[m]
        return a


def screen(W, H, box, seed=0, dark=False):
    """a still page round the player: bars, lines of text, small pictures"""
    bg, ink = ((18, 18, 18), (225, 225, 225)) if dark else ((250, 250, 250), (40, 40, 40))
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(seed)
    x, y, w, h = box
    d.rectangle((0, 0, W, int(0.03 * H)), fill=(60, 64, 72) if W > H else bg)
    rows = [(20, W - 20, y + h + int(0.05 * H), H)]
    if W > H:
        rows = [(x, x + w, y + h + int(0.07 * H), H), (x + w + 40, W - 20, y, H)]
    for a, b, p, q in rows:
        z = p
        while z < q - 40:
            if r.random() < 0.25 and b - a > 120:
                e = min(110, q - z - 10)
                im.paste(Image.fromarray(texture(150, max(8, e), int(z), 12)), (a, z))
                z += e + 14
            u = a
            while u < b - 60:
                n = int(r.integers(14, 70))
                d.rectangle((u, z, min(b, u + n), z + 14), fill=ink)
                u += n + 12
            z += 34
    return np.asarray(im).copy()


def record(
    path,
    W,
    H,
    box,
    film,
    fps,
    rate,
    seconds,
    uneven=True,
    tags=(),
    dark=False,
    ui=0.4,
    only_new=False,
    freeze=None,
    bar=True,
):
    """film at fps, played in box, recorded at rate. ui: seconds at both ends in which the whole screen slides.
    only_new: the recorder writes a frame only when the screen changes, as phones do.
    freeze: (from, to) seconds in which the film itself stands still. bar: a progress bar and a clock run along"""
    n = int(seconds * rate)
    k = np.arange(n)
    # a clock that is never quite on the beat, and that loses a frame now and then
    wob = lambda q: 0.32 / rate * np.sin(q * 2.399) + (np.floor(q / 37) + np.floor(q / 53)) / rate
    t = k / rate + (wob(k) if uneven else 0)
    expr = (
        f"(N/{rate}"
        + (f"+{0.32 / rate}*sin(N*2.399)+(floor(N/37)+floor(N/53))/{rate}" if uneven else "")
        + ")/TB"
    )
    x, y, w, h = box

    def film_frame(s):
        z = s + 0.007
        if freeze:
            z = z if z < freeze[0] else max(freeze[0], z - (freeze[1] - freeze[0]))
        return int(z * fps)

    shown = [film_frame(s) for s in t]
    stay = [i for i in range(n) if i == 0 or shown[i] != shown[i - 1]] if only_new else []
    drop = ",select='" + "+".join(f"eq(n,{i})" for i in stay) + "'" if stay else ""
    base = screen(W, H, box, dark=dark)
    out = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(rate),
    ]
    out += [
        "-i",
        "-",
        "-vf",
        f"settb=1/90000,setpts='{expr}'{drop}",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1:90000",
    ]
    for q in tags:
        out += ["-metadata", q]
    out += ["-movflags", "use_metadata_tags", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    out += ["-pix_fmt", "yuv420p", path]
    p = subprocess.Popen(out, stdin=subprocess.PIPE)
    low = y + h + int(0.012 * H)
    for s, i in zip(t, shown):
        a = base.copy()
        a[y : y + h, x : x + w] = film.frame(i, fps)
        if bar:
            end = x + int(w * (0.1 + 0.6 * s / seconds))
            a[low : low + 6, x : x + w] = 150
            a[low : low + 6, x:end] = (230, 30, 30)
            a[low - 6 : low + 12, max(x, end - 9) : end + 9] = (230, 30, 30)
            d = Image.new("RGB", (120, 24), (90, 90, 90))
            ImageDraw.Draw(d).text(
                (6, 4), f"{int(s) // 60}:{int(s) % 60:02d}.{int(s * 10) % 10}", fill=(255, 255, 255)
            )
            d = np.asarray(d)[: max(8, H // 40)]
            a[4 : 4 + len(d), 30 : 30 + d.shape[1]] = d
        if ui and (s < ui or s > seconds - ui):
            a = np.roll(a, int(H * 0.5 * (1 - min(s, seconds - s) / ui)), 0)
        p.stdin.write(a.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")


def write(path, frames, w, h, rate, extra=(), vf=None):
    out = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(rate),
    ]
    out += ["-i", "-"] + (["-vf", vf, "-fps_mode", "passthrough", "-enc_time_base", "1:90000"] if vf else [])
    out += [*extra, "-movflags", "use_metadata_tags", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    p = subprocess.Popen([*out, "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for a in frames:
        p.stdin.write(np.ascontiguousarray(a).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")


SHAKY = "settb=1/90000,setpts='(N/30+0.009*sin(N*2.399))/TB'"  # frame times of a phone camera in poor light


def recordings(folder, seconds=6):
    """(path, box, rate of the film inside)"""
    k = 0
    for fps in (24, 25, 30):
        for rate in (60, 30):
            for place in ("phone", "computer"):
                for kind in ("busy", "talk"):
                    W, H, box = (
                        (1170, 2532, (0, 300, 1170, 658))
                        if place == "phone"
                        else (1920, 1080, (120, 140, 1280, 720))
                    )
                    path = os.path.join(folder, f"rec{k:02d}-{place}-{fps}in{rate}-{kind}.mp4")
                    if not os.path.exists(path):
                        record(path, W, H, box, Film(*box[2:], kind, k), fps, rate, seconds, dark=k % 3 == 0)
                    k += 1
                    yield path, box, fps
    # recorders that write only new pictures, with the names that they give
    for name, W, H, box, fps in (
        ("RPReplay_Final1735468800.mp4", 1170, 2532, (0, 300, 1170, 658), 24),
        ("ScreenRecording_12-29-2026 10-20-30_1.mov", 1180, 2556, (0, 300, 1180, 664), 30),
        ("Screen Recording 2026-12-29 at 10.20.30.mov", 1920, 1080, (120, 140, 1280, 720), 25),
        ("Screen_Recording_20261229_102030_YouTube.mp4", 1080, 2340, (0, 160, 1080, 608), 24),
    ):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            record(path, W, H, box, Film(*box[2:], "busy", k), fps, 60, seconds, only_new=True)
        k += 1
        yield path, box, fps


def ordinary(folder, seconds=6):
    """(path) of clips that are no recordings of a screen"""
    n = lambda fps: range(int(seconds * fps))
    out = lambda name: os.path.join(folder, name)
    todo = {}
    slides = [texture(1920, 1080, q, 40) for q in range(5)]
    todo["slides.mp4"] = lambda p: write(p, (slides[i // 40 % 5] for i in n(30)), 1920, 1080, 30)
    pick = [0, 0, 1, 2, 2, 2, 3, 4]
    todo["slides-uneven.mp4"] = lambda p: write(
        p, (slides[q] for q in pick), 1920, 1080, 1, vf="settb=1/90000,setpts='(N+0.4*sin(N*3))/TB'"
    )

    def film(w, h, bar, fps, grain=6, kind="busy"):
        f, r = Film(w, h - 2 * bar, kind, 5), np.random.default_rng(0)
        g = [r.normal(0, grain, (h - 2 * bar, w, 1)) for _ in range(5)]
        for i in n(fps):
            a = np.zeros((h, w, 3), np.uint8)
            a[bar : h - bar] = np.clip(f.frame(i, fps) + g[i % 5], 0, 255)
            yield a

    todo["film-bars.mp4"] = lambda p: write(p, film(1920, 1080, 138, 24), 1920, 1080, 24)
    todo["film-bars-uneven.mp4"] = lambda p: write(p, film(1920, 1080, 138, 30), 1920, 1080, 30, vf=SHAKY)
    todo["film-bars-computer-size.mp4"] = lambda p: write(p, film(1440, 900, 140, 24), 1440, 900, 24)

    def logo(w, h, fps):
        mark = texture(150, 60, 3, 5)
        for a in film(w, h, 0, fps, 2, "slow"):
            a[30:90, w - 190 : w - 40] = mark
            yield a

    todo["logo.mp4"] = lambda p: write(p, logo(1920, 1080, 30), 1920, 1080, 30)
    todo["logo-uneven.mp4"] = lambda p: write(p, logo(1280, 720, 30), 1280, 720, 30, vf=SHAKY)

    def hand(w, h):
        f = Film(w, h, "slow", 7)
        r = np.random.default_rng(1)
        g = [r.normal(0, 5, (h, w, 1)) for _ in range(5)]
        for i in n(30):
            a = np.roll(f.frame(i, 30), int(6 * np.sin(i / 7)), 0)
            yield np.clip(a + g[i % 5], 0, 255).astype(np.uint8)

    phone = [
        "-metadata",
        "com.apple.quicktime.model=iPhone 15",
        "-metadata",
        "com.apple.quicktime.make=Apple",
    ]
    todo["camera.mov"] = lambda p: write(p, hand(1080, 1920), 1080, 1920, 30, phone, SHAKY)
    todo["camera-tall.mp4"] = lambda p: write(p, hand(1080, 2340), 1080, 2340, 30, (), SHAKY)

    def reel(fps, rate, kind="busy"):
        box = (60, 520, 960, 540)
        f = Film(*box[2:], kind, 11)
        base = screen(1080, 1920, box, 4)
        for i in n(rate):
            a = base.copy()
            a[520:1060, 60:1020] = f.frame(int(i * fps / rate + 0.01), fps)
            yield a

    todo["reel-still-frame.mp4"] = lambda p: write(p, reel(30, 30), 1080, 1920, 30)
    todo["reel-still-frame-24in30.mp4"] = lambda p: write(p, reel(24, 30), 1080, 1920, 30)
    todo["reel-still-frame-uneven.mp4"] = lambda p: write(p, reel(30, 30, "talk"), 1080, 1920, 30, vf=SHAKY)
    for name, make in todo.items():
        if not os.path.exists(out(name)):
            make(out(name))
        yield out(name)
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(here, "..", "..", "examples", "pen-puzzle.mp4")  # a real camera


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def main(folder):
    from sightreel.screen import recording
    from sightreel.video import Video

    os.makedirs(folder, exist_ok=True)
    found = boxes = rates = total = 0
    truth = {}
    for path, box, fps in recordings(folder):
        r = recording(Video(path))
        total += 1
        truth[os.path.basename(path)] = dict(box=box, rate=fps)
        fit = overlap(r["box"], box) if r and r["box"] else 0
        found += bool(r)
        boxes += fit > 0.95
        rates += bool(r and r["rate"] and abs(r["rate"] - fps) < 0.3)
        print(os.path.basename(path), f"box fit {fit:.3f}", r)
    wrong = n = 0
    for path in ordinary(folder):
        r = recording(Video(path))
        n += 1
        wrong += bool(r)
        print(os.path.basename(path), r)
    with open(os.path.join(folder, "truth.json"), "w") as f:
        json.dump(truth, f)
    print(
        f"recordings told: {found} of {total}, box right: {boxes}, rate right: {rates}. false alarms: {wrong} of {n}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
