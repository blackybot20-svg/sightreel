"""Probing a file and getting exact source frames out of it."""

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .util import die, run

READERS = threading.BoundedSemaphore(max(2, min(6, os.cpu_count() or 2)))  # so many ffmpegs at once


class Video:
    def __init__(self, path):
        if not os.path.isfile(path):
            die(f"no such file: {path}")
        self.path = os.path.abspath(path)
        j = json.loads(
            run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", self.path])
        )
        vs = [
            s
            for s in j["streams"]
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ]
        self.audio = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
        self.size = os.path.getsize(self.path)
        self.tags = {k: x for part in (*j["streams"], j["format"]) for k, x in part.get("tags", {}).items()}
        st = os.stat(self.path)
        self.key = hashlib.sha1(f"{self.path}{st.st_mtime_ns}{st.st_size}".encode()).hexdigest()[:8]
        if not vs:
            if not self.audio:
                die("no picture and no sound in this file")
            self.vs, self.W, self.H, self.n, self.pts = None, 0, 0, 0, np.zeros(0)
            self.dur = float(j["format"].get("duration") or self.audio.get("duration") or 0) or 1e9
            return
        s = self.vs = vs[0]
        self.sidx = s["index"]
        self.W, self.H = int(s["width"]), int(s["height"])
        sar = s.get("sample_aspect_ratio", "1:1")
        self.rot = next((int(d["rotation"]) for d in s.get("side_data_list", []) if "rotation" in d), 0)
        if abs(self.rot) % 180 == 90:
            self.W, self.H = self.H, self.W
        self.sar = sar if sar not in ("1:1", "0:1", "N/A") else ""
        self.hdr = s.get("color_transfer") in ("arib-std-b67", "smpte2084")
        t0 = float(j["format"].get("start_time") or 0)
        self.badseek = any(k in j["format"].get("format_name", "") for k in ("mpeg", "h264", "hevc", "m4v"))
        out = (
            run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    str(self.sidx),
                    "-show_entries",
                    "packet=pts_time,flags",
                    "-of",
                    "csv=p=0",
                    self.path,
                ]
            )
            .decode()
            .split()
        )
        pts = [
            float(l.split(",")[0]) - t0
            for l in out
            if l.split(",")[0] not in ("N/A", "") and "D" not in l.split(",")[1]
        ]
        if len(pts) < 1:
            n = int(s.get("nb_frames") or 0) or die("can't read frame times from this file")
            a, b = map(int, s["avg_frame_rate"].split("/"))
            pts = [i * b / a for i in range(n)]
        self.pts = np.array(sorted(pts))
        self.n = len(self.pts)
        self.dur = float(j["format"].get("duration") or self.pts[-1])
        gap = np.diff(self.pts) if self.n > 1 else np.array([1 / 30])
        self.dt = float(np.median(gap))
        self.fps = 1 / self.dt if self.dt > 0 else 30.0
        self.vfr = bool(self.n > 2 and (gap.max() - gap.min()) > 0.25 * self.dt)

    def outdir(self, out=None):
        d = out or os.path.join(
            os.environ.get("SIGHTREEL_OUT") or os.path.join(tempfile.gettempdir(), "sightreel"),
            os.path.splitext(os.path.basename(self.path))[0][:40] + "-" + self.key,
        )
        os.makedirs(d, exist_ok=True)
        return d

    def at(self, t):
        """index of the frame on screen at time t"""
        return int(np.clip(np.searchsorted(self.pts, t + 1e-4, "right") - 1, 0, self.n - 1))

    def _vf(self, w, h, crop):
        f = []
        if self.hdr:
            f.append(
                "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable,zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p"
            )
        if crop:
            f.append("crop=%d:%d:%d:%d:exact=1" % (crop[2], crop[3], crop[0], crop[1]))
        f.append(
            f"scale={w}:{h}:flags=area"
            if w < (crop[2] if crop else self.W)
            else f"scale={w}:{h}:flags=lanczos"
        )
        return ",".join(f)

    def stream(self, i0, i1, w, h, crop=None, step=1, deep=False, only=None):
        """yield (index, rgb array) for source frames i0..i1-1, every one or every step-th. deep: 16 bits a colour.
        only: just these frames, sorted, i0 the first of them. the others are decoded but never scaled or sent"""
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        vf = self._vf(w, h, crop)
        ids = only or range(i0, i1, step)
        if only:
            vf = "select=" + "+".join(f"eq(n\\,{i - i0})" for i in only) + "," + vf
        elif step > 1:
            vf = f"select=not(mod(n\\,{step}))," + vf
        if i0 > 0 and self.badseek:  # these containers can't jump exactly, so count frames from the start
            vf = f"trim=start_frame={i0}," + vf
        elif i0 > 0:
            cmd += ["-ss", f"{max(0, (self.pts[i0] + self.pts[i0 - 1]) / 2):.6f}"]
        cmd += [
            "-i",
            self.path,
            "-map",
            f"0:{self.sidx}",
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(ids)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le" if deep else "rgb24",
            "-",
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        kind = np.dtype("<u2") if deep else np.dtype(np.uint8)
        nb, got = w * h * 3 * kind.itemsize, False
        for i in ids:
            b = p.stdout.read(nb)
            if len(b) < nb:
                break
            got = True
            yield i, np.frombuffer(b, kind).reshape(h, w, 3)
        p.stdout.close()
        err = p.stderr.read().decode(errors="replace")
        p.wait()
        if not got:
            die("ffmpeg gave no frames: " + err[-300:])

    def grab(self, idxs, w, h, crop=None):
        """frames at the given indices, exact, in order"""
        idxs = sorted(set(idxs))
        got = {}
        # split where a jump costs less by seeking than by decoding through
        runs, cur = [], [idxs[0]]
        for i in idxs[1:]:
            if self.pts[i] - self.pts[cur[-1]] > 6:
                runs.append(cur)
                cur = [i]
            else:
                cur.append(i)
        runs.append(cur)

        def one(r):
            with READERS:
                if len(r) > 100:  # a long list makes a slow filter
                    want = set(r)
                    return {i: a.copy() for i, a in self.stream(r[0], r[-1] + 1, w, h, crop) if i in want}
                return {i: a.copy() for i, a in self.stream(r[0], r[-1] + 1, w, h, crop, only=r)}

        with ThreadPoolExecutor(4) as ex:
            for d in ex.map(one, runs):
                got.update(d)
        return [(i, got[i]) for i in idxs if i in got]


def parse_crop(v, s):
    if not s:
        return None
    try:
        x, y, w, h = [float(a) for a in s.replace("x", ",").split(",")]
    except ValueError:
        die("crop is x,y,w,h in source pixels (or 0-1 fractions)")
    if max(x, y, w, h) <= 1:
        x, y, w, h = x * v.W, y * v.H, w * v.W, h * v.H
    x, y = int(max(0, min(x, v.W - 8))), int(max(0, min(y, v.H - 8)))
    w, h = int(max(8, min(w, v.W - x))), int(max(8, min(h, v.H - y)))
    return (x, y, w, h)
