"""The film beside the same run seen from straight above."""

import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..util import font
from .body import put
from .moves import words


def picture(mat, size, lo, hi, W, H):
    s = min(W / (hi - lo)[0], H / (hi - lo)[1])
    c = (lo + hi) / 2
    T = np.array([[s, 0, W / 2 - s * c[0]], [0, s, H / 2 - s * c[1]], [0, 0, 1.0]])
    m = cv2.imread(mat)
    q = size[0] / m.shape[1]
    base = cv2.warpPerspective(
        m, T @ np.diag([q, q, 1]), (W, H), flags=cv2.INTER_AREA, borderValue=(24, 20, 18)
    )
    return (base * 0.62 + 70).clip(0, 255).astype(np.uint8), T, s


def film(src, out, mat, size, run, plan=None):
    """run: V (camera), z, every, P, body (points), X, H, t, moves"""
    V, z, P, X, H, t, M = (run[k] for k in ("V", "z", "P", "X", "H", "t", "moves"))
    dt = float(np.median(np.diff(t)))
    MW, MH = 870, 560
    lo, hi = X.min(0) - 220, X.max(0) + 220
    trail, T, s = picture(mat, size, lo, hi, MW, MH)
    b = run["body"]
    mid = np.median(b[:, :2], 0)
    rad = np.percentile(np.linalg.norm(b[:, :2] - mid, axis=1), 92) + 32
    high = float(np.median(-b[:, 2]))
    K = np.array([[V.f / z, 0, V.c[0] / z], [0, V.f / z, V.c[1] / z], [0, 0, 1.0]])

    def to(q):
        return q * s + T[:2, 2]

    def dot(q):
        return tuple(int(v) for v in np.round(q))

    p = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            f"{1 / dt:.4f}",
            "-i",
            "-",
        ]
        + ["-c:v", "libx264", "-crf", "21", "-preset", "veryfast", "-pix_fmt", "yuv420p", out],
        stdin=subprocess.PIPE,
    )
    v = cv2.VideoCapture(src)
    i = k = -1
    big, small, thin = font(20), font(18), font(16)
    while v.grab() and k + 1 < len(P):
        i += 1
        if i % run["every"] or i < run["first"] * run["every"]:
            continue
        k += 1
        f = v.retrieve()[1]
        h, w = f.shape[:2]
        A = np.c_[V.R[k][:, 0], V.R[k][:, 1], V.R[k] @ [0, 0, -high] + V.t[k]]
        W = T @ np.linalg.inv(K @ A)  # what is at the height of the body, seen from straight above
        top = cv2.warpPerspective(f, W, (MW, MH))
        m = np.zeros((MH, MW), np.uint8)
        cv2.circle(m, dot(to(put(P[k], mid[None]))[0]), int(rad * s), 255, -1)
        m &= cv2.warpPerspective(np.full((h, w), 255, np.uint8), W, (MW, MH))
        if k:
            cv2.line(trail, dot(to(X[k - 1])), dot(to(X[k])), (40, 40, 230), 3, cv2.LINE_AA)
        a = cv2.GaussianBlur(m, (0, 0), 2)[..., None] / 255.0
        pic = (trail * (1 - a) + top * a).astype(np.uint8)
        q, u = to(X[k]), np.array([np.cos(H[k]), np.sin(H[k])])
        cv2.arrowedLine(pic, dot(q), dot(q + u * (95 * s + 20)), (0, 0, 255), 4, cv2.LINE_AA, tipLength=0.28)
        cv2.circle(pic, dot(q), 5, (0, 0, 255), -1, cv2.LINE_AA)
        seen = [r for r in np.c_[X[: k + 1 : 2], np.zeros(k // 2 + 1)] if (V.R[k] @ r + V.t[k])[2] > 50]
        if len(seen) > 1:
            cv2.polylines(
                f,
                [(V.film(k, np.array(seen)) / z).astype(np.int32)],
                False,
                (40, 40, 230),
                max(3, w // 200),
                cv2.LINE_AA,
            )
        r = min(380 / w, 720 / h)
        g = cv2.resize(f, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
        page = np.full((720, 1280, 3), (28, 24, 22), np.uint8)
        y = (720 - g.shape[0]) // 2
        page[y : y + g.shape[0], : g.shape[1]] = g
        page[20 : 20 + MH, 395 : 395 + MW] = pic
        im = Image.fromarray(page[:, :, ::-1])
        d = ImageDraw.Draw(im)
        now = t[k]
        d.text((400, 590), f"{now:5.1f} s", font=big, fill=(205, 205, 210))
        done = [(j, r) for j, r in enumerate(M) if r["start"] <= now]
        for row, (j, r) in enumerate(done[-4:]):
            over = now >= r["end"] - 0.15
            text = f"{j + 1:2d}  " + (words(r) if over else "...")
            if over and plan and plan.get(j) is not None:
                text += f"   (asked for {plan[j]:g})"
            d.text(
                (400, 618 + 24 * row),
                text,
                font=small,
                fill=(255, 214, 90) if row == len(done[-4:]) - 1 else (170, 170, 180),
            )
        d.text((930, 592), "the film, seen from straight above", font=thin, fill=(150, 150, 160))
        p.stdin.write(np.asarray(im)[:, :, ::-1].tobytes())
    p.stdin.close()
    p.wait()


def still(out, mat, size, X, H, M, other=None):
    """the whole run on one picture, each move numbered"""
    allx = X if other is None else np.r_[X, other]
    pic, T, s = picture(mat, size, allx.min(0) - 160, allx.max(0) + 160, 1400, 800)

    def to(q):
        return q * s + T[:2, 2]

    if other is not None:
        cv2.polylines(pic, [to(other).astype(np.int32)], False, (200, 130, 30), 4, cv2.LINE_AA)
    cv2.polylines(pic, [to(X).astype(np.int32)], False, (40, 40, 230), 4, cv2.LINE_AA)
    im = Image.fromarray(pic[:, :, ::-1])
    d = ImageDraw.Draw(im)
    for j, m in enumerate(M):
        k = int(np.argmin(abs(np.asarray(m["at"]) - np.arange(len(X)))))
        q = to(X[k]) + (np.array([14, -14]) if m["kind"] == "turn" else np.array([-14, 10]))
        d.ellipse([q[0] - 13, q[1] - 13, q[0] + 13, q[1] + 13], fill=(20, 24, 40))
        d.text((q[0], q[1]), str(j + 1), font=font(15), fill=(255, 214, 90), anchor="mm")
    im.save(out)
