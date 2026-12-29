"""Practice clips for hidden order: a drawn deck is fanned face up, turned over, split, riffled and cut.

python card_clips.py LEVEL OUT.mp4 --seed 7 [--key KEY.json]

The order comes out of the simulation, so the right answer is known. LEVEL is a name in LEVELS below.
The faces are plain: rank and suit in the corner. Everything is drawn here, nothing is copied."""

import argparse
import json
import math
import os
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H = 1280, 720
DECK = [r + s for s in "SHCD" for r in "A 2 3 4 5 6 7 8 9 10 J Q K".split()]
MARK = dict(S="♠", H="♥", C="♣", D="♦")
SR = 44100
# thick: px of one card's edge; fall: cards a second; woven: seconds the riffled deck stands still before the push
LEVELS = {
    "easy": dict(fps=60, thick=3.4, fall=20, riffles=1, cuts=1, fan=2.4, woven=0.9, flash=1, shake=0, noise=2, crf=19, tight=0.2),
    "medium": dict(fps=60, thick=2.8, fall=30, riffles=2, cuts=1, fan=1.8, woven=0.5, flash=1, shake=2, noise=3, crf=21, tight=0.35),
    "nofaces": dict(fps=60, thick=2.8, fall=30, riffles=2, cuts=1, fan=1.6, woven=0.5, flash=0, shake=2, noise=3, crf=21, tight=0.35),
    "hard": dict(fps=30, thick=2.2, fall=42, riffles=2, cuts=1, fan=1.2, woven=0.2, flash=1, shake=3, noise=4, crf=23, tight=0.5),
    "covered": dict(fps=60, thick=2.8, fall=26, riffles=2, cuts=1, fan=1.6, woven=0.3, flash=1, shake=2, noise=3, crf=21, tight=0.35, hand=1),
    "messy": dict(fps=60, thick=2.8, fall=32, riffles=2, cuts=1, fan=1.6, woven=0.3, flash=1, shake=3, noise=4, crf=22, tight=0.4, mess=1),
    "blur": dict(fps=30, thick=1.7, fall=60, riffles=2, cuts=2, fan=0.8, woven=0.08, flash=0, shake=4, noise=6, crf=26, tight=0.6),
}  # fmt: skip


def riffle(rng, n, sticky=0.75):
    """how the cards fall, from the bottom: True = from the left packet. a side goes on or changes, like in a hand"""
    left = int(round(rng.normal(n / 2, 1.8)))
    left = max(n // 3, min(2 * n // 3, left))
    a, b, side, out = left, n - left, rng.random() < 0.5, []
    while a + b:
        p = a / (a + b)
        if out:  # a clump goes on a little less often than chance: hands alternate
            p = p * sticky if out[-1] else 1 - (1 - p) * sticky
        side = (rng.random() < p and a > 0) or b == 0
        out.append(side)
        a, b = a - side, b - (not side)
    return left, np.array(out)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


class Film:
    """the pictures one after another, with the camera's shake, motion blur and noise put on"""

    def __init__(self, path, lv, rng):
        self.lv, self.rng, self.n, self.fps = lv, rng, 0, lv["fps"]
        self.clicks, self.path = [], path
        self.tmp = tempfile.mkdtemp()
        f = rng.normal(0, 1, (H // 3 + 20, W // 3 + 20))
        f = np.asarray(
            Image.fromarray((f * 20 + 128).clip(0, 255).astype(np.uint8)).resize((W + 60, H + 60)), np.float32
        )
        self.felt = np.array([38, 92, 66], np.float32) * (1 + (f[..., None] - 128) / 500)
        self.ph = rng.random(4) * 6
        cmd = f"ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {self.fps} -i - -c:v libx264 -preset veryfast -threads 2 -crf {lv['crf']} -pix_fmt yuv420p {self.tmp}/v.mp4"
        self.p = subprocess.Popen(cmd.split(), stdin=subprocess.PIPE)

    @property
    def t(self):
        return self.n / self.fps

    def shake(self, t):
        a, p = self.lv["shake"], self.ph
        return (
            a * (math.sin(2.1 * t + p[0]) + 0.5 * math.sin(5.3 * t + p[1])),
            a * 0.7 * (math.sin(1.7 * t + p[2]) + 0.4 * math.sin(6.1 * t + p[3])),
        )

    def table(self, dx, dy):
        x, y = 30 + int(round(dx)), 30 + int(round(dy))
        return self.felt[y : y + H, x : x + W].copy()

    def show(self, draw, seconds, sub=2):
        """draw(u, table, dx, dy) for u in 0..1 over the given time"""
        n = max(1, int(round(seconds * self.fps)))
        for i in range(n):
            acc = 0
            for k in range(sub):
                t = self.t + 0.5 * k / sub / self.fps
                dx, dy = self.shake(t)
                acc = acc + draw(min(1, (i + 0.5 * k / sub) / max(1, n - 1)), self.table(-dx, -dy), dx, dy)
            f = acc / sub + self.rng.normal(0, self.lv["noise"], (H, W, 1)).astype(np.float32)
            self.p.stdin.write(f.clip(0, 255).astype(np.uint8).tobytes())
            self.n += 1

    def end(self):
        self.p.stdin.close()
        self.p.wait()
        x = self.rng.normal(0, 0.002, int(self.t * SR) + SR // 10)
        for t, a in self.clicks:
            i, n = int(t * SR), int(0.012 * SR)
            c = self.rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.0025 * SR)) * a
            x[i : i + n] += c[: len(x[i : i + n])]
        with wave.open(self.tmp + "/a.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((x.clip(-1, 1) * 32767).astype(np.int16).tobytes())
        cmd = f"ffmpeg -y -v error -i {self.tmp}/v.mp4 -i {self.tmp}/a.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 160k -shortest"
        subprocess.run([*cmd.split(), self.path], check=True)


def face(card, w=110, h=158, idx=20):
    """a plain card face: rank over suit in the corners"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 7, fill=(246, 245, 240), outline=(120, 120, 120))
    col = (190, 25, 35) if card[-1] in "HD" else (20, 20, 25)
    f = ImageFont.truetype(FONT, idx if len(card) == 2 else int(idx * 0.8))
    g = ImageFont.truetype(FONT, idx)
    for _ in range(2):
        d.text((3 + idx * 0.4, 5 + idx * 0.5), card[:-1], font=f, fill=col, anchor="mm")
        d.text((3 + idx * 0.4, 5 + idx * 1.5), MARK[card[-1]], font=g, fill=col, anchor="mm")
        im = im.transpose(Image.ROTATE_180)
        d = ImageDraw.Draw(im)
    d.text((w / 2, h / 2), MARK[card[-1]], font=ImageFont.truetype(FONT, 44), fill=col, anchor="mm")
    return im


def paste(a, im, x, y):
    """a small picture with see-through parts laid on the frame, middle at x, y"""
    x0, y0 = int(round(x - im.width / 2)), int(round(y - im.height / 2))
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(W, x0 + im.width), min(H, y0 + im.height)
    if x2 <= x1 or y2 <= y1:
        return
    q = np.asarray(im, np.float32)[y1 - y0 : y2 - y0, x1 - x0 : x2 - x0]
    m = q[..., 3:] / 255
    a[y1:y2, x1:x2] = a[y1:y2, x1:x2] * (1 - m) + q[..., :3] * m


def fan(film, order, rng):
    """the deck spread face up, first card of `order` leftmost, then closed and turned over"""
    n, S = len(order), 2
    gap = 1 + film.lv["tight"] * rng.normal(0, 1, n).clip(-1.6, 1.6)
    at = np.concatenate([[0], np.cumsum(gap[:-1].clip(0.12))])
    at = at / at[-1] - 0.5
    R, spread = 1500, math.radians(38)
    pics = [face(c, 110 * S, 158 * S, 20 * S) for c in order]

    small = [p.reduce(S) for p in pics]

    def cards(open_, dx, dy, S=1):
        im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
        for p, u in zip(pics if S > 1 else small, at):
            a = u * spread * open_
            q = p.rotate(-math.degrees(a), Image.BICUBIC, expand=True)
            x, y = W / 2 + R * math.sin(a) + dx, 360 + R * (1 - math.cos(a)) + dy
            im.alpha_composite(q, (max(0, int(x * S - q.width / 2)), max(0, int(y * S - q.height / 2))))
        return im.reduce(S) if S > 1 else im

    wide = cards(1, 0, 0, S)

    def opening(u, a, dx, dy):
        paste(a, cards(0.02 + 0.98 * ease(u), dx, dy), W / 2, H / 2)
        return a

    def still(u, a, dx, dy):
        paste(a, wide.transform(wide.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), Image.BICUBIC), W / 2, H / 2)
        return a

    back = Image.new("RGBA", (110, 158), (0, 0, 0, 0))
    d = ImageDraw.Draw(back)
    d.rounded_rectangle((0, 0, 109, 157), 7, fill=(40, 62, 140), outline=(235, 235, 235), width=5)
    last = pics[-1].reduce(S)

    def turn(u, a, dx, dy):
        c = math.cos(math.pi * ease(u))
        im = (last if c > 0 else back).resize((max(2, int(110 * abs(c))), 158), Image.BICUBIC)
        paste(a, im, W / 2 + dx, 360 + dy)
        return a

    film.show(turn, 0.01)
    film.show(opening, 0.6, sub=1)
    film.show(still, film.lv["fan"], sub=1)
    film.show(lambda u, *k: opening(1 - u, *k), 0.5, sub=1)
    film.show(turn, 0.5)


class Pile:
    """the deck from the side: every card is a thin curve from its outer end to its inner end"""

    def __init__(self, film, n, rng):
        self.film, self.n, self.rng, self.t = film, n, rng, film.lv["thick"]
        self.cx, self.y0, self.L, self.over = W / 2, 560, 300 * self.t, 42 * self.t
        self.shade = rng.uniform(196, 244, n)
        self.xs = np.arange(W, dtype=np.float32)
        self.hands = []

    def flat(self, x=None):
        """the squared deck: x0, x1, y0, y1 for the card at each level from the bottom"""
        x = self.cx if x is None else x
        lev = np.arange(self.n) * self.t
        return np.stack([np.full(self.n, x - self.L / 2), np.full(self.n, x + self.L / 2), lev, lev], 1)

    def draw(self, P, a, dx, dy, faces=(), hand=None):
        """P: one row for each card: x0, x1 (its ends), y0, y1 (their heights). y is up from the table"""
        x = self.xs[None] - dx
        x0, x1, h0, h1 = (P[:, k : k + 1] for k in range(4))
        u = ((x - x0) / (x1 - x0)).clip(0, 1)
        u = np.where(h1 > h0 + 0.01, u, 1 - u)
        hi, lo = np.maximum(h0, h1), np.minimum(h0, h1)
        y = self.y0 + dy - (lo + (hi - lo) * u**2.2) - self.t / 2
        on = (x >= x0) & (x <= x1)
        half = 0.39 * self.t
        r0 = np.floor(y - half).astype(np.int32)
        cols = np.broadcast_to(np.arange(W, dtype=np.int32), y.shape)
        sh = np.broadcast_to(self.shade[:, None].astype(np.float32), y.shape)
        at, much, light = [], [], []
        for k in range(int(2 * half) + 3):
            r = r0 + k
            c = (np.minimum(r + 1, y + half) - np.maximum(r, y - half)).clip(0, 1) * on
            ok = (c > 0) & (r >= 0) & (r < H)
            c = c[ok]
            at.append(r[ok] * W + cols[ok])
            much.append(c)
            light.append(c * sh[ok])
        at = np.concatenate(at)
        cov, col = (
            np.bincount(at, np.concatenate(q), H * W).reshape(H, W).astype(np.float32) for q in (much, light)
        )
        # the dark between cards that lie close; wide gaps let the table show through
        ys = np.where(on, y, np.inf)
        ys = np.sort(ys, 0)
        near = np.isfinite(ys[1:]) & (np.diff(np.where(np.isfinite(ys), ys, 1e6), axis=0) < 7 * self.t)
        i, j = np.nonzero(near)
        dark = np.bincount(ys[i, j].astype(int).clip(0, H) * W + j, minlength=(H + 1) * W)
        dark = dark - np.bincount(ys[i + 1, j].astype(int).clip(0, H) * W + j, minlength=(H + 1) * W)
        rows = np.nonzero(cov.any(1))[0]
        r = slice(rows[0], rows[-1] + 1)
        dark = np.cumsum(dark.reshape(H + 1, W), 0)[r].clip(0, 1)[..., None].astype(np.float32)
        b = a[r] * (1 - dark) + dark * np.array([62, 58, 56], np.float32)
        k = cov[r].clip(0, 1)[..., None]
        tint = np.array([1, 0.985, 0.95], np.float32)
        a[r] = b * (1 - k) + (col[r] / np.maximum(cov[r], 1e-3))[..., None] * tint * k
        # the top card's back, seen a little from above
        up = np.where(np.isfinite(ys[0]), ys[0], -1)
        for c in np.nonzero(up > 12)[0]:
            e = int(up[c] - half)
            a[max(0, e - 9) : e, c] = (52, 74, 150)
        for im, fx, fy in faces:
            paste(a, im, fx + dx, fy + dy)
        if hand:
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            for q in hand:
                x, y, w, h = q
                d.rounded_rectangle(
                    (x - w + dx, y - h + dy, x + w + dx, y + h + dy), min(w, h), fill=(205, 158, 130, 255)
                )
            paste(a, im.filter(ImageFilter.GaussianBlur(1.5)), W / 2, H / 2)
        return a

    def go(self, P, Q, seconds, arc=0, faces=None, hand=None):
        """move every card from P to Q. arc: how high it is lifted on the way (one number per card)"""

        def f(u, a, dx, dy):
            q = P + (Q - P) * ease(u)
            q[:, 2:] += np.asarray(arc).reshape(-1, 1) * math.sin(math.pi * u) if np.ndim(arc) else 0
            h = hand(u) if callable(hand) else hand
            return self.draw(q, a, dx, dy, faces(u, q) if faces else (), h)

        self.film.show(f, seconds)

    def hold(self, P, seconds, hand=None):
        self.film.show(lambda u, a, dx, dy: self.draw(P, a, dx, dy, hand=hand), seconds, sub=1)

    def flash(self, card, up, x):
        """the bottom card of a lifted packet, seen for a moment in the middle of the lift"""
        im = face(card, 120, 170, 30).rotate(self.rng.uniform(-14, 14), Image.BICUBIC, expand=True)

        def faces(u, q):
            if not 0.34 < u < 0.66:
                return []
            low = q[up, 2:].min()
            s = max(0.25, math.sin((u - 0.34) / 0.32 * math.pi)) ** 0.7
            z = im.resize((im.width, max(2, int(im.height * s))), Image.BICUBIC)
            return [(z, (q[up, 0] + q[up, 1]).mean() / 2 + x, self.y0 - low + z.height / 2 + 3)]

        return faces

    def riffle(self, deck):
        """deck: cards from the bottom. gives the new deck and what happened"""
        rng, n, t, lv = self.rng, self.n, self.t, self.film.lv
        top_right = rng.random() < 0.5
        k, falls = riffle(rng, n)  # k = cards in the left packet
        ntop = n - k if top_right else k
        nbot = n - ntop
        up = np.arange(n) >= nbot  # which cards, by level, are the top packet
        left = ~up if top_right else up
        own = np.where(up, np.arange(n) - nbot, np.arange(n))  # level inside its packet
        flat = self.flat()
        inner = self.over / 2
        ends = rng.normal(0, 1.5 * t, n)
        far = 70 * t * 0.3
        side = np.stack(
            [
                np.where(left, self.cx - far - self.L, self.cx + far),
                np.where(left, self.cx - far, self.cx + far + self.L),
                own * t,
                own * t,
            ],
            1,
        ).astype(float)
        start = self.film.t
        f = self.flash(deck[nbot], up, 60 * (1 if top_right else -1)) if lv["flash"] else None
        # the top packet goes up first and lands beside the other one
        self.go(flat, side, 0.9, arc=np.where(up, 62 * t, 0), faces=f)
        self.hold(side, 0.35)
        held = side.copy()
        held[:, 0] = np.where(left, self.cx + inner - self.L, self.cx - inner + ends)
        held[:, 1] = np.where(left, self.cx + inner + ends, self.cx - inner + self.L)
        lift = 34 * t + own * t
        held[:, 2] = np.where(left, own * t, lift)
        held[:, 3] = np.where(left, lift, own * t)
        hand = None
        if lv.get("hand"):
            hand = [(self.cx, self.y0 + 4 * t, 150 * t, 26 * t)]
        self.go(
            side,
            held,
            0.45,
            hand=lambda u: hand and [(self.cx, self.y0 + 4 * t + (1 - ease(u)) * 300, 150 * t, 26 * t)],
        )
        # the fall
        lev = np.zeros(n)
        il, ir = list(np.nonzero(left)[0]), list(np.nonzero(~left)[0])
        seq = [il.pop(0) if s else ir.pop(0) for s in falls]
        spring = np.cumsum(t * (1 + rng.exponential(0.4 if lv.get("mess") else 0.16, n)))
        lev[seq] = spring - spring[0]
        same = np.concatenate([[False], falls[1:] == falls[:-1]])
        gap = rng.gamma(6, 1 / 6, n) * np.where(same, 0.75, 1.15)
        when = np.cumsum(gap)
        when = (when - when[0]) / lv["fall"] * (n / when[-1])
        rel = np.zeros(n)
        rel[seq] = when
        drop = 0.045
        total = when[-1] + drop + 0.03
        for q in when:
            self.film.clicks.append((self.film.t + q + drop, rng.uniform(0.05, 0.2)))
        fell, film_ph = self.film.t, self.film.ph

        def falling(u, a, dx, dy):
            now = u * total
            v = ((now - rel) / drop).clip(0, 1) ** 1.6
            P = held.copy()
            if lv.get("mess"):  # the thumbs give way and bend back, not the same on both sides
                for s, q in ((left, 0), (~left, 2)):
                    give = 3 * t * math.sin(5 * now + film_ph[q]) + 1.5 * t * math.sin(
                        13 * now + film_ph[q + 1]
                    )
                    P[s, 3 if q == 0 else 2] += give * (0.5 + own[s] / n)
            col = np.where(left, 3, 2)
            r = np.arange(n)
            P[r, col] = P[r, col] * (1 - v) + lev * v
            return self.draw(P, a, dx, dy, hand=hand)

        self.film.show(falling, total, sub=3)
        done = held.copy()
        done[np.arange(n), np.where(left, 3, 2)] = lev
        still = self.film.t
        self.hold(done, lv["woven"], hand)
        pushed = self.film.t
        new = [deck[i] for i in seq]
        shade = self.shade[seq]
        flat2 = self.flat()[np.argsort(seq)]
        self.go(
            done,
            flat2,
            0.4,
            hand=lambda u: hand and [(self.cx, self.y0 + 4 * t + ease(u * 1.6 - 0.6) * 300, 150 * t, 26 * t)],
        )
        self.shade = shade
        self.hold(self.flat(), 0.3)
        runs, last = [], None
        for s in falls:
            if s == last:
                runs[-1][1] += 1
            else:
                runs.append(["L" if s else "R", 1])
            last = s
        what = dict(
            riffle=" ".join(f"{s}{c}" for s, c in runs),
            top_packet="R" if top_right else "L",
            top_count=int(ntop),
            face=deck[nbot],
            times=[round(q, 2) for q in (start, fell, still, pushed)],
        )
        return new, what

    def cut(self, deck):
        """a packet off the top is laid beside, then the rest goes on it"""
        rng, n, t = self.rng, self.n, self.t
        c = int(rng.integers(n // 5, 4 * n // 5))
        up = np.arange(n) >= n - c
        own = np.where(up, np.arange(n) - (n - c), np.arange(n))
        d = rng.choice([-1, 1]) * 0.56 * self.L
        P = self.flat()
        Q = P.copy()
        Q[:, :2] += np.where(up, d, -d * 0.4)[:, None]
        Q[:, 2:] = own[:, None] * t
        start = self.film.t
        f = self.flash(deck[n - c], up, 0) if self.film.lv["flash"] else None
        self.go(P, Q, 0.7, arc=np.where(up, 60 * t, 0), faces=f)
        self.hold(Q, 0.4)
        order = np.concatenate([np.nonzero(up)[0], np.nonzero(~up)[0]])
        R = self.flat()[np.argsort(order)]
        self.go(Q, R, 0.6, arc=np.where(up, 0, 60 * t))
        self.shade = self.shade[order]
        self.hold(self.flat(), 0.3)
        return [deck[i] for i in order], dict(cut=c, face=deck[n - c], times=[round(start, 2)])


def make(level, path, seed, cards=52):
    """film one clip. gives the key: what happened and the last order, top first"""
    lv = LEVELS[level]
    rng = np.random.default_rng(seed)
    film = Film(path, lv, rng)
    top_first = [DECK[i] for i in rng.permutation(52)[:cards]]
    fan(film, top_first, rng)
    pile = Pile(film, cards, rng)
    pile.hold(pile.flat(), 0.5)
    deck, steps = top_first[::-1], []
    for _ in range(lv["riffles"]):
        deck, what = pile.riffle(deck)
        steps.append(what)
    for _ in range(lv["cuts"]):
        deck, what = pile.cut(deck)
        steps.append(what)
    pile.hold(pile.flat(), 0.6)
    film.end()
    ask = sorted(int(q) for q in rng.permutation(cards)[:8] + 1)
    final = deck[::-1]
    return dict(
        level=level,
        seed=seed,
        start=top_first,
        steps=steps,
        ask=ask,
        answer={k: final[k - 1] for k in ask},
        final=final,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("level", choices=LEVELS)
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--key")
    a = p.parse_args()
    key = make(a.level, a.out, a.seed)
    with open(a.key or os.path.splitext(a.out)[0] + ".key.json", "w") as f:
        json.dump(key, f, indent=1, ensure_ascii=False)
    print(a.out)
