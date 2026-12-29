"""Keeps the order of things that got shuffled: what was seen goes in as notes, likely orders come out.

It plays the notes through thousands of times, each time filling what the notes leave open by chance, and keeps the
tries that fit everything that was seen. The share of tries is the probability."""

import math
import re

import numpy as np

DECK = [r + s for s in "SHCD" for r in "A 2 3 4 5 6 7 8 9 10 J Q K".split()]
CARD = re.compile(r"^(10|[2-9TJQKA?])([SHCD?♠♥♣♦])(\?)?$", re.I)
NUMBER = re.compile(r"^(\d+)(?:(?:\+-|\+/-|±)(\d+)|-(\d+)|(\?))?$")
RUN = re.compile(r"([LR])(\d*)(?:(?:\+-|\+/-|±)(\d+)|(\?))?|\?(\d*)(?:(?:\+-|\+/-|±)(\d+))?", re.I)
TANGLE = re.compile(r"\(L(\d+) R(\d+)\)", re.I)
SLIP = 0.03  # how often one plain note is simply wrong


class Wrong(ValueError):
    """a note that can't be read or can't be true"""


def card(word):
    """(rank, suit, sure) of a card name, else None"""
    m = CARD.match(word)
    if not m or word == "??":
        return None
    r, s = m[1].upper().replace("T", "10"), m[2].upper()
    return r, dict(zip("♠♥♣♦", "SHCD")).get(s, s), not m[3]


def number(word, n, what):
    """'26' or '26+-2' or '24-28' as chances for 0..n"""
    m = NUMBER.match(word)
    if not m:
        raise Wrong(f"{what} takes a number like 26, 26+-2 or 24-28, not {word!r}")
    k, spread = int(m[1]), 0.35
    if m[2]:
        spread = max(0.35, 0.6 * int(m[2]))
    elif m[3]:
        k, spread = (k + int(m[3])) / 2, max(0.35, 0.3 * abs(int(m[3]) - k))
    elif m[4]:
        spread = 0.8
    w = np.exp(-0.5 * ((np.arange(n + 1) - k) / spread) ** 2)
    if w.sum() < 1e-12:
        raise Wrong(f"{what} {word}: there are only {n} things")
    return w / w.sum()


class Names:
    """what the things are called. for playing cards an unread one can only be a card nobody has read"""

    def __init__(self, words, total=None):
        real = [w for w in words if w != "?"]
        self.cards = bool(real) and all(card(q) for w in real for q in w.split("/"))
        self.names = list(DECK) if self.cards else []
        if self.cards and max(len(words), total or 0) > 52:
            raise Wrong(f"{max(len(words), total or 0)} cards are more than a deck of 52")
        if not self.cards:
            for w in words:
                self.names += [q for q in w.split("/") if q != "?" and q not in self.names]
        self.free = [w for w in words if w == "?"] or total

    def look(self, word):
        """how well each name fits what was written: 7H, 7? (suit not seen), ?H, 7H? (not sure), 7H/7D, ?"""
        n = len(self.names)
        if word == "?":
            return np.ones(n)
        w = np.zeros(n)
        for q in word.split("/"):
            c = card(q) if self.cards else None
            if c:
                hit = np.array([c[0] in ("?", d[:-1]) and c[1] in ("?", d[-1]) for d in self.names], float)
                w = np.maximum(w, hit if c[2] else hit + (1 - hit) * 0.4 / n)
            elif q in self.names:
                w[self.names.index(q)] = 1
            else:
                raise Wrong(f"{q!r} is not one of the things in `start`")
        return w


def draw(p, rng):
    """one column for each row of weights p"""
    c = np.cumsum(p, 1)
    return np.minimum((rng.random((len(p), 1)) * c[:, -1:] >= c).sum(1), p.shape[1] - 1)


def begin(words, total, names, n, rng):
    """n first orders: what was read stays, the open places are filled with what is left"""
    m = len(words)
    N = max(total or m, m)
    P = np.zeros((n, N), np.int16)
    w = np.ones(n)
    if not names.cards:  # names may repeat (three cups, two of them empty)
        for k, q in enumerate(words):
            f = names.look(q)
            P[:, k] = draw(np.broadcast_to(f, (n, len(f))), rng)
        if N > m:
            raise Wrong(
                f"`start` has {m} things and `things` says {N}: write ? for the ones you couldn't read"
            )
        return P, w
    looks = [names.look(q) for q in words] + [np.ones(52)] * (N - m)
    plain = [q for q in words if words.count(q) > 1 and q != "?" and "/" not in q]
    for k, q in enumerate(words):  # the same card read twice: one of the two is wrong
        if q in plain:
            looks[k] = looks[k] + 0.2 / 52
    open_ = np.ones((n, 52))
    rows = np.arange(n)
    for k in sorted(range(N), key=lambda k: (looks[k] > 0).sum() + (looks[k] > 0.1).sum() / 100):
        p = open_ * looks[k]
        s = p.sum(1)
        w *= s
        p[s <= 0] = open_[s <= 0]
        P[:, k] = draw(p, rng)
        open_[rows, P[:, k]] = 0
    if N > m:  # cards nobody saw lie anywhere between the read ones
        at = np.concatenate(
            [np.broadcast_to(np.arange(m, dtype=float), (n, m)), rng.uniform(-1, m, (n, N - m))], 1
        )
        P = np.take_along_axis(P, np.argsort(at, 1), 1)
    return P, w


def runs_of(text):
    """'R3 L1 R2+-1 ?12' as [(side, count, spread)]. side ? = a stretch where nobody saw which side fell,
    side ( = '(L2 R1)', so many of each in unknown order"""
    out, rest = [], RUN.sub(" ", TANGLE.sub(" ", text)).strip(" ,;")
    if rest:
        raise Wrong(f"can't read {rest.split()[0]!r} in the runs. they look like R3 L1 R2+-1 L2? ?10+-3")
    for m in re.finditer(f"{TANGLE.pattern}|{RUN.pattern}", text, re.I):
        m = TANGLE.match(m[0]) or RUN.match(m[0])
        if m.re is TANGLE:
            out.append(("(", int(m[1]), int(m[2])))
        elif m[1]:
            out.append((m[1].upper(), int(m[2] or 1), int(m[3]) if m[3] else 1 if m[4] else 0))
        else:
            out.append(("?", int(m[5]) if m[5] else None, int(m[6]) if m[6] else 0))
    return out


def ways(run, N):
    """what a noted run may really have been: [(cards from the left, from the right, weight)]"""
    side, c, spread = run
    if side == "?":
        out = []
        for d in range(N + 1):
            w = 1.0 if c is None else math.exp(-0.5 * ((d - c) / max(0.5, 0.6 * spread)) ** 2)
            if w > 1e-5:
                out += [(a, d - a, w * math.comb(d, a) / 2**d) for a in range(d + 1)]
        return out
    if side == "(":
        near = lambda k: [(q, 1.0 if q == k else 0.03) for q in range(max(0, k - 1), k + 2)]
        return [(a, b, p * q) for a, p in near(c) for b, q in near(spread)]
    out = []
    # a plain count can still be one off, and one card of the other side can have slipped in unseen
    chance = lambda e: (
        {0: 1, 1: 0.03, 2: 0.002}.get(abs(e), 0) if not spread else math.exp(-0.5 * (e / (0.7 * spread)) ** 2)
    )
    for d in range(max(0, c - 2 - 2 * spread), c + 3 + 2 * spread):
        for other, q in ((0, 1.0), (1, 0.02 if d > 1 else 0.004)):
            w = chance(d + other - c) * q
            if w > 1e-5:
                out.append((d, other, w) if side == "L" else (other, d, w))
    return out


def ahead(options, A, B):
    """for each run and each (l, r) already down: the weight of all ways to end with A left and B right cards"""
    V = [None] * len(options) + [np.zeros((A + 1, B + 1))]
    V[-1][A, B] = 1
    for i in range(len(options) - 1, -1, -1):
        nxt, now = V[i + 1], np.zeros((A + 1, B + 1))
        for l, r, w in options[i]:
            if l <= A and r <= B:
                now[: A + 1 - l, : B + 1 - r] += w * nxt[l:, r:]
        V[i] = now
    return V


def play(options, V, n, rng):
    """n ways the cards may have come down, from the bottom: True = left. drawn by their weight"""
    A, B = V[0].shape[0] - 1, V[0].shape[1] - 1
    out = np.zeros((n, A + B + 1), bool)
    l, r, rows = np.zeros(n, int), np.zeros(n, int), np.arange(n)
    counts = []
    for i, op in enumerate(options):
        dl, dr, w = (np.array(q) for q in zip(*op))
        L, R = l[:, None] + dl, r[:, None] + dr
        ok = (L <= A) & (R <= B)
        k = draw(np.where(ok, w * V[i + 1][np.minimum(L, A), np.minimum(R, B)], 0), rng)
        a, b, at = dl[k].copy(), dr[k].copy(), l + r
        l, r = l + a, r + b
        counts.append(a + b)
        for _ in range(int((a + b).max(initial=0))):
            left = rng.random(n) * (a + b) < a
            on = a + b > 0
            out[rows[on], at[on]] = left[on]
            a, b, at = a - (left & on), b - (~left & on), at + 1
    return out[:, : A + B], counts


class Orders:
    """many tries at the order at once, top first, one row for each try"""

    def __init__(self, notes, n=20000, seed=1):
        self.rng, self.n = np.random.default_rng(seed), n
        self.names = Names(notes.words, notes.total)
        self.P, w = begin(notes.words, notes.total, self.names, n, self.rng)
        self.N, self.room, self.said = self.P.shape[1], 1.0, []
        self.keep(w, "start")

    def keep(self, w, what):
        """drop the tries that don't fit, copy the ones that do. gives how well the note fitted (0 to 1)"""
        s = w.sum()
        if not s > 0:
            raise Wrong(f"`{what}` can't be true together with the notes before it")
        few = s * s / (w * w).sum() / len(w)
        if few < 0.999:
            self.room *= few
            c = np.cumsum(w) / s
            i = np.searchsorted(c, (np.arange(self.n) + self.rng.random()) / self.n).clip(0, self.n - 1)
            self.P = self.P[i]
            return i
        return None

    def table(self):
        """chance of each name at each place"""
        k = len(self.names.names)
        at = np.arange(self.N) * k + self.P
        return np.bincount(at.ravel(), minlength=self.N * k).reshape(self.N, k) / self.n

    def fits(self, word):
        """how well each thing fits a card seen in passing; a plain note is wrong now and then"""
        f = self.names.look(word)
        return f / f.max() * (1 - SLIP) + SLIP / len(f)

    def pick(self, chance, word, what):
        """how many were lifted off, for every try: by the noted number and by the face seen under the packet"""
        p = np.broadcast_to(chance, (self.n, self.N + 1)).copy()
        if word:
            f = self.fits(word)
            seen = np.concatenate([np.zeros((self.n, 1)), f[self.P]], 1) * p
            fit = seen.sum(1).mean() / p.sum(1).mean()
            if fit < 0.03:
                t = self.table()[:, int(self.names.look(word).argmax())]
                self.said.append(
                    f"  ! the face {word} hardly fits here: so far it lies at place {t.argmax() + 1} from the top "
                    f"({t.max():.2f}). check that face, the count, or an earlier step"
                )
            p = seen
        i = self.keep(p.sum(1), what)
        if i is not None:
            p = p[i]
        k = draw(p, self.rng)
        c = np.bincount(k, minlength=self.N + 1) / self.n
        best = np.argsort(-c)[:3]
        self.said.append(
            "  lifted off the top: " + ", ".join(f"{b} ({c[b]:.2f})" for b in best if c[b] > 0.02)
        )
        return k

    def roll(self, k):
        at = (np.arange(self.N) + k[:, None]) % self.N
        self.P = np.take_along_axis(self.P, at, 1)

    def riffle(self, runs, top, split, face, what, from_top=False):
        N = self.N
        if from_top:
            runs = runs[::-1]
        op = [ways(q, N) for q in runs or [("?", None, 0)]]
        if runs:
            seen = {s: sum(c or 0 for q, c, _ in runs if q == s) for s in "LR?"}
            seen["L"] += sum(c for q, c, _ in runs if q == "(")
            seen["R"] += sum(c for q, _, c in runs if q == "(")
            total = sum(seen.values())
            self.said.append(
                f"  runs noted: {len(runs)}, {seen['L']} from the left and {seen['R']} from the right"
                + (f", {seen['?']} not seen" if seen["?"] else "")
                + (
                    ""
                    if total == N or any(q == "?" and c is None for q, c, _ in runs)
                    else f". that is {total} of {N}: some were missed or counted twice"
                )
            )
        future, chance = {}, {}
        for side in [top] if top else "LR":
            c = np.zeros(N + 1)
            for s in np.nonzero(split > 1e-6)[0]:
                A = s if side == "L" else N - s
                future[side, s] = V = ahead(op, A, N - A)
                c[s] = split[s] * V[0][0, 0]
            chance[side] = c
        if sum(c.sum() for c in chance.values()) <= 0:
            raise Wrong(
                f"`{what}`: these runs can't be made from {N} things split like that. mark doubtful runs R3? or put ?N where some were missed"
            )
        side = np.zeros(self.n, bool)
        if not top:  # which packet was on top isn't known: weigh both by all that is known of the split
            both = np.array([chance["L"].sum(), chance["R"].sum()])
            side = self.rng.random(self.n) * both.sum() > both[0]
        elif top == "R":
            side[:] = True
        k = np.zeros(self.n, int)
        parts = []
        if top:
            k = self.pick(chance[top], face, what)
            parts = [(top, np.arange(self.n))]
        else:
            p = np.where(
                side[:, None],
                chance["R"] / max(chance["R"].sum(), 1e-300),
                chance["L"] / max(chance["L"].sum(), 1e-300),
            )
            if face:
                p = np.concatenate([np.zeros((self.n, 1)), self.fits(face)[self.P]], 1) * p
            i = self.keep(p.sum(1), what)
            if i is not None:
                p, side = p[i], side[i]
            k = draw(p, self.rng)
            parts = [("L", np.nonzero(~side)[0]), ("R", np.nonzero(side)[0])]
        new = np.empty_like(self.P)
        for q, rows in parts:
            for s in np.unique(k[rows]):
                r = rows[k[rows] == s]
                left, _ = play(op, future[q, s], len(r), self.rng)
                D = self.P[r, ::-1]  # bottom first
                l0, r0 = (N - s, 0) if q == "L" else (0, N - s)
                a = np.cumsum(left, 1)
                b = np.arange(1, N + 1) - a
                at = np.where(left, l0 + a - 1, r0 + b - 1)
                new[r] = np.take_along_axis(D, at, 1)[:, ::-1]
        self.P = new

    def overhand(self, runs, what):
        """packets taken off the top one after another, each laid on the last"""
        N = self.N
        op = [ways(q, N) for q in runs]
        V = ahead(op, N, 0)
        if V[0][0, 0] <= 0:
            raise Wrong(f"`{what}`: these packets don't add up to {N}")
        _, c = play(op, V, self.n, self.rng)
        c = np.array(c).T
        end = np.cumsum(c, 1)
        place = np.arange(N)
        which = (place[None, :, None] >= end[:, None]).sum(2)
        start = np.take_along_axis(end - c, which, 1)
        new = N - np.take_along_axis(end, which, 1) + place - start
        P = np.empty_like(self.P)
        np.put_along_axis(P, new, self.P, 1)
        self.P = P

    def step(self, s):
        """one line of the notes"""
        kind, a, what = s["kind"], s, s["text"]
        N, r = self.N, np.arange(self.n)
        if kind == "riffle":
            split = (
                number(a["split"], N, "split")
                if a.get("split")
                else number(f"{N // 2}+-{max(1, N // 9)}", N, "split")
            )
            self.riffle(a["runs"], a.get("top"), split, a.get("face"), what, a.get("down"))
        elif kind == "overhand":
            self.overhand(a["runs"], what)
        elif kind == "cut":
            c = (
                number(a["count"], N, "cut")
                if a.get("count")
                else number(f"{N // 2}+-{max(1, N // 4)}", N, "cut")
            )
            self.roll(self.pick(c, a.get("face"), what))
        elif kind == "turn":
            k = (
                np.full(self.n, N)
                if not a.get("count")
                else draw(np.broadcast_to(number(a["count"], N, "turn"), (self.n, N + 1)), self.rng)
            )
            at = np.arange(N)
            self.P = np.take_along_axis(self.P, np.where(at < k[:, None], k[:, None] - 1 - at, at), 1)
        elif kind in ("swap", "move"):
            u, p = self.rng.random(self.n), 0.0
            for x, y, q in a["pairs"]:
                if not (1 <= x <= N and 1 <= y <= N):
                    raise Wrong(f"`{what}`: places go from 1 to {N}")
                on = r[(u >= p) & (u < p + q)]
                p += q
                o = list(range(N))
                if kind == "swap":
                    o[x - 1], o[y - 1] = o[y - 1], o[x - 1]
                else:
                    o.insert(y - 1, o.pop(x - 1))
                self.P[on] = self.P[on][:, o]
        elif kind == "seen":
            p = number(a["place"], N, "seen")[1:]
            f = self.names.look(a["what"])
            f = f / f.max()
            hit = (f[self.P] * p).sum(1) / p.sum()
            base, t = f.sum() / len(f), self.table()
            if hit.mean() < 0.03:
                q = t @ f
                self.said.append(
                    f"  ! {a['what']} hardly fits there: the notes before put it at place {q.argmax() + 1} ({q.max():.2f}). one of them is wrong"
                )
            self.keep(a["sure"] * hit + (1 - a["sure"]) * base * p.max() / p.sum(), what)


class Notes:
    """the text file with what was seen, read line by line"""

    def __init__(self, text):
        self.words, self.total, self.steps, self.ask = [], None, [], []
        for i, line in enumerate(text.splitlines(), 1):
            line = line.split("#")[0].strip()
            if line:
                try:
                    self.line(line)
                except (Wrong, ValueError, IndexError) as e:
                    raise Wrong(
                        f"line {i} `{line}`: {e if isinstance(e, Wrong) else 'something is missing or not a number'}"
                    ) from None
        if not self.words:
            if not self.total:
                raise Wrong(
                    "no `start` line: write the things in order, first or top one first, ? for one not read"
                )
            self.words = ["?"] * self.total
        if self.total and self.total < len(self.words):
            raise Wrong(f"`start` has {len(self.words)} things, `things` says {self.total}")

    def line(self, line):
        head, _, tail = line.partition(":")
        w = head.replace("=", " ").split()
        kind = w[0].lower()
        s = dict(kind=kind, text=line if len(line) < 60 else line[:57] + "...")
        if kind == "start":
            for q in (head[5:] + " " + tail).replace(",", " ").split():
                c = card(q) if "/" not in q else None
                self.words.append(c[0] + c[1] + ("" if c[2] else "?") if c else q)
            return
        if kind == "things":
            self.total = int(w[1])
            return
        if kind == "ask":
            for q in line[3:].replace(":", " ").replace(",", " ").split():
                m = re.match(r"^(\d+)-(\d+)$", q)
                self.ask += [str(k) for k in range(int(m[1]), int(m[2]) + 1)] if m else [q]
            return
        if kind == "riffle":
            s["runs"] = runs_of(tail)
            k = 1
            while k < len(w):
                q = w[k].lower()
                if q == "from" and w[k + 1].lower() in ("top", "bottom"):
                    s["down"] = w[k + 1].lower() == "top"
                elif q in ("top", "split", "face"):
                    s[q] = w[k + 1].upper() if q == "top" else w[k + 1]
                else:
                    raise Wrong(
                        f"{w[k]!r}? a riffle line is `riffle top=L split 26+-2 face 7H: R3 L1 R2 ...`"
                    )
                k += 2
            if s.get("top") not in (None, "L", "R"):
                raise Wrong("top is L or R: the side where the upper packet went")
        elif kind == "overhand":
            s["runs"] = runs_of(re.sub(r"(?<![\d+\-±/])(\d+)", r"L\1", head[8:] + " " + tail))
        elif kind in ("cut", "turn"):
            if len(w) > 1 and w[1].lower() != "face":
                s["count"] = w[1]
            if "face" in [q.lower() for q in w]:
                s["face"] = w[[q.lower() for q in w].index("face") + 1]
        elif kind in ("swap", "move"):
            alt = " ".join(w[1:]).replace(" to ", " ").split(" or ")
            s["pairs"] = [
                (
                    int(q.split()[0]),
                    int(q.split()[1]),
                    float(q.split()[2]) if len(q.split()) > 2 else 1 / len(alt),
                )
                for q in alt
            ]
        elif kind == "seen":
            s.update(what=w[1], place=w[2], sure=min(0.995, float(w[3])) if len(w) > 3 else 1 - SLIP)
        else:
            raise Wrong(
                "a line starts with start, things, riffle, overhand, cut, turn, swap, move, seen or ask"
            )
        self.steps.append(s)


def work_out(text, n=20000, seed=1):
    """play the notes through. gives (table of chances: place x name, names, what to say about each step, notes)"""
    notes = Notes(text)
    for size in (n, 8 * n):
        o = Orders(notes, size, seed)
        said = [f"start: {sureness(o.table()):.2f}"]
        for k, s in enumerate(notes.steps, 1):
            o.said = []
            o.step(s)
            said.append(f"{k}. {s['text']}: {sureness(o.table()):.2f}")
            said += o.said
        if o.room * size > 1500:
            break
    return o.table(), o.names.names, said, notes


def sureness(t):
    """the chance of the best name, averaged over all places"""
    return float(t.max(1).mean())
