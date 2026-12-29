"""Things whose order can't be seen in one frame: shuffles, woven packets, packets that drop their layers."""

import re

import numpy as np
import pytest
from conftest import H, W, noise

from sightreel.layers import as_runs, weave
from sightreel.order import DECK, Wrong, runs_of, work_out


def best(text, **k):
    t, names, said, _ = work_out(text, **k)
    return [names[i] for i in t.argmax(1)], t, said


def shuffled(seed, split=24, n=52, clumps=0.5):
    """a deck, its riffle as left (True) and right from the bottom, and the deck after it. top packet = left"""
    rng = np.random.default_rng(seed)
    deck = [DECK[i] for i in rng.permutation(52)[:n]]
    left = np.zeros(n, bool)
    left[rng.choice(n, split, False)] = True
    top, low = deck[:split][::-1], deck[split:][::-1]
    after = [top.pop(0) if q else low.pop(0) for q in left]
    return deck, left, after[::-1]


def test_a_riffle_and_a_cut_that_were_seen_well():
    deck, left, after = shuffled(3)
    got, t, _ = best(
        f"start: {' '.join(deck)}\nriffle top=L split 24+-1: {as_runs(left)}\ncut 10+-1 face {after[9]}"
    )
    want = after[10:] + after[:10]
    assert sum(a == b for a, b in zip(got, want)) >= 48
    assert np.allclose(t.sum(1), 1) and np.allclose(t.sum(0), 1)


def test_an_unseen_riffle_is_only_a_guess_and_says_so():
    deck, _, after = shuffled(4)
    _, t, _ = best(f"start: {' '.join(deck)}\nriffle")
    assert t.max(1).mean() < 0.3
    hit = np.mean([t[i, DECK.index(c)] for i, c in enumerate(after)])
    assert hit > 1 / 52  # but better than nothing: a riffle keeps two rising runs


def test_a_card_seen_later_mends_an_unsure_split():
    deck, left, after = shuffled(5)
    runs = as_runs(left)
    vague = f"start: {' '.join(deck)}\nriffle top=L split 24+-4: {runs}"
    loose = re.sub(r"(\d+)", r"\1?", runs)
    text = vague.replace(runs, loose)
    plain = best(text)[1]
    seen = best(text + "".join(f"\nseen {after[k - 1]} {k}" for k in (13, 26, 39)))[1]
    right = lambda t: np.mean([t[i, DECK.index(c)] for i, c in enumerate(after)])
    assert right(seen) > right(plain) + 0.1


def test_unread_cards_can_only_be_the_missing_ones():
    words = list(DECK)
    words[4], words[20] = "?", "?H"
    got, t, _ = best("start: " + " ".join(words))
    assert {got[4], got[20]} == {DECK[4], DECK[20]}
    words[30] = "?"
    t = best("start: " + " ".join(words))[1]
    assert t[4, DECK.index(DECK[4])] == pytest.approx(0.5, abs=0.05) and t[20].max() == 1


def test_cups_tiles_and_a_doubtful_swap():
    got, t, _ = best("start: ball empty empty\nswap 1 3\nmove 3 to 2")
    assert got == ["empty", "ball", "empty"]
    t = best("start: a b c\nswap 1 2 0.8 or 2 3 0.2")[1]
    assert t[0] == pytest.approx([0.2, 0.8, 0], abs=0.02)
    assert best("start: a b c d\nturn\noverhand 1 3")[0] == ["c", "b", "a", "d"]


def test_notes_that_clash_or_make_no_sense():
    deck = " ".join(DECK)
    assert any("hardly fits" in s for s in best(f"start: {deck}\ncut 20+-1 face KD")[2])
    for text, words in (
        (f"start: {deck}\nriffle top=X", "line 2"),
        (f"start: {deck}\nriffle top=L split 26: L3 X2", "'X2'"),
        (f"start: {deck}\nriffle top=L split 26: L3 R1", "can't be made"),
        ("cut 5", "no `start` line"),
        ("start: a b c\nswap 1 9", "places go from 1 to 3"),
    ):
        with pytest.raises(Wrong, match=re.escape(words)):
            work_out(text)


def test_runs_are_read():
    assert runs_of("R3 L R2+-1 L4? ?10+-3 (L2 R1)") == [
        ("R", 3, 0),
        ("L", 1, 0),
        ("R", 2, 1),
        ("L", 4, 1),
        ("?", 10, 3),
        ("(", 2, 1),
    ]


def test_weave_from_line_places():
    """lines as two strips would show them: own place in the packet and level in the whole both lift a layer"""
    for seed in range(3):
        _, left, _ = shuffled(seed, 25)
        rng = np.random.default_rng(seed)
        level = np.cumsum(1 + rng.exponential(0.15, 52))
        y = [0.35 * 12 * np.arange(s.sum()) + 0.65 * 12 * level[s] for s in (left, ~left)]
        order, sure, _ = weave(900 - y[0], 900 - y[1], 12.5)
        assert (order == left).mean() > 0.95


LEFT = np.array([c == "L" for c in "RLRRLLRLRRRLLRLRLLLRRLRL"])


def stack(gone=0, lifted=False):
    """two packets woven at the middle of the frame, 5 px a layer. lifted: held up, the lowest `gone` have dropped"""
    a = noise(5)[:H, :W].astype(np.float32) * 0.2 + 40
    own = {True: 0, False: 0}
    for i, l in enumerate(LEFT):
        x = np.arange(0, 176) if l else np.arange(144, W)
        u = x / 176 if l else (W - 1 - x) / 176
        inner = 75 + own[l] * 5 if lifted and i >= gone else i * 5
        y = 420 - (own[l] * 5 + (inner - own[l] * 5) * u**2)
        own[l] += 1
        for dy in range(-2, 2):
            part = np.clip(1.8 - np.abs(y.astype(int) + dy + 0.5 - y), 0, 1)
            r = y.astype(int) + dy
            a[r, x] = a[r, x] * (1 - part[:, None]) + 225 * part[:, None]
    return a.clip(0, 255).astype(np.uint8)


def test_layers_reads_a_woven_stack_and_counts_a_packet(clip, sightreel):
    film = clip([stack(gone=24)] * 20)
    out = sightreel(
        "layers",
        film,
        "--at",
        "0.3",
        "--left",
        "100,260,24,180",
        "--right",
        "196,260,24,180",
        "--count",
        "24",
    )
    runs = [q for q in out.splitlines() if re.match(r"  [LR]\d", q)][0].strip()
    assert runs.replace("?", "") == as_runs(LEFT)
    assert "IMAGE" in out
    out = sightreel(
        "layers", film, "--at", "0.3", "--box", "4,340,16,100", "--box", "300,340,16,100", "--count", "24"
    )
    assert re.search(r"strip 1: 12 layers", out) and "12.0 of 24 by height" in out


def test_layers_reads_the_order_of_falling(clip, sightreel):
    film = clip(
        [stack(0, True)] * 12 + [stack(k, True) for k in range(1, 25) for _ in range(3)] + [stack(24)] * 6
    )
    out = sightreel(
        "layers", film, "--falls", "--start", "0", "--end", "3", "--left", "122,280,20,120", "--right", "178,280,20,120", "--count", "12,12"
    )  # fmt: skip
    runs = [q for q in out.splitlines() if re.match(r"  [(LR?]", q)][0]
    got = [(m[1], int(m[2])) for m in re.finditer(r"([LR])(\d+)", runs)]
    seq = "".join(s * n for s, n in got)
    assert sum(a == b for a, b in zip(seq, "".join("L" if q else "R" for q in LEFT))) >= 20


def test_pieces_overlap_and_remember_their_place(clip, sightreel):
    film = clip([noise(k)[:H, :W] for k in range(3)])
    out = sightreel("read", film, "--times", "0.03", "--crop", "0,100,320,60", "--pieces", "3")
    assert "each piece shares" in out and "IMAGE" in out
    assert "2 to 8" in sightreel("read", film, "--times", "0", "--pieces", "1", ok=False)


def test_order_command(tmp_path, sightreel):
    notes = tmp_path / "notes.txt"
    notes.write_text("start: ball empty empty  # left first\nswap 1 2\nask 2 ball\n")
    out = sightreel("order", notes)
    assert "place 2: ball 1.00" in out and "ball: place 2 1.00" in out
    assert "neither a place" in sightreel("order", notes, "--ask", "9", ok=False)
