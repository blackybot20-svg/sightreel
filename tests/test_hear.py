import subprocess

import numpy as np
import pytest

from sightreel import measure as M

SR = 22050


def click(n, hz=2300, die=90):
    q = np.arange(n) / SR
    return np.sin(2 * np.pi * hz * q) * np.exp(-q * die)


def with_clicks(times, long, noise=0.003, loud=None):
    x = noise * np.random.default_rng(1).standard_normal(int(long * SR))
    for k, t in enumerate(times):
        i = int(t * SR)
        m = min(1500, len(x) - i)
        x[i : i + m] += 0.5 * (loud[k] if loud is not None else 1) * click(m)
    return x


def drop(height, keep, start=0.5):
    """times of the hits of a ball let go at `start`"""
    fall = np.sqrt(2 * height / M.G)
    t, gap = [start + fall], 2 * keep * fall
    while gap > 0.03:
        t.append(t[-1] + gap)
        gap *= keep
    return np.array(t)


def test_height_of_a_drop(wav, sightreel):
    t = drop(0.8, 0.75)
    x = with_clicks(t, t[-1] + 0.6, loud=0.75 ** np.arange(len(t)))
    h, db, _ = M.strikes(x, SR)
    score, ix = M.chain(h, db)
    o = M.bounce(h[ix])
    assert score > 9
    assert o["drop"] == pytest.approx(0.8, rel=0.05) and o["e"] == pytest.approx(0.75, abs=0.01)
    assert o["release"] == pytest.approx(0.5, abs=0.02)
    out = sightreel("hear", wav(x, sr=SR), "bounce", "--released", "0.5")
    assert "CLEAR" in out and "let go at 0.500" in out and "fell 80 cm" in out


def test_even_knocks_are_no_bounce_but_a_beat(wav, sightreel):
    x = with_clicks(0.4 + 0.5 * np.arange(14) + 0.02 * (np.arange(14) % 2), 8)
    path = wav(x, sr=SR)
    assert "no hits whose gaps shrink" in sightreel("hear", path, "bounce")
    out = sightreel("hear", path, "beat")
    assert "EVEN BEAT every 0.50" in out and "tick and tock are uneven" in out
    assert "no even beat" in sightreel(
        "hear", wav(with_clicks([0.3, 0.9, 1.1, 2.6, 3.0, 4.4], 5), "b.wav", SR), "beat"
    )


def ring(noise, hz, wide):
    """noise through one resonance whose pitch moves"""
    r = np.exp(-np.pi * wide / SR)
    a, y, y1, y2 = 2 * r * np.cos(2 * np.pi * hz / SR), np.empty(len(noise)), 0.0, 0.0
    for i in range(len(noise)):
        y[i] = noise[i] + a[i] * y1 - r * r * y2
        y1, y2 = y[i], y1
    return y / y.std()


def test_a_glass_that_fills():
    r = np.random.default_rng(2)
    n = int(2.5 * SR)
    left = np.linspace(0.11, 0.03, n)  # metres of air
    y = ring(r.standard_normal(n), M.AIR / 4 / (left + 0.3 * 0.07), 60) + 0.7 * r.standard_normal(n)
    x = 0.02 * r.standard_normal(int(4 * SR))
    x[int(0.8 * SR) : int(0.8 * SR) + n] += y
    o = M.filling(x, SR, 0, 4)
    air = M.AIR / 4 / o["f"] - 0.3 * 0.07
    assert o["s"] > 2
    assert o["t"][0] == pytest.approx(0.8, abs=0.2) and o["t"][-1] == pytest.approx(3.3, abs=0.2)
    assert air[:8].mean() == pytest.approx(0.11, abs=0.012) and air[-8:].mean() == pytest.approx(
        0.03, abs=0.007
    )


def engine(extra=None, long=6.0, base=60.0):
    """four cylinders, two of them a little weaker, 60 firings a second; extra = knocks for every firing"""
    r = np.random.default_rng(4)
    x = 0.02 * r.standard_normal(int(long * SR))
    for k in range(int(long * base) - 3):
        i = int(k / base * SR)
        x[i : i + 900] += (1, 0.95, 1.05, 1)[k % 4] * click(900, 170, 60) + 0.2 * click(900, 1400, 250)
    if extra:
        for k in range(int(long * base * extra) - 8):
            i = int(k / base / extra * SR)
            x[i : i + 300] += 0.5 * click(300, 4100, 400)
    return x


def test_engine_speed_and_a_new_knock(wav, sightreel):
    good, bad = wav(engine(), "good.wav", SR), wav(engine(2.29), "bad.wav", SR)
    out = sightreel("hear", bad, "turn", "--cylinders", "4", "--against", good)
    assert "base rate: CLEAR" in out
    assert int(out.split("TURNS: ")[1].split()[0]) == pytest.approx(1800, rel=0.01)
    assert "times a turn, NOT a whole number" in out.split("NEW OR STRONGER")[1]
    assert "no new tone and no new repetition" in sightreel("hear", good, "turn", "--against", good)


def test_speed_of_something_passing():
    v, d, n = 25.0, 8.0, 7 * SR
    t = np.arange(n) / SR
    sent = t.copy()
    for _ in range(15):
        sent = t - np.hypot(d, v * (sent - 3.5)) / M.AIR
    x = sum(np.sin(2 * np.pi * 90 * k * sent + k * k) / k**0.5 for k in range(3, 40)) / np.hypot(
        d, v * (sent - 3.5)
    )
    o = M.past(x + 0.02 * np.random.default_rng(0).standard_normal(n), SR)
    assert o["gain"] > 0.4 and o["v"] == pytest.approx(v, rel=0.05)
    assert M.past(np.random.default_rng(3).standard_normal(n), SR)["gain"] < 0.4


def test_hum_tail_and_echo():
    r, n = np.random.default_rng(6), 8 * SR
    t = np.arange(n) / SR
    x = 0.01 * r.standard_normal(n) + 0.02 * sum(np.sin(2 * np.pi * 59.98 * k * t) for k in (1, 2, 4, 7))
    grid, hz, over, better, _ = M.mains(x, SR)
    assert grid == 60 and hz == pytest.approx(59.98, abs=0.02) and over > 11 and better > 4
    claps = np.zeros(n)
    for at in (0.5, 2.6, 4.9):
        claps[int(at * SR) : int(at * SR) + 200] = r.standard_normal(200)
    q = np.arange(SR) / SR
    room = 0.3 * r.standard_normal(SR) * 10 ** (-3 * q / 0.5) / 20
    room[0] = 1
    y = np.convolve(claps, room)[:n]
    assert np.median([s for _, s, _ in M.fading(y, SR, np.array([0.5, 2.6, 4.9]))]) == pytest.approx(
        0.5, rel=0.1
    )
    y[int(0.7 * SR) :] += 0.15 * claps[: n - int(0.7 * SR)]
    late, clear, _, _ = M.echo(y + 1e-4 * r.standard_normal(n), SR, np.array([0.5, 2.6, 4.9]))
    assert late == pytest.approx(0.7, abs=0.02) and clear > 2.2


def test_flash_and_bang(clip, wav, sightreel, tmp_path):
    frames = [np.full((480, 320, 3), 40, np.uint8) for _ in range(150)]
    for k in (30, 31, 32):
        frames[k][:] = 230
    x = 0.002 * np.random.default_rng(1).standard_normal(5 * SR)
    x[int(3.2 * SR) : int(4.2 * SR)] += (
        0.2 * np.random.default_rng(2).standard_normal(SR) * np.exp(-np.arange(SR) / 5000)
    )
    sound = wav(x, sr=SR)
    path = str(tmp_path / "bang.mp4")
    run = ["ffmpeg", "-v", "error", "-i", clip(frames), "-i", sound, "-c:v", "copy", "-c:a", "aac", path]
    subprocess.run(run, check=True)
    out = sightreel("hear", path, "gap")
    assert "flashes in the picture: 1.0" in out
    assert "7" in out.split("so ")[1][:3] and " m away" in out  # 2.2 s = 755 m


def test_background_under_louder_things(wav, sightreel):
    r, n = np.random.default_rng(8), 8 * SR
    x = 0.001 * r.standard_normal(n) + 0.004 * np.sin(2 * np.pi * 740 * np.arange(n) / SR)
    for t in np.arange(0.3, 7.5, 0.8):
        i = int(t * SR)
        x[i : i + 4000] += 0.3 * r.standard_normal(4000) * np.exp(-np.arange(4000) / 900)
    y, *_ = M.underneath(x, SR)
    assert np.sqrt(np.mean(y**2)) < 0.006 < np.sqrt(np.mean(x**2))
    out = sightreel("hear", wav(x, sr=SR), "faint")
    assert "740 Hz" in out or "741 Hz" in out or "739 Hz" in out


def test_turning_rate_is_not_halved():
    """tones at 97, 194, 291 a second with a whisper of the ones between them: the rate is 97, not 48.5"""
    t = np.arange(4 * SR) / SR
    x = sum(np.sin(2 * np.pi * 97 * k * t + k) / k**0.5 for k in range(1, 9))
    x += 0.12 * sum(np.sin(2 * np.pi * 48.5 * k * t + 2 * k) for k in range(1, 16, 2))
    x += 0.2 * np.random.default_rng(4).standard_normal(len(x))
    assert abs(np.median(M.turning(x, SR)["f"]) / 97 - 1) < 0.02
