"""Clips drawn on the spot, so every right answer is known."""

import os
import subprocess
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
W, H = 320, 480


@pytest.fixture(autouse=True)
def out_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGHTREEL_OUT", str(tmp_path / "out"))


@pytest.fixture
def clip(tmp_path):
    """write frames (and maybe sound) as a video, give back its path"""

    def write(frames, name="clip.mp4", extra=()):
        path = str(tmp_path / name)
        cmd = [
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
            "30",
        ]
        cmd += ["-i", "-", "-c:v", "libx264", "-bf", "3", "-g", "48", "-pix_fmt", "yuv420p", *extra, path]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
        return path

    return write


@pytest.fixture
def wav(tmp_path):
    def write(x, name="sound.wav", sr=44100):
        path = str(tmp_path / name)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        return path

    return write


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """the README's demo clip, with its three faults and without"""
    import make_demo

    folder = tmp_path_factory.mktemp("demo")
    paths = {}
    for name, clean in (("faulty", False), ("clean", True)):
        paths[name] = str(folder / f"{name}.mp4")
        make_demo.save(*make_demo.render(clean), paths[name])
    return paths


@pytest.fixture
def sightreel():
    """run the command line, give back what it printed"""

    def run(*args, ok=True):
        cmd = [sys.executable, "-m", "sightreel", *map(str, args)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert (p.returncode == 0) == ok, p.stdout + p.stderr
        return p.stdout + p.stderr

    return run


def noise(seed):
    """a blocky random picture, a little larger than a frame"""
    s = np.random.default_rng(seed).integers(40, 215, (H // 8 + 8, W // 8 + 8, 3), np.uint8)
    return s.repeat(8, 0).repeat(8, 1)


def pan(n=90):
    """a steady camera move over noise"""
    return [np.roll(noise(3), -2 * i, 1)[:H, :W].copy() for i in range(n)]
