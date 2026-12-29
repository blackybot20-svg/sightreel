"""The newest video, and links straight to one."""

import email.message
import io
import os
import time

import pytest

from sightreel import latest


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("OneDrive", raising=False)
    monkeypatch.setattr(latest, "_asked", lambda name, home: None)
    monkeypatch.setattr(
        latest, "_changed", lambda st: st.st_mtime
    )  # Windows also counts when a file was made
    for d in ("Downloads/inner", "Desktop", "Videos/Screencasts", "Documents"):
        (tmp_path / "home" / d).mkdir(parents=True)

    def put(name, minutes, data=b"x" * 5000):
        p = tmp_path / "home" / name
        p.write_bytes(data)
        t = time.time() - 60 * minutes
        os.utime(p, (t, t))
        return str(p)

    return put


def names(got):
    return [os.path.basename(p) for _, _, p in got["files"]]


def test_the_newest_video_and_nothing_else(home):
    home("Downloads/old.mp4", 300)
    home("Videos/Screencasts/new.webm", 5)
    home("Desktop/mid.MOV", 20)
    for other in (
        "Downloads/.hidden.mp4",
        "Downloads/notes.txt",
        "Desktop/code.ts",
        "Downloads/inner/deep.mp4",
    ):
        home(other, 1)
    home("Documents/private.mp4", 1)
    got = latest.find()
    assert names(got) == ["new.webm", "mid.MOV", "old.mp4"]
    assert not got["growing"] and not got["refused"]
    assert not any("Documents" in d for d in got["looked"])


def test_downloads_under_way_are_left_out(home):
    home("Downloads/a.mp4", 9)
    home("Downloads/b.mp4", 0, b"")  # Firefox: an empty file beside the part file
    home("Downloads/b.mp4.part", 0)
    home("Downloads/c.mp4.crdownload", 0)
    home("Downloads/letter.pdf.crdownload", 0)
    got = latest.find()
    assert names(got) == ["a.mp4"]
    assert sorted(map(os.path.basename, got["growing"])) == ["b.mp4.part", "c.mp4.crdownload"]


def test_a_file_that_grows_is_left_out(home, monkeypatch):
    home("Desktop/done.mp4", 0.5)
    path = home("Desktop/running.mkv", 0)
    monkeypatch.setattr(latest.time, "sleep", lambda s: open(path, "ab").write(b"more"))
    got = latest.find()
    assert names(got) == ["done.mp4"]
    assert got["growing"] == [path]


def test_says_where_it_looked_and_what_was_refused(home, monkeypatch):
    with pytest.raises(SystemExit) as e:
        latest.choose()
    assert "no video file in" in str(e.value) and os.path.join("home", "Downloads") in str(e.value)
    look = latest._look

    def shut(d):
        if d.endswith("Downloads"):
            raise PermissionError(1, "Operation not permitted")
        return look(d)

    monkeypatch.setattr(latest, "_look", shut)
    with pytest.raises(SystemExit) as e:
        latest.choose()
    assert "refused access to" in str(e.value) and "Downloads" in str(e.value)
    home("Desktop/a.mp4", 200)
    assert latest.refused_text(latest.choose())
    with pytest.raises(SystemExit) as e:
        latest.choose(within=30)
    assert "in the last 30 minutes" in str(e.value)


@pytest.mark.skipif(os.name == "nt", reason="a file made just now can't be given an older age there")
def test_the_command_and_the_word(home, clip, sightreel):
    from conftest import pan

    with open(clip(pan(30)), "rb") as f:
        path = home("Desktop/a.mp4", 10, f.read())
    home("Downloads/b.mp4", 300)
    text = sightreel("latest")
    assert text.startswith(path) and "10 min ago, 1.000 s long" in text
    assert "2 newest of 2" in sightreel("latest", "--list")
    text = sightreel("info", "latest").splitlines()
    assert text[0] == f"latest: {path}" and "320x480" in text[-2]


class Answer(io.BytesIO):
    def __init__(self, data, kind, size=None):
        super().__init__(data)
        self.headers = email.message.Message()
        self.headers["Content-Type"] = kind
        self.headers["Content-Length"] = str(len(data) if size is None else size)


FILM = b"\0\0\0\x18ftypmp42" + bytes(3000)


def test_a_direct_link(monkeypatch):
    asked = []
    monkeypatch.setattr(latest, "_open", lambda url: asked.append(url) or Answer(FILM, "video/mp4"))
    url = "https://example.com/a/my%20clip.mp4?token=abc"
    path = latest.resolve(url)
    assert open(path, "rb").read() == FILM
    assert os.path.basename(path).startswith("my-clip-") and path.endswith(".mp4") and "abc" not in path
    assert latest.resolve(url) == path and len(asked) == 1


@pytest.mark.parametrize(
    "url, answer, words",
    [
        (
            "https://example.com/watch",
            Answer(b"<html>", "text/html; charset=utf-8"),
            "a page and not a video file",
        ),
        ("https://example.com/a.zip", Answer(b"PK", "application/zip"), "not a plain video file"),
        ("https://example.com/a.m3u8", Answer(b"#EXTM3U\n", "audio/x-mpegurl"), "not a plain video file"),
        ("https://example.com/b.mp4", Answer(b"#EXTM3U\n#EXT-X\n", "video/mp4"), "text and not a video"),
        ("https://example.com/c.mp4", Answer(FILM, "video/mp4", 3 * 10**9), "more than the limit"),
        ("https://example.com/d.mp4", Answer(FILM, "video/mp4", 5000), "broke off"),
        ("http://example.com/a.mp4", None, "only https"),
        ("https://me:secret@example.com/a.mp4", None, "no sign-in"),
    ],
    ids=["page", "zip", "playlist", "hidden playlist", "size", "cut off", "http", "sign-in"],
)
def test_links_that_are_refused(monkeypatch, url, answer, words):
    monkeypatch.setattr(latest, "_open", lambda url: answer)
    with pytest.raises(SystemExit) as e:
        latest.resolve(url)
    assert words in str(e.value)
    folder = os.path.join(os.environ["SIGHTREEL_OUT"], "links")
    assert not os.path.isdir(folder) or not os.listdir(folder)


def test_a_download_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr(latest, "_open", lambda url: Answer(FILM, "video/mp4", 0))
    with pytest.raises(SystemExit) as e:
        latest.download("https://example.com/a.mp4", most=1000)
    assert "bigger than the limit" in str(e.value)


def test_redirects_stay_on_https():
    import urllib.error
    import urllib.request

    q = urllib.request.Request("https://example.com/a.mp4")
    with pytest.raises(urllib.error.URLError):
        latest._OnlyHttps().redirect_request(q, None, 302, "", {}, "http://example.com/a.mp4")
