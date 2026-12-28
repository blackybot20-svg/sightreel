"""The command line on the README's demo clip: the README must stay true."""

import json
import os
import re
import sys

import pytest
from PIL import Image


def picture(text):
    path, tokens = re.search(r"IMAGE (.+\.png)  \(~(\d+) tokens\)", text).groups()
    assert os.path.exists(path)
    return Image.open(path), int(tokens)


def test_check_finds_the_three_faults(demo, sightreel):
    text = sightreel("check", demo["faulty"])
    pic, snd = text.split("\nsound:")
    assert "5.467 stops dead for 7 frames" in pic
    assert re.search(r"2\.333 f70 .*there and back: a patch is different for 1 frame", pic)
    assert re.search(r"3\.20\d .*sound cuts to nothing", snd.splitlines()[1])


def test_check_is_quiet_about_the_clean_picture(demo, sightreel):
    assert "picture: nothing stands out" in sightreel("check", demo["clean"])


@pytest.mark.parametrize(
    "command",
    [
        ["overview"],
        ["read", "--start", "2.2", "--end", "2.5", "--fps", "30"],
        ["read", "--times", "1,2.333", "--crop", "440,50,240,160", "--audio"],
        ["timeline", "--start", "5", "--end", "6"],
        ["motion", "--start", "1", "--end", "2"],
        ["track", "--start", "1", "--end", "2", "--box", "300,300,60,60"],
        ["audio", "--lufs"],
    ],
    ids=lambda c: c[0],
)
def test_commands_that_make_a_picture(demo, sightreel, command):
    im, tokens = picture(sightreel(command[0], demo["faulty"], *command[1:]))
    assert max(im.size) <= 2000
    assert 100 < tokens < 4784


def test_commands_that_only_print(demo, sightreel):
    assert "8.000 s, 960x540, 30.000 fps, 240 frames" in sightreel("info", demo["faulty"])
    assert "repeated frames: 7 of 239" in sightreel("changes", demo["faulty"])
    assert "limits:" in sightreel("sync", demo["faulty"])
    assert "FFmpeg" in sightreel("doctor")
    assert re.match(r"sightreel \d+\.\d+\.\d+", sightreel("--version"))


def test_errors_are_one_plain_line(demo, sightreel):
    for args, words in (
        (["info", "nope.mp4"], "no such file"),
        (["read", demo["clean"], "--start", "99"], "past the end"),
        (["read", demo["clean"], "--crop", "a,b"], "crop is x,y,w,h"),
        (["ask", demo["clean"], "-q", "?"], "no second reader is set up"),
    ):
        text = sightreel(*args, ok=False)
        assert words in text and len(text.strip().splitlines()) == 1


def test_a_second_reader_is_checked_against_the_measurements(demo, sightreel, tmp_path, monkeypatch):
    claims = [
        {"start": 2.3, "end": 2.4, "what": "a flash", "kind": "visual"},
        {"start": 50, "end": 51, "what": "a cat"},
    ]
    script = tmp_path / "reader.py"
    script.write_text(
        f"import sys\nsys.stdin.read()\nprint({json.dumps(json.dumps(dict(answer='two', claims=claims)))})"
    )
    remote = dict(type="http", url="https://example.com/v1", model="m")
    config = tmp_path / "readers.json"
    readers = dict(fake=dict(type="cmd", argv=[sys.executable, str(script)]), far=remote)
    config.write_text(json.dumps(dict(default="fake", readers=readers)))
    monkeypatch.setenv("SIGHTREEL_READERS", str(config))
    text = sightreel("ask", demo["faulty"], "-q", "what is wrong?")
    assert "a flash  | measured: biggest change" in text
    assert "BAD TIME" in text
    refused = sightreel("ask", demo["faulty"], "-q", "?", "--reader", "far", ok=False)
    assert "--allow-remote" in refused  # a clip never leaves the machine unasked


def test_whisper_gets_the_range_and_gives_times_in_the_video(demo, sightreel, tmp_path, monkeypatch):
    # a stand-in with faster-whisper's interface, so the test needs no model
    (tmp_path / "faster_whisper.py").write_text(
        "from types import SimpleNamespace as S\n"
        "class WhisperModel:\n"
        "    def __init__(self, name, **k):\n"
        "        assert name == 'small'\n"
        "    def transcribe(self, x, **k):\n"
        "        assert len(x) == 32000 and k['language'] == 'en'\n"
        "        return [S(start=0.5, end=1.0, text=' hello', words=[S(start=0.5, word=' hello', probability=1)])], None\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    args = ["--model", "small", "--lang", "en", "--start", 1, "--end", 3, "--words"]
    assert "1.500-2.000  hello   [hello@1.50]" in sightreel("speech", demo["clean"], *args)
