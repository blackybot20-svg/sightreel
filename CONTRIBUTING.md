# Contributing

Bug reports with a short clip are the most useful thing you can send. Only attach a video that you may share.

## Set up

You need Python 3.10 or newer and FFmpeg 5.1 or newer.

```bash
git clone https://github.com/blackybot20-svg/sightreel
cd sightreel
uv sync                # or: pip install -e . pytest pytest-xdist ruff
uv run pytest -n auto  # about 20 seconds
uv run ruff check . && uv run ruff format --check .
```

## Where things are

| file | holds |
|---|---|
| `video.py` | probing a file, exact frames |
| `changes.py` | every frame against the one before: cuts, flashes, blips, stalls |
| `motion.py` | block matching, camera fitting, template search |
| `pen.py` | following two spots on a pen, and where its hidden tip was |
| `faults.py` | detectors for faults in the picture |
| `audio.py` | loudness, hits, silences, pitch, the sound picture |
| `sound_faults.py` | detectors for faults in the sound |
| `commands/` | one function per command, and what it prints |

## Add a detector

A detector is one function. In `faults.py` it takes the shared `Context`, in `sound_faults.py` it takes the `Sound`. It
returns a list of leads: a time `t`, a sentence `what`, a strength `s` and, for the picture, a box and the frames. Add it
to `DETECTORS` at the bottom of the file.

1. Write a test that draws the fault, and check that a clean clip stays quiet.
2. If the fault is a new kind, add it to `benchmark/faults.py`.
3. Run `python benchmark/check_recall.py` before and after, and put both results in the pull request.

A detector that finds one more fault but adds noise to clean clips makes the tool worse. A lead has to be worth a look.

## Style

- Output is read by a model that pays for every token: facts, short sentences, no decoration.
- Say what was measured and leave the verdict to the reader.
- Pictures stay under 2,000 px on the long edge.
