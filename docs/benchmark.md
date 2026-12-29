# How well it works

Two different questions, two different tests.

## 1. Does it help Claude find faults?

A script planted exactly one fault in each of 48 clips of 8 seconds, and left 15 clips alone. The clips were cut from
animated reels, screen recordings and phone footage. Separate Claude sessions then looked for the fault. They were not
told the answers or what kinds of fault to expect.

| | faults found | found, of the 14 shorter than 0.35 s | false alarms on 15 clean clips |
|---|---|---|---|
| **Claude with sightreel** | **41 of 48** | **13** | **0** |
| Claude with a sheet of 20 frames and a spectrogram | 24 of 48 | 4 | 1 |

**This comparison was not a fair one.** The second Claude got only 20 ready-made frames and one spectrogram for each clip. It
didn't have the video, so it couldn't look closer.

### The fairer comparison

On 29 December 2026 we ran the clips of round 3 again. Both sides were fresh sessions with the video itself, and the one
without sightreel made its own frames and spectrograms with FFmpeg.

| | faults found | false alarms on 4 clean clips |
|---|---|---|
| Claude with sightreel | 15 of 16 | 0 |
| Claude with the video and its own tools | 15 of 16 | 0 |

That is a tie. sightreel had been improved on these clips before, which should have helped it. The other rounds were not run
again. So this test doesn't show that sightreel finds more planted faults than a Claude that takes the video apart by itself.

### The first comparison by round


| round | what was in it | with sightreel | 20 frames + spectrogram |
|---|---|---|---|
| 1 | short glitches, freezes, lost frames, sound shifts | 10 of 11 | 3 of 11 |
| 2 | twelve kinds that were new to it | 8 of 12 | 4 of 12 |
| 3 | a mix, with more new kinds | 15 of 16 | 12 of 16 |
| 4 | mostly sound | 8 of 9 | 5 of 9 |

### Read the first comparison with care

- **The tool was improved between rounds**, from what it had missed. Later rounds partly test kinds it had already been
  taught to look for. Round 2 is the nearest to a cold test.
- **All 7 misses were faults in the sound**: sound played backwards, a small shift of the whole track, an echo, a
  missing hit, a beep under a voice, a shifted voice.
- **It is small.** 48 faults of 29 kinds means one to three clips of each kind.
- **Planted faults are cleaner than real ones**, and the people who planted them also built the tool.
- Detectors for three of the misses were added after the test. They are not counted here.
- **No other tool or model was scored on it**, so it says nothing about how sightreel compares with a model that takes
  video directly.
- The clips came from private videos, so they are not in this repository. The maker is, so you can run the same test on
  your own videos.

## 2. What does `check` find on its own?

This one needs no model and gives everyone the same clips. It draws new variations of the demo clip, plants one fault in
each, and asks whether one of the first three leads that `check` prints for the picture or the sound is within 0.2
seconds of it.

```bash
python benchmark/check_recall.py
```

Result for version 0.1.0, seed 1, two clips of each of 27 kinds:

```
picture: 22 of 30
  flash_frame    2 of 2
  small_glitch   1 of 2
  freeze         2 of 2
  picture_jump   2 of 2
  skip           1 of 2
  reverse        2 of 2
  tint           2 of 2
  local_freeze   1 of 2
  speed_change   2 of 2
  mirror         2 of 2
  order          2 of 2
  lowres         0 of 2
  zoom_pop       1 of 2
  flicker        2 of 2
  area_vanish    0 of 2
sound: 20 of 24
  dropout        2 of 2
  level_drop     2 of 2
  foreign_sound  2 of 2
  pitch          2 of 2
  muffle         0 of 2
  stutter        2 of 2
  reverse_sound  2 of 2
  hit_removed    1 of 2
  echo           1 of 2
  volume_spike   2 of 2
  hiss           2 of 2
  tremolo        2 of 2
strong picture leads on 4 untouched clips: 1
```

The two kinds that shift the whole sound track are left out, because `sync` is the command for those. Drawn clips are
easy: little moves at once and nothing is filmed. Take this as a check that a change didn't break something, and not as
a score.

## Run the blind test yourself

```bash
python benchmark/make_set.py --seed 7 --out myset                   # drawn clips
python benchmark/make_set.py --seed 7 --out myset --videos ~/Movies # cut from your own videos
```

Give a model `myset/clips` and `myset/PROMPT.txt`, and keep `myset/key.json` away from it. Save its JSON answer, then:

```bash
python benchmark/score.py myset/key.json answers.json
```
