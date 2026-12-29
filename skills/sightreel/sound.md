# Sound

`audio FILE --close` first (one whole-clip picture, one line of text per sound, one close-up per sound). In a long file give `--start/--end`: only the `--most` (24) strongest sounds are listed.

| question | run | read |
|---|---|---|
| which of these is it | `audio --close --among "door,clapping,pouring water"` | "best options for each sound", then check the close-up. If an option says NO name fits, give names yourself: `--among "latch=Door+Clicking+Ratchet"` |
| when is X heard | the same `--among` | "where each option fits best" gives the time; the `#` line gives exact start and stop |
| how many knocks, claps, steps | `audio` | "N hits that sound alike", with every time. It beats counting `#` lines. Fast knocks with an echo can fall in two groups of one beat: add them when the times interlock |
| even or not, how many a second | `audio` | the end of the same line ("evenly spaced", "on an even beat ... left out", "uneven", "closer and closer") |
| start and stop | `audio` | start is good to about 20 ms, stop to about 0.1 s. A faint sound's end is where it sinks into the noise |
| louder, higher | `audio` | compare dB; compare pitch: semitones = 12 x log2(a/b) |
| speech or not | `audio` | the "speech" spans first; also names with Speech 0.4 or more and stacked curved lines in the close-up: faint talk is missed by the span detector |
| tempo | `audio` | "steady pulse", half or double is possible; the group with the lowest hits is usually the bar's strong beat |

## How to judge a name
1. Take a name as it stands when it is 0.5 or more and the family agrees. Under 0.3 only the family counts.
2. Look at the close-up: one vertical wall that fades fast = click, clap, knock (low part strongest = door, table, wood; 1-4 kHz = clap, slap). Wall with level lines that go on = glass, metal, bell. Stack of level or curved lines = voice, animal, horn, motor. One low spot sliding up quickly = water drop. Filled block with nothing standing out = water, wind, motor, vacuum. Many thin walls close together = typing, rain, fire, paper. Slow strokes that come and go = brushing, sawing, rubbing, footsteps.
3. "level lines" in a faint noisy sound matter: it is a horn, siren, beep or motor even when the network says wind.
4. A long sound: read "it changes". The name of the whole can belong to one part of it.
5. Loudness helps: in one recording the same act returns with the same level and the same look ("sound alike").

## Traps
- A squeaking drawer or lid gets "dog", "whimper". Sprays and torn paper get "steam", "pig". Hard claps get "cap gun", "gunshot". A single thump gets "drum", "music". A vacuum cleaner gets "aircraft".
- Opening, putting down, rolling and breaking of small household things can't be told apart from faint sound alone. Say so, and look at the picture at that time (`read --start --end`): use the sound for WHEN, the picture for WHAT.
- Two kinds of hits in one clip come as two groups. Read both before you say "the clapping starts at".
