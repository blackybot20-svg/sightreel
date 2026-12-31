<p align="center">
  <img src="docs/images/hero.png" width="860" alt="sightreel. Let Claude read a video. Motion and sound, as pictures it can see.">
</p>

<p align="center">
  <a href="https://github.com/blackybot20-svg/sightreel/actions/workflows/ci.yml"><img src="https://github.com/blackybot20-svg/sightreel/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-ff7a6b" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-62dccd" alt="Python 3.10 or newer">
</p>

<p align="center">
  <a href="#what-it-has-done-so-far">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#limits">Limits</a>
</p>

**Claude can't watch a clip or hear it.** It takes in text and still pictures. sightreel looks at every frame and the whole
sound track, and turns them into a few pictures and short measurements that Claude can read.

It runs on your machine, with no account and no API key. [What leaves your computer](#what-leaves-your-computer).

<p align="center">
  <img src="docs/images/elephant.gif" width="720" alt="A paper elephant pulls a cart past a pond. Below, six planted mistakes are ticked off. Claude alone finds 4 of 6. With sightreel it finds all 6, also the slack rope that pulls the cart and the back wheel that never turns.">
</p>

<p align="center"><sub>"I made this animation. Can you check it before I post it?" Six mistakes were planted, and neither side was told.
This is the clip with the biggest gap of the 12. <a href="examples/find-six-mistakes.mp4">Try it yourself</a>.</sub></p>

## What it has done so far

<p align="center">
  <img src="docs/images/scores.png" width="860" alt="Claude alone against Claude with sightreel. Movement mistakes, test 2: 28 and 34 of 48. Test 1: 10 and 13 of 22. Planted faults: 15 and 15 of 16. Questions about real videos: 109 and 110 of 110.">
</p>

- **It finds bad movement that Claude alone misses.** In the second blind test it found everything Claude alone found, and 6 more.
- **It costs time.** That test took 23 minutes instead of 8, with about the same number of tokens. The version here is
  shorter, but hasn't been tested blind yet.
- **Both still miss a lot:** 14 of the 48. All clips in those two tests are drawn, and each side ran once.
- **On ordinary questions it is a tie.** Claude doesn't need help there.

[How we tested, every round](docs/benchmark.md).

## What you can ask

| ask | what it uses |
|---|---|
| "Anything wrong with this animation, game clip or edit?" | `review`, `things` |
| "Did my export break something?" | `check`, `sync` |
| "What happens in this recording, and when?" | `overview`, `index`, `read` |
| "How far and how straight did my robot drive?" | `drive` |
| "What was the pen writing?" | [`pen`](#reading-a-pen-without-seeing-what-it-writes) |
| "Which of these files does this shot come from?" | [ready solvers](skills/sightreel/solvers.md) |

## Quick start

You need Python 3.10 or newer and [FFmpeg](https://ffmpeg.org/download.html) 5.1 or newer.

**1. Install the command**

```bash
uv tool install git+https://github.com/blackybot20-svg/sightreel
```

<details>
<summary>With pipx or pip, and how to get FFmpeg</summary>

```bash
pipx install git+https://github.com/blackybot20-svg/sightreel
pip install git+https://github.com/blackybot20-svg/sightreel    # inside a virtual environment
```

```bash
brew install ffmpeg        # macOS
sudo apt install ffmpeg    # Debian, Ubuntu
winget install ffmpeg      # Windows
```

`sightreel doctor` tells you what is there and what is missing.

</details>

**2. Add the skill to Claude Code**

```
/plugin install sightreel --marketplace blackybot20-svg/sightreel
```

**3. Ask about a video**

> What goes wrong in `~/Movies/clip.mp4`, and when?

The skill tells Claude where to look first, when to zoom in and how far to trust each measurement.

<details>
<summary><b>With Codex, or another agent</b></summary>

The guide is a plain [`SKILL.md`](skills/sightreel/SKILL.md), so any agent that can run a command and open a picture can follow
it. Codex looks for skills in `~/.agents/skills`:

```bash
git clone https://github.com/blackybot20-svg/sightreel
mkdir -p ~/.agents/skills && cp -r sightreel/skills/sightreel ~/.agents/skills/
```

Then type `$sightreel` and your question. All our tests ran with Claude, so nothing is known yet about how much it helps other
models.

</details>

## When another tool fits better

- **You want to know what a video says**, or to sum up a link: take a tool that picks frames and adds a transcript, such as
  [claude-video](https://github.com/bradautomates/claude-video). sightreel only reads files on your disk, and its speech to
  text is an extra.
- **The answer lies between the frames**: a glitch, a movement, a sound that comes late. That is what sightreel is for.

## How it works

A model that sees one picture at a time can still read time, if time is drawn as space.

<p align="center">
  <img src="docs/images/demo.gif" width="640" alt="A clip plays above. Below it, one column of every frame builds a timeline, with a curve of how much changes and a curve of loudness. Three marks appear: 1 wrong frame, sound gone 90 ms, 7 frames frozen.">
</p>

There are three faults in this 8 second clip. The 20 frames of [this sheet](docs/images/overview.png) show none of them. One
command points at all three:

```console
$ sightreel check demo.mp4
picture:
  stall 5.467 stops dead for 7 frames (233 ms), then carries on smoothly
            4.000  f120   cut
     2.333 f70    [366] there and back: a patch is different for 1 frame only at x,y,w,h=480,73,168,98
sound:
     3.202 [40] sound cuts to nothing for 85 ms, was -20 dB around it
     ...
```

<p align="center">
  <img src="docs/images/timeline.png" width="860" alt="Output of the timeline command: a column and a row of every frame side by side, a change curve, loudness and a spectrogram on one time axis.">
</p>

This is `sightreel timeline demo.mp4 --start 1.5 --end 6.5`, untouched. The top band is **one column of pixels from every
frame**, side by side. The ball draws the wave it moves in. The second band does the same with one row, so the posts that
slide by become slanted lines. Below them are how much each frame changes, the loudness and a spectrogram, all on the same
time axis.

Faults now have a shape:

- **Seven frozen frames** are the flat piece just after 5.5 s, with red dashes under it.
- **The sound dropout** is the black column at 3.2 s.
- **The one wrong frame** is the spike in the orange curve at 2.33 s. The columns miss it, so `check` gives its place, and
  `read` shows it at the full frame rate:

<p align="center">
  <img src="docs/images/read.png" width="640" alt="Frames 69, 70 and 71 side by side. Only frame 70 has a green patch in the sky.">
</p>

Three rules hold everywhere:

1. **Exact frames.** Ask for frame 70 and you get frame 70, also with a variable frame rate, B-frames or a rotated phone
   video. The tests read a number that is drawn into every frame.
2. **A price on every picture.** Each picture prints what it costs in visual tokens and stays inside a budget. A full
   overview is about 2,900. Repeated frames are left out.
3. **Leads, not verdicts.** `check` says what it measured and where. Whether a jump is a fault or a joke is for the reader
   to decide.

## Commands

| | command | what it gives |
|---|---|---|
| **Look** | `overview` | frames, cuts, stalls, sudden changes and sound in one picture. Start here |
| | `read` | frames from any moment, at any rate, cropped as tight as you like |
| | `changes` | every frame against the one before: cuts, flashes, blips, stalls, fades |
| | `stills`, `compare` | one sharp frame for every settled moment; what moved or left between two moments |
| | `index` | a long video on a few sheets: scenes, speech, sounds, things shown for a moment |
| | `edges` | close frames around the start and end of one action |
| | `latest` | finds the video you just saved or recorded, also a recording of your own screen. Works as a file name in every command. Tested on drawn recordings only, not yet on one from a real Mac or phone |
| **Any question** | `all` | a first look with facts: twelve frames, camera, cuts, sounds, writing, with times |
| | `run`, `blocks` | building blocks Claude puts together in a short script when no command fits, and [ready solvers](skills/sightreel/solvers.md): which film a shot comes from, hold a film still, what passes along a road, which place makes a sound. Tested mostly on drawn clips and made-up sounds |
| | `drive` | a robot on a mat, filmed by hand: its moves in mm and degrees, set against the plan. Needs the mat's picture. Tested on drawn runs, and on one real film whose path nobody had measured |
| **Follow** | `timeline` | the picture above |
| | `motion` | what moves where and how fast, with the camera's own movement taken out |
| | `track` | the path, speed, stops and jumps of one thing |
| | `follow` | boxes of several named things over a whole clip, also of one hidden under another |
| | `order`, `layers` | where a card, cup or tile ends up after a shuffle. Tested on drawn clips only |
| | `match`, `light` | which video lights a wall (tested on simulated clips only), where a clip comes from in a longer one, when lamps blink |
| | `pen` | what a hidden pen tip wrote, from the part of the pen that shows |
| | `reveal` | a word or shape in moving noise that no single picture holds. Tested on home-made clips only |
| | `turns`, `count` | how often a wheel turns and which way, how often a lamp blinks |
| **Listen** | `audio` | every sound with its times and likely names, counts and rhythm of hits, spectrogram, silences, voice pitch, tempo |
| | `hear` | what a sound measures: drop height, how full a glass is, engine speed, speed of a passing car, echo. Mostly tested on made-up sounds |
| | `sync` | how many milliseconds the sound is early or late |
| | `speech` | speech to text, or the times of words you already know |
| **Judge** | `check` | leads on more than 20 kinds of fault in picture and sound, strongest first |
| | `review` | "is anything wrong with it?" for an animation, a game clip, a generated video or an edit: the film action by action, sudden moments close up, leads, and a list to judge by. Claude judges. `--since OLD` shows only what changed after a fix |
| | `things` | follows everything you name, shows each one over time in a row, and measures what stops dead, jumps, flips, shrinks or drifts apart. Tested on drawn clips |
| | `ask` | a [second model's opinion](docs/second-reader.md), checked against the measurements. Off until you set it up |

Every command takes `--start` and `--end`. `sightreel COMMAND --help` lists the rest.

<table>
<tr>
<td width="50%"><img src="docs/images/motion.png" alt="Arrows on a frame, and a trail that shows where the ball was from early in blue to late in red"><br><b>motion</b>: arrows, and a trail from early (blue) to late (red)</td>
<td width="50%"><img src="docs/images/track.png" alt="The path of the ball on the first frame, with curves for x, y and speed"><br><b>track</b>: one thing's path and speed</td>
</tr>
</table>

## Reading a pen without seeing what it writes

<p align="center">
  <img src="docs/images/pen.gif" width="440" alt="Only the top of a pen shows. Two spots on it give away where the tip is, and a yellow line redraws the word weekly. Then the page is uncovered, and it says weekly.">
</p>

A pen is stiff, so two spots on its visible half tell where the tip must be. `pen` follows both in every frame, takes the
camera's own movement out and redraws the tip's path. Claude then reads that drawing.

Both sides got the same clip with the tip and the paper cropped out, the same question and three fresh Claude sessions:

| | first guesses | right |
|---|---|---|
| **Claude with `sightreel pen`** | weekly, weekly, weekly | **3 of 3** |
| Claude with all 115 frames and no other tool | control, dream, control | 0 of 3 |

**This is one clip, and the command was worked out on it**, so it shows that the idea works, not how often. It needs a good
length of the pen in view. [How to use it and where it fails](docs/pen.md).

Try it yourself on [the clip with the tip hidden](examples/pen-puzzle.mp4), with sightreel, by eye or with any other model.
The command for it is in [docs/pen.md](docs/pen.md#try-it).

## What leaves your computer

- **The video stays where it is.** sightreel works on the file on your machine and uploads nothing by itself.
- **A link is fetched only when you give one.** An https link in place of a file name is downloaded to the temp folder, without
  cookies or a sign-in.
- **What Claude reads goes to Claude.** That is the text the commands print, spoken words included, and the pictures Claude
  opens, which show frames of your video. It is the same as showing Claude any other file.
- **`ask` hands a clip to a second model**, and does nothing until you set one up. An address that isn't on your machine is
  refused unless you add `--allow-remote`. If you name a program of your own as the reader, what it does with the clip is up
  to that program.

## Limits

- **It measures sound, it doesn't hear it.** Mood, accent and whether the music is good are out of reach. Sound played
  backwards is easy to miss.
- **Speech to text is an extra.** Install `"sightreel[whisper] @ git+https://github.com/blackybot20-svg/sightreel"`, then run
  `speech --model small`. That path has only been tested with a stand-in model so far. The `[speech]` extra uses the small
  PocketSphinx instead, which got most words wrong on a clip with music.
- **`check` finds more than faults.** Captions that pop, hard cuts and bouncy effects show up too. That is why it gives leads
  and strengths.
- **Small and faint things slip through.** Anything under about 1/40 of the picture needs a crop.
- **`track` can slide onto a look-alike.** It prints how well it matches, so look at that number.
- **`pen` is proven on one clip.** On six hard clips, with pens behind bottles and in reflections, a rebuilt version of it
  did not help.
- **Big pictures suit recent models.** Claude 4.7 and later take pictures of this size whole. For older ones add
  `--budget 1200` to `overview` and `read`, and `--width 1200` to `timeline`.

## Contributing

Bug reports with a short clip help the most. [CONTRIBUTING.md](CONTRIBUTING.md) shows how to set up, where things are and how to
add a detector. The demo clip and the pictures on this page come from [`examples/`](examples), except the pen animation and the
pen clip, whose footage is credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

[MIT](LICENSE). It includes the [Silero VAD](https://github.com/snakers4/silero-vad) model, also MIT, and Google's
YAMNet, under Apache 2.0. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

sightreel is an independent project. It is not made or endorsed by Anthropic.
