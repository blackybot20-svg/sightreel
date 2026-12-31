# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org).

## [0.4.1] - 2026-12-31

- `reveal` reads words that wander fast over the picture, which came out as a smear before. 20 new home-made clips are readable now
  (one word each; before this version 15 of the first 16 were), still none made by somebody else.
- `reveal` takes more seconds by itself when a video has few pictures a second.
- `track` on a single frame says that the range is too short instead of crashing.
- An empty or cut-off file is named as such, and `info` says when pixels are not square. Tried on 25 odd files: rotated, HDR,
  variable and very high frame rates, one frame long, no sound, broken.

## [0.4.0] - 2026-12-31

- `reveal` reads a word or shape hidden in moving noise, which no single picture holds: the noise inside it goes another way than the
  noise around it. Tested on 17 home-made clips (other directions and speeds, flicker, colour, strong compression, letters that wander,
  a screen recording), not yet on one made by somebody else.
- `review NEW --since OLD` shows only what is different from the version you have reviewed already, so a second look after a fix costs a
  part of the first. Faint changes count as the grain of another encoding.
- `review` takes about 40 % less time and `check` about a third less on a film with sound. Text and pictures are the same as before, compared line by line
  and pixel by pixel in 66 runs on 6 clips. Frames are picked out inside FFmpeg, sheets are drawn side by side, and `things` uses
  what `review` has measured.

## [0.3.0] - 2026-12-31

- The README shows the blind movement tests, with the clip that had the biggest gap in `examples/`, and how to use sightreel in Codex.
- `things` follows everything you name through the film: a row of pictures for each, itself at even times, and measured stops, jumps,
  mirrored moments, turning, sizes, falls and partners that drift apart.
- `review` is now the one call for "is anything wrong with it?": technical leads, whole pictures with rulers, the film action by
  action, and questions about light, signs, continuity, sound and story as well as movement. It costs about 1,000 tokens a second of
  film, a short part costs little, and the drawing of paths comes with `--paths`.
- `check` sees a freeze that spares a small part of the picture, such as a clock or a cloud.
- `pen --tip T:x,y` measures how far along the pen the tip is, from one moment that shows it. `pen` names `--still` boxes that got
  lost and says when they sit on something that moves.
- `review` for the movement in animations, game clips and generated video: the story on dense sheets zoomed to the
  action, every sudden moment close up frame by frame, measured jumps marked, on request the path of everything that moves, and a list to
  judge by, with timings of real walks, throws, jumps and lifts to compare with. `check` and `overview` say that they don't look at movement.
- Ready solvers for long jobs, in the lab: `source` (which film a shot comes from, from when, how fast, backwards, mirrored),
  `steady` (hold a film still) with `strips` and `passes` (what goes along a road, a belt, a ring), `heard_from` (which place
  makes the sound and how late it runs), `same_sound` (known words and sounds), `sheet` (many small pictures at once, also riding along with a moving thing).
- The guide is one short page now; commands, faults, pen and solvers have pages of their own.
- Building blocks for questions no command answers (needs the `lab` extra): `all` shows everything in a clip at once,
  `blocks` lists the blocks (camera, movers, tracks, repeats, steps, sounds, words, proofs), `run` runs a short script of them.
- `drive` turns a film of a robot on a known mat into a list of moves in mm and degrees, sets them against the plan, says which
  wheel size and track to type in, and works every place out twice more from halves of the points.
- `latest` finds the video that was just saved or recorded (Downloads, Desktop, Movies, Videos, screen recordings). Every
  command also takes the word `latest` as the file, or an https link straight to a video file.
- `overview`, `info` and `check` say when a file is a recording of a screen, where on it the video is and at what rate it ran.
  `check` leaves out the short stalls and lost frames that the recorder made.
- `pen --pen x0,y0,x1,y1,width` follows the whole visible part of a pen instead of two spots on it. It finds plain pens by
  their colour and by where they stop, looks for steady background by itself, guesses the reach from the pen's width, and
  turns the path level from any camera angle. `--top` and `--low` still work.
- `stills`, `compare`, `index` and `edges`: settled moments, before and after, long videos, and the start and end of an action.
- `follow`: several named things over a whole clip. A hidden thing moves with what covers it, or with the camera.
- `audio` lists every sound by itself with exact times, likely names (521 kinds), counts and rhythm. `--among` scores your own
  options, `--close` draws each sound. Files with sound only work too.
- `hear`: drop height, filling level, engine speed and knocks, passing speed, distance from flash to bang, echo, clock beat.
- `order` and `layers`: cards, cups and tiles through a shuffle. `match` and `light`: what light tells.
- `overview` says whether the camera moves. `read` takes several ranges, the sharpest frame nearby, and boxes measured on a
  sheet.
- `pen --pen` tells ink from moves in the air, dots the air, and stands the letters up. The CSV has an `ink` column.
- README and `docs/benchmark.md` add a fairer comparison on planted faults, and it is a tie: 15 of 16 with sightreel and 15 of 16
  for a Claude that had the video and its own tools. The older 41 against 24 of 48 was against a Claude with only 20 frames.
- `hear turn` no longer gives half the rate when every other tone of an engine is nearly missing.
- The guide has a page of its own for boxes, timing, sound, long videos, shuffles, light and measuring.

## [0.2.0] - 2026-12-28

- `pen`: redraws what a hidden pen tip wrote, from two spots on the part of the pen that shows. Tested on one real clip so
  far.
- The clip from that test, with the tip hidden, in `examples/`, so that anyone can try it.
- The README says what leaves your computer and when another tool fits better.

## [0.1.0] - 2026-12-28

First public version.

- Commands to look (`info`, `overview`, `read`, `changes`), follow movement (`timeline`, `motion`, `track`, `turns`,
  `count`), listen (`audio`, `speech`, `sync`) and judge (`check`, `ask`, `doctor`).
- A skill and a plugin for Claude Code.
- A maker and scorer for blind tests, and a demo clip drawn from code.
