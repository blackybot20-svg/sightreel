# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org).

## [Unreleased]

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
