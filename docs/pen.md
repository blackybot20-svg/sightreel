# Reading a pen whose tip you can't see

`sightreel pen` redraws what a pen wrote when the tip and the paper are out of the picture.

```bash
sightreel pen clip.mp4 --top 375,235,90,85 --low 690,610,120,140 \
    --still 230,110,150,110 --still 550,40,200,110 --still 250,640,150,110
```

## Try it

[`examples/pen-puzzle.mp4`](../examples/pen-puzzle.mp4) is the test clip from below, twice in a row, with the tip and the paper
hidden. The answer is further down this page. From a copy of this repository:

```bash
sightreel pen examples/pen-puzzle.mp4 --end 4.79 --top 418,365,73,69 --low 674,670,97,114 \
    --still 300,263,122,89 --still 560,206,162,89 --still 316,694,122,89
```

It takes a few seconds and prints where it put the drawing.

## How it works

1. **Two spots on the pen.** `--top` is a box around its very end. `--low` is a box around a second mark, as far down the pen
   as shows in every frame. Both boxes are read on the frame at `--start`.
2. **The camera comes out.** `--still` boxes sit on background that nothing covers. Two or more take out sliding, zooming
   and turning.
3. **The tip lies on the line through both spots.** How far along it lies is the reach: the distance from end to tip, divided
   by the distance from end to the low spot. You rarely know it, so several are drawn. With the right one the letters stand
   on one line.

You get a check picture with the followed spots, a picture of the path at every reach, and a CSV with the numbers.

## What was tested

One real clip of 4.8 seconds, from a stock video, cropped so that the tip and the paper never show. Six fresh Claude
sessions got the same crop and the same question: which English word is being written?

| | first guesses | sure, out of 100 |
|---|---|---|
| with `sightreel pen` | weekly, weekly, weekly | 95, 90, 94 |
| all 115 frames, no tracking and no other tool | control, dream, control | 4, 4, 12 |

The word on the page is "weekly". The sessions with the command chose their own boxes and reach.

**It is one clip, and the command was worked out on it.** It shows that the idea works. It does not show how often.

## Where it fails

- **When little of the pen shows.** We also tried six clips made by someone else as a hard test, with pens behind bottles, in
  window reflections and far out of focus. Claude read 2 of 6 with code it wrote itself, and 1 of 6 with a rebuilt and more
  elaborate version of this command. So far the command is no help there.
- **When the pen lifts.** A pen in the air still moves. Fast parts are drawn pale, but the path itself doesn't know.
- **When the camera is low.** Letters come out squashed.
- **When a spot rolls out of sight** because the writer turns the pen. The command prints the worst match, so look at it.

Use it on your own recordings, or on people who agreed to it.
