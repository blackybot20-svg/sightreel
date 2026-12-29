# Reading a pen whose tip you can't see

`sightreel pen` works out what a pen wrote when the tip and the paper are out of the picture. It follows the part of the pen
that shows and redraws the path of the tip, for you or Claude to read.

```bash
sightreel pen clip.mp4 --start 1 --end 6 --pen 415,290,790,745,90
```

`--pen` is five numbers read off the frame at `--start`: `x0,y0` the very end of the pen, `x1,y1` as far down it as shows in
every frame, both on its middle line, and its width in pixels.

## How it works

1. **The whole pen is followed**, not a spot on it. Every pixel of the visible part helps to measure place and lean, to a
   small part of a pixel. A plain pen looks the same all along, so the command also looks for the place where it stops, in
   the mix of colours that sets it off best from what is behind it.
2. **The camera comes out**, if there is steady background to be found. If not, a warning says so, and `--still x,y,w,h`
   boxes help.
3. **The tip lies on the line through the pen.** How far along is the reach. The command guesses it from the pen's width,
   because most pens are about 14 times as long as they are thick, and tries others near it.
4. **Moves in the air are told from ink.** A small network looks at how the end of the pen moves and says when it writes. It
   learned that from simulated pens only. Air moves come out dotted. It also has a say in the reach.
5. **The path is made level**, whatever the angle of the camera: writing goes about as much up as across, and it moves on in
   one direction.

You get a check picture of the followed pen, a picture of the path at the likeliest reaches, and a CSV with the numbers. The
lowest panel shows the path as the camera sees it, for drawings. The CSV holds the time, the path of the tip at every reach
(`x_2.4`, `y_2.4`, before it is made level), the two ends of the visible pen, the match and `ink` (1 or 0).

If the tip shows at some moment, `--tip T:x,y` measures the reach there instead of guessing it from the pen's width.

`--also T:x0,y0,x1,y1` tells the command where the pen is at another time, for when it gets lost.
The other way, with two boxes `--top` and `--low` on marks of the pen and `--still` boxes on the background, is still there. When
the pen has clear marks, run both and compare.

## What was tested

**With the older two boxes,** one real clip of 4.8 seconds, from a stock video, cropped so that the tip and the paper never
show. Six fresh Claude sessions got the same crop and the same question: which English word is being written?

| | first guesses | sure, out of 100 |
|---|---|---|
| with `sightreel pen` | weekly, weekly, weekly | 95, 90, 94 |
| all 115 frames, no tracking and no other tool | control, dream, control | 4, 4, 12 |

The word on the page is "weekly". The sessions with the command chose their own boxes and reach.

**It is one clip, and the command was worked out on it.** It shows that the idea works. It does not show how often.

**The whole pen with `--pen`** has been checked on simulated videos with a known path, not yet scored on real ones.

**Ink and air**, on simulated pens the network never saw: it recognised 96 of 100 moments of ink and 95 of 100 in the air.
Going by speed alone, a rule gets 59 of 100 right. None of that is real footage.

## Where it fails

- **When little of the pen shows, far out of focus or in a reflection.** We tried six clips made by someone else as a hard
  test, with pens behind bottles, in window reflections and far out of focus. Claude read 2 of 6 with code it wrote itself,
  and 1 of 6 with a rebuilt and more elaborate version of this command. So far the command is no help there.
- **When the pen lifts, now and then.** The network can miss a stroke or draw a move in the air. With `--top` and `--low` there
  is no such help, and fast parts are only drawn pale.
- **When the clip starts or ends far from the writing.** Reaching for the paper looks like strokes. Cut close.
- **When the writer turns the pen.** The command takes a fresh picture of the pen now and then, and prints the worst match.

Use it on your own recordings, or on people who agreed to it.
