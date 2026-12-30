# The ready solvers: what they give, how to trust them

Write the lines into a file and run `sightreel run ask.py`. Places are x, y in source pixels, boxes x, y, w, h.

## lab.source(edit, films, shots=None, proof="proof.png")
Gives one Source for each shot: `.start .end` in the edit, `.film`, `.at` (second in that film of the picture seen first), `.speed` (minus: backwards), `.mirrored`, `.zoom`, `.turn` in degrees, `.sure`, `.next_best`, `.way` (3x3, edit pixels to film pixels). It finds the cuts itself, or takes yours as `[(0, 2), (2, 4.3)]`. It copes with colour looks, crops, a screen filmed by hand, any steady speed from 0.2 to 5 times.
- About 80 s for a half-minute edit against two minutes of film. Trust a shot when `.sure` is at least 0.25 and 1.3 times `.next_best`. `.film` None: from none of the films.
- Not for speed that changes inside a shot, or a shot in which nothing moves: there the film is right and the second is open.
- Proof: `proof=` draws three moments of every shot, each beside the film's frame in the same view. Same pose in all three pairs: done, no check of your own.
- Print the shots: each says clear or UNSURE. Give `shots=` when you know them: then it is exact to the frame.

## s = lab.steady(film, start, end, rate=15, at=T, only=[boxes], leave_out=[boxes])
Lays every frame over the frame at T. Everything is measured against that one frame, so nothing adds up. `print(s)` says within how many pixels it is still, and where it failed. All places are then pixels of the frame at T.
- About 1 s for 3 s of film, once: it is kept for the next script. `s.empty("empty.png")` is the place without what passes through. `s.frames([t, ...], box)`, `s.crops([(t, x, y, "label"), ...], "crops.png")` for a close look at many moments at once, `s.film("steady.mp4")`. `s.M[j]` maps a resting place to its pixel in frame j (`s.t[j]`).
- It holds one flat or far-away scene. A camera that walks through a room has no single picture to rest on: use `lab.open` in short parts. When big things move, name what rests with `only=`.

## S = s.strips({"name": [(x, y), (x, y), ...]}, wide=5)
Walks each path in every frame. Draw paths on `empty.png`: along the middle of a lane, round a ring (end where it began), down a tube. `lab.draw_strips(S, "strips.png", start, end, rows=[...], per_s=25)` gives pages with time to the right, the path upwards and the light evened out: everything that goes along the path is a slanted line in its own colour. Steep is fast, level is standing, a gap is something in front.
- For who goes where: put the stretches on one page in the order they are travelled, `rows=[("in", 200, 400), ("ring", 0, 150), ("ring", 300, 420), ("out", 0, 200)]`, 20 to 40 s a page. `wide=` as wide as the things are.
- `S["name"].passes(d)`: what goes past the point d pixels along the path, as (t, speed, long, colour, clear). Only a lead, never the count: dark things on a dark road, small ones and queues are missed, up to half of them on a busy road. Count the lines in the picture.
- Who came out where: match lines by colour, length, travel time and order, then check that what went in equals what came out plus what is still inside, and look at all pairs once with `s.crops`.
- `S["name"].series(d)` is a Series: period(), peaks(), above().

## late, clear, table = lab.heard_from(film, boxes, parts=None, late=(-0.3, 1.0))
For every part (start, end) the boxes in order of how well movement, and above all its sudden stops, fits the sound, `[(box number from 0, score), ...]`, and the one delay that serves all parts.
- About 30 s for 100 s of film. Trust a score of at least 0.12 that is twice the next one; the others need a look: `lab.sheet(film, [times of the hits minus late], [the two or three boxes], "look.png")`. Rubbing, paper and long tones have no sharp moment: look there.

## lab.same_sound(film, known, asked)
`known`: [(start, end, name)], `asked`: [(start, end)]. The names for each asked sound, nearest first. Who speaks is surer than which word: when the two nearest are within 10 %, compare the spectrograms (`audio --close`) or how the word begins and ends.

## lab.sheet(film, times, boxes, "sheet.png", cols=, width=, names=, follow=)
times: a list, or (start, end, step). One box: tiles in reading order. A list of boxes: one row for each. `follow=[(time, x, y), ...]`: the box rides along with a thing whose middle you read off at a few times (a wheel, a hand, a flying pan).
