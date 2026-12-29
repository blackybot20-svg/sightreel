# Any question, a few lines of Python

For everything that has no command of its own: how far, how fast, how often, how many, in which order, at the same time or
not, the same or different, which law it follows. You write a short script; the hard parts are ready. Needs
`pip install 'sightreel[lab]'`.

    sightreel all clip.mp4 --start 3 --end 9   # twelve frames with source pixels along the edges, cuts, camera, sounds, writing
    sightreel run ask.py                       # your script; `lab` is already there
    sightreel blocks                           # code kept from earlier questions, if there is any

## How to work
1. **Look once**: `all`, or in a script `f.draw([], "look.png", times=[...], box=...)`. Read places off the yellow numbers.
2. **Say what would prove it.** One line: which number, of which thing, between which moments, on what scale.
3. **Measure it** with a script. Open only the stretch you need (`start`, `end`), then every frame counts.
4. **Look again**: `f.draw([m], "check.png")`. Is the box on the right thing in every tile? If not, give more boxes.
5. **A second way**, one that can fail on its own: another point, another block, the sound, the frames around the moment. Two
   ways agree: answer. They don't: find out why first.
6. **Say how sure**, with the spread you saw. "It can't be told from this" is an answer when the scale, the moment or the
   thing is not in the picture. Say what would settle it.
Then stop: no third way, no polishing. When a block fails its second look, narrow the stretch or the box, or give it better
boxes. Only when that fails too, write your own.

## The blocks (places and boxes are always x, y, w, h in source pixels, times in seconds)
    f = lab.open("clip.mp4", start=3, end=9)     # up to 640 frames of about 30 a second; print(f) says if frames were skipped
    f = lab.open("clip.mp4", 3, 4, rate=120, box=(x, y, w, h))   # every frame, only a part: small or fast things
    f.cuts                                       # exact first frame of each new picture
    m = f.follow({3.2: box, 6: box}, "cup", gone=[4.4])   # a thing you point at. two or more boxes: only between them
    m = f.track(name, times, boxes)              # from boxes you read yourself; places between them are straight lines
    f.points(box, t)                             # single points as Tracks: shaking, stretching, parts of one body
    f.turning(m)                                 # degrees over the ground (minus: to the right). .seen: share of frames
    f.like(box, t)                               # 1 while a place looks as at time t: taken, put back, opened, covered
    f.value("bright", box=... or track=...)      # a number for EVERY frame; "change", "red", "sharp" or your own function
    f.slit((x0, y0), (x1, y1), "slit.png")       # one line over time: when, how often, a level, a stream, tiny moves
    f.movers                                     # Tracks found by themselves: only for a resting camera and few, whole things
    f.camera["pan"], ["tilt"], ["zoom"], ["roll"]    # Series. With a big thing close by: f.ignore(m) first
    g = f.plane([(x, y) x4+], [(X, Y) x4+], at=t, unit="cm")     # floor, table, wall
    m.on(g, foot=True)                           # the Track in real sizes; g.real(points, t); g.picture(t, "top.png")
    f.text(times, box), f.frame(t, box), f.frames(times, box, width)
    f.sound.hits, .beat(), .loud, .attack, .band(lo, hi), .heard(a, b), .samples(a, b)
    f.draw(things, "check.png", times, box);  lab.plot([series], "p.png", marks=[times])

A **Track** has .t .x .y .w .h .sure (0: only a guess) and speed(), length(), stops(), turns() (bounces, corners),
crosses(a, b), apart(other), between(a, b), series("x"), scaled(cm_per_px, "cm"). x and y have the camera's move taken out.

A **Series** has .t .y and period() (rhythm, count of cycles), peaks(least), dips(least), steps(least), above(level),
spectrum(), rate(), smooth(s), at(t), between(a, b). `least` is how far something must stand out, in the Series' own unit.
fit("line" / "fall" / "decay" / "swing") gives each number with its plus or minus; a `miss` far above the `noise` means that
the law is wrong. `lab.line_up(a, b)`: how much later b runs than a.

## Where a real size comes from
A thing of known size at the same distance; four points of a flat surface; two sizes on one line; gravity: something in
free fall speeds up by 981 cm/s² (fit("fall"); slowed or sped-up clips give a wrong scale); a
known rate (mains flicker, a clock hand). For ratios of things on one flat surface any
rectangle on it will do. Without any of these, answer in body lengths, frame widths or ratios.

## Traps
- Pixels per second near the camera and far away are not the same speed. Use a plane.
- The middle of a box moves when the outline changes (an arm, a shadow). Follow a point that belongs to the thing.
- A big moving thing in a hand-held clip steals the camera. Something fixed must show a speed near 0; else `f.ignore(m)`.
- Half the frame rate is the fastest rhythm you can see; a wheel can seem to stand still or turn back.
- A sound comes 3 ms later for each metre. Clips from the net can have shifted sound.

When a script answered a new kind of question and both ways agreed, keep its function for next time, without the names
of this clip: `lab.keep("ask.py", "name", "what it answers", "how it was checked")`.
