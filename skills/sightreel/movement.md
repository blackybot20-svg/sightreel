# "Is anything wrong with it?" Animations, game clips, generated video, edits

People see a bad throw, a missing shadow or a hat that jumps at once and can't say why. Single pictures look fine, so compare picture with picture.

1. `review FILE`, nothing else first (about 1,000 tokens a second of film, `--start --end` for a part). It prints technical leads, then whole pictures, the film action by action, and sudden moments frame by frame. Open **all** sheets in one step. Several films: finish one, write its findings down, then the next.
   Looking again after a fix: `review NEW --since OLD` shows only the stretches that changed. Don't pay for the whole film twice.
2. List everything in it, then follow **all** of it in one call. Read the boxes off the large pictures (rulers in source pixels), at a time when the thing is whole and in the open:
   `sightreel things FILE "red car@2.0=440,455,150,100" "left wheel@2.0=..." "lamp@7.8=..." "its shadow@..."`
   Every thing gets a row: itself at even times. Slow and side mistakes show there: it shrinks, faces the wrong way, walks with arm and leg in step, has no shadow, a wheel that stands, blades that close up. The text measures what you can't see: stops dead, jumps, reverses, a fall that doesn't speed up, partners that drift apart. Name the side things too; most missed mistakes sit in what nobody looked at. Cheap: 150 tokens a thing.
   Then put the questions that `review` prints to each.
3. One script with close looks at every doubt, opened together:
   `lab.sheet("film.mp4", (t0, t1, 1/24), (x, y, w, h), "hand.png", cols=6, width=240)`; `follow=[(t, x, y), ...]` keeps a moving thing in the middle; a list of boxes compares twins row by row.
   Doubt or not: feet and the floor under them for a step or two (read both off against a mark on the *floor*), a hold at pick-up, half way and put-down.
4. A doubt that the close look doesn't confirm is dropped, not reported "maybe". Two rounds are enough.
5. Style is not a fault: a held pose, squash and stretch, smears, a short hang in the air, steps on every second frame, simple mitten hands, a loop. A fault breaks the film's **own** rules: the same thing is right elsewhere in the film, or no style explains it. A red ring is a measured jump, most are meant (a blink, an explosion).
6. Report worst first: time from and to, what is wrong, what would fix it ("keep the cup in the hand until 4.20, let it start from there"). Say what is measured and what is your judgement, and name what you didn't look at. For sound: `sync` and one `audio` picture; more on technical leads in [faults.md](faults.md).

## How real bodies and things move (measured on recordings of people)

For the "body" and "speed" questions. A cartoon may push these to about double; the order and the shape of the curve still hold.

| | typical | usual range |
|---|---|---|
| hand from A to B | fastest half way, 1.8 times its average speed, on a slight bow | peak at 36 to 66 % of the time |
| throw | wind-up 0.8 s, swing 0.28 s; half of top speed at half of the swing; released at the top | swing 0.15 to 0.45 s |
| after a throw or a blow | the hand still has 64 % of its speed 0.1 s later | it never stops dead |
| what leads | hips and chest, then elbow, then hand | 0.04 to 0.13 s apart |
| walk | cycle (two steps) 1.1 s, step 0.8 leg lengths, each foot down 61 % of the time, hips bob 4 % of the leg | |
| run | cycle 0.76 s, each foot down 35 %, both in the air twice a cycle, bob 11 % | |
| jump | crouch 0.48 s, push 0.27 s, landing gives way 0.18 s | |
| lift | heavy: fastest late (60 % of the rise), hips before shoulders; light: early (36 %) | |
| sit, stand up | the chest leans 18 to 23 degrees forward first, 0.8 s | |
| turn to look | 0.2 s + 0.03 s for every 10 degrees; the head first, then the chest | |

- **Standing foot**: its place on the *floor* stays the same, the camera taken out. Travel per step should be about the distance between the feet.
- **In the air only gravity counts**: steps from frame to frame stay equal sideways and grow by the same amount downwards, up slows and down speeds up, in one curve. The fall time tells the size of the scene: h = 4.9 t² metres.
- **Bounces** get lower and come sooner, by the same share each time.
- **A swing** is fastest at the bottom and rests at the ends. **A hanging or trailing thing** lags behind what holds it.
