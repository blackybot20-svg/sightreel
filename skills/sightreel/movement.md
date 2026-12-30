# Does it move right? Animations, game clips, generated video

Viewers see a bad throw at once and can't say why. Single frames look fine, so go through the pictures in order.

1. `review FILE`. About 24,000 tokens for up to half a minute (`--start --end` for a part, `--budget` for more). One film at a time, and write your findings down before you open the next. Read **all** sheets, left to right:
   - **story**: zoomed to where things happen, at least 6 pictures a second, every frame in fast actions. Slow mistakes are only here: a sliding foot, a gap under the feet, a knee that bends back, a rider that stays still in a rocking boat.
   - **close-ups**: one row for each moment in which something starts, stops, turns or parts suddenly.
   - with `--paths` also **paths**: one dot a frame, blue first and red last, camera taken out. The spacing is the speed: for flights, throws, bounces.
2. Write down every person, creature and thing, then go through the lines that `review` prints for **each** of them. Most missed mistakes sit in things nobody looked at: the belt under the box, the shadow, the second hand, the back wheel, the waiting figure. Compare twins with each other, and the first second with the last.
3. A red ring is a measured jump: compare with the picture before. Most are meant (a blink, an explosion). Is this one?
4. Small and slow things don't show on any overview. Always make these close looks, doubt or not, one sheet each, the thing filling the picture: `lab.sheet("film.mp4", (t0, t1, 1/12), (x, y, w, h), "feet.png", cols=6, width=240)`
   - the **feet** and the floor under them, for one or two steps of everyone who travels. The box stays put in the picture: pick a mark on the *floor* and read both off. (The far background moves at another rate than the floor.)
   - every **wheel, gear, belt, screw, rope** while it runs: which way does it turn, which way does the thing go? `follow=[(t, x, y), ...]` keeps a moving wheel in the middle.
   - every **hold**: the hand or hook and the thing, at pick-up, half way and put-down. **Knees and elbows** in every deep bend.
   - each **shadow** when its owner turns round, stops or leaves the ground; each **long stiff part** at two far apart moments, with its length read off.
   Then check every doubt the same way at each frame. A doubt that the close look doesn't confirm is dropped, not reported "maybe".
5. Style is not a fault: a held pose, squash and stretch, smears, a short hang in the air, steps on every second frame, simple mitten hands, a loop. A fault breaks the film's **own** rules: the same thing moves right elsewhere in the film, or no style explains it.
6. Report worst first: time from and to, what is wrong, what would fix it ("keep the pan in the hand until 18.88, let it start from there"). Say what is measured and what is your judgement, and name what you didn't look at.

## How real bodies and things move (measured on recordings of people)

For the "speed", "steps" and "pose" lines. A cartoon may push these to about double; the order and the shape of the curve still hold.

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
