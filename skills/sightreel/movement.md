# Does it move right? Animations, game clips, generated video

Viewers see a bad throw at once and can't say why. Single frames look fine, so you have to go through the pictures in order.

1. `review FILE`. It gives the story on a few sheets, then the moments in which something starts, stops, turns or parts suddenly, close up and frame by frame: one row each. Read **all** of them, left to right. About 20,000 tokens for up to half a minute; `--start --end` for a part, `--budget` for more. It is a finder, not a judge: slow mistakes (a sliding foot, a thing that floats, a wrong hold) are on the story sheets, not in the rows.
2. Write a list of the actions with their times: who does what to what. A throw, a hit, a fall, a step, a grab, a landing, a door, a thing that appears. Then judge each one with the seven lines that `review` prints. One line each, also when it is fine.
3. A red ring is a measured jump: compare that picture with the one before. Is it meant (a blink, an explosion, a cut: most are), or did a thing leave its path, turn, change size or come from nowhere?
4. Every doubt gets a close look, each frame, cropped so that hand and thing fill the picture:
   `lab.sheet("film.mp4", (18.6, 19.0, 1/24), (x, y, w, h), "throw.png", cols=5, width=290)`. Read places off it and compare numbers:
   - **release**: how far is the thing from the hand in each picture, how fast is the hand? It may only part when the hand is at its fastest, and it starts where the hand is, along the hand's line.
   - **flight**: the steps from picture to picture. In a free flight they stay equal sideways and grow by the same amount downwards. A step twice its neighbours is a jump. The angle goes on turning one way.
   - **standing foot, held thing**: the distance to the floor mark or the hand stays the same.
   - **contact**: the first picture in which they touch, and whether the hit one moves in that same picture or the next. Overlap that grows is sinking in; parts that show on the wrong side cut through.
5. Look at what isn't the main thing too: the free hand, the other foot, eyes, straps, tails, smoke, letters. Do things go through each other when they pass?
6. Style is not a fault: a held pose, squash and stretch, smears and blur in a fast move, a cartoon hang in the air, steps on every second frame that go through the whole film. A fault breaks the film's own rules once.
7. Report: worst first, time from and to, what is wrong, what would fix it (for example "keep the pan in the hand until 18.88, then let it start from there"). Say which are measured and which are your judgement. Name what you didn't look at.
