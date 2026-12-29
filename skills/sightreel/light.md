# What light tells: `match`, `light`

| the question is about | go to |
|---|---|
| which of these videos was playing, when the clip shows only a wall, a paper or a room it lights | `match CLIP VIDEO1 VIDEO2 ...` |
| do two recordings show the same moment under the same light, and how far apart they start | `match A B` |
| where a clip comes from in a longer video | `match CLIP LONG --picture` |
| when a lamp or the room light goes on or off | `light FILE`, then the `read --times` it prints |
| which lamp blinks, how fast, in what pattern | `light FILE --box red=x,y,w,h --box green=x,y,w,h` |

These compare light over time with files the user already has. They can't show what was on a screen, and must not be used to find out what somebody watched or typed. If the user's own videos are not given, say that there is nothing to compare with.

`match` has been tested on simulated walls only. No real wall has been tried, so say that with an answer.

## match
- Every video gets the evidence at its best start. "By luck" is what the same videos reach when played backwards, which can't be right. Trust the ANSWER line: `clear` = 1.5 times the next best explanation, `maybe` = 1.3 to 1.5, `none of these` below that. Don't name the top row when the answer is "none": there is always a top row.
- Check the picture: blue (what that video would cause) must jump where yellow (recorded) jumps, several times, not once. The second panel shows how a wrong one looks.
- "Colours fit but the brightness does not follow": treat as not found until another part of the clip agrees (`--start --end`).
- Things that move in front are left out by themselves when they fill less than about half the picture. Otherwise put `--box` on the wall. Never put the box on the screen or on a reflection of it.
- How long: 10 s is enough in a dark room, 20 to 30 s with the room light on, 60 s or more when the brightness swings by less than 2% (the first line says how much). Under 5 s there is no safe answer.
- Cuts carry the evidence. A video with one unbroken shot and even light can only be told in a dark room.
- The start is good to about 0.05 s. Speeds 1 and 25/24 are tried; for others `--speed 1.25,1.5`.
- The first run on a long video reads it once (22 minutes at 480p: about 30 s); after that seconds.
- `--picture`: over 0.9 is the same footage, 0.8 to 0.9 heavily changed, wrong places reach 0.75. Finds it also cropped to the middle, mirrored, recoloured, with a caption bar, from 2 s up. Not when sped up, turned, or shrunk into a frame.

## light
- ON or OFF comes from the brightest patches, because a camera darkens everything else when a lamp goes on: in the frames the room can look DARKER with the lamp on.
- One switch often looks like two: the jump, then the camera's answer within a second. The tool joins them; do the same when you count on frames.
- A weak lamp in daylight (only its shade or the paper under it changes) is missed. When there is a lamp in the picture and nothing is listed, `read --fps 0.7` and look at the shade in each tile, then `light --box` tight on the shade for exact times.
- Weaker moments and "may blink" are leads: a hand near the camera does this too. Look before you count.
- Without a box only clear blinking of five or more pulses is listed, and small lamps in front of moving things are missed. Name the lamps yourself with `--box` whenever you can see them.
- Blinking: "as short as one frame" means that the true rate may be higher than the video can show. A box should hold one lamp and little else; the ring around it is used to take out what drifts.

## A fair real test clip (for the user to film)
1. Take 6 to 8 videos of your own, each 1 to 3 minutes, with cuts every few seconds. Send all of them; say which one was played only after the answer.
2. Put the screen at full brightness 0.5 to 1.5 m from a plain light wall or a sheet of white paper. Evening light, one steady lamp at most, no TV or daylight changing.
3. Lay or lean the phone still, fill the picture with the wall or paper only. The screen, its reflection and people must not be in the picture. Lock exposure if the phone can.
4. Start one video at a random second and film 30 to 60 s at normal speed. Write down the video and the second.
5. Film four: (a) lamp off, (b) lamp on, so that you hardly see the flicker, (c) lamp on with a hand or a person passing once, (d) a video that is NOT in the list you send.
6. Send the original files, not a messenger copy.
