# Long videos (over about 2 minutes)

`index FILE` once, first. It reads every frame and the whole sound track (about 1 minute of waiting for 20 minutes of video; progress lines on stderr) and gives:
- a table: scene number, start-end, how many pictures, speech, what it sounds like
- scenes that may show the same place, and neighbours that may be one scene cut in two by a hand or a camera move
- `index_1.png ...`: every scene has at least one tile, labelled [scene] seconds. None lies inside a dissolve
- `brief.png`: what was there for a moment and gone (a caption, a pop-up, frames from elsewhere), at most 3 a scene

Read the text and all sheets once (about 13,000 picture tokens for 20 to 30 minutes), then only zoom. Calling it again prints the kept text at once.
`--scene 12` or `--scene 12-14` works in stills, read, audio, compare and the rest instead of --start and --end.

| question | do |
|---|---|
| when does X happen | pick EVERY scene that could hold it from the sheets, not the first. Then one `read --times 217-238,843-877 --fps 1 --size 236` over all of them, then 3 fps around the edge |
| order of events | find each one like that; answer only with a time for each |
| how many scenes show X | go through the table scene by scene and write yes, no or unsure for each; look into the unsure ones with 3 or 4 frames. For something you can hear, `index FILE --find clap` lists every scene, also faint ones. One tile a scene hides short actions: a count from the sheets alone comes out one too low |
| a text, a sign, a wrong picture shown for a moment | `brief.png`. Not in it: `index --brief 80`. The whole picture replaced: read one frame there, then find the same place in the sheets |
| which scene comes back, what is different now | the "same place" line (over 0.7 likely; lower ones are leads), then `compare --times A,B` or one read with both times |
| what is heard, and when | the table, `--find WORD`, then `audio --start --end` 10 s around it. The names are guesses: compare the first two or three with the picture |
| a sound that doesn't belong | nothing in the picture makes it, and in the `audio` picture its background switches on and off at once, like a block. Look at each odd name in the table, also weak ones (engine, breathing, snoring can all be a motor) |

Traps
- Two scenes can both fit a description (two people breaking eggs). Say so and give both times.
- A tile shows a state, not an action. Look at the frames before you say that something was put, taken or launched.
- `overview`, `changes`, `check` compare every frame at full detail: on a long video use them with --start/--end or --scene.
- Missed so far: a small plain shape over a picture that moves, and a dissolve into a scene that is moving fast (two scenes then share one number).
