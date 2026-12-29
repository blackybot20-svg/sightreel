# When an action starts or ends

1. Find the moment in `overview`, `stills` or `read --fps 1`. Then `edges FILE --at T` (3.5 s to each side) or `--start S --end E`, one call, one picture (~2,700 tokens): 5 frames a second of the part that moves, with a curve of how much moves on its own. Leave about 1.5 s before and after the action. `--crop` when several people move or the tiles are small, `--whole` when something outside the part shown matters.
2. Say for every frame which phase it is: before, reach, take hold, act, put down, let go, after. Only then pick the two times.
3. Read the question for which span it means. "When does she pour" and nothing more: the whole action, from taking hold of the bottle (or setting off, if it is already in the hand) to letting go of it. "When does the water flow", "when does it hit": the core. Say which one you give; the difference is often 1 to 2 s at each end, far more than any error in reading.
4. Clapping, typing, a hit or a throw have no taking hold: first such movement to the last.
5. When the hand holds on after the act (a glass put down but still in the hand), the action lasts until it lets go or turns to something else.
6. An act done in several goes (three tears, two strikes) counts from the first to the last go unless the question says otherwise.

## Traps
- A quick hit or tap between two frames of the 5 fps sheet looks like nothing happened: when the question says there is a hit, `read --fps 15 --crop` before you decide where it is.
- Name which object and which event you timed. Several things in a clip can fit the same word (salt shaken into a bowl, an egg emptied into it: both "pour").
- The curve shows where something moves, not where the action starts. Marked edges sit on its dips little more often than chance, because hands flow from one act into the next. Never take an edge from the curve or a sound alone.
- A sound marks the contact, not the edge. When something is put down, the hit is heard about when the hand lets go, but the action began roughly 0.4 to 1.2 s before.
- "Breaks", "opens", "tears" have loose ends: does it end when the thing is open or broken, or when the pieces are put away? Say what you counted.
- `read --fps 5` over the same seconds is nearly as good; `edges` saves choosing the crop and shows sound and motion beside the frames. What matters is close frames past both ends and knowing which span is meant.
