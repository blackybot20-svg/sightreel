# Measuring with sound: `hear FILE WHAT` (add `--start/--end` around the moment)

| question | run | read |
|---|---|---|
| from how high was it dropped, how bouncy is it | `hear FILE bounce` | "DROPPED FROM" with its range, "each bounce keeps". Then look at the frame at "let go near" and, if you see it leave the hand, run again with `--released TIME`: that is a direct measure |
| how full does the glass get, when is it full | `hear FILE fill --width CM --height CM` (inside) | the table; dots must lie on a bright climbing band. Without `--height` only the air left in cm, which is still good |
| how fast does it turn, what is wrong with the machine | `hear FILE turn --cylinders 4` or `--blades 3`, with `--against HEALTHY` if there is one | "TURNS", then "repeated knocks": once a turn = shaft, crank, blade; every second turn = valve gear or one cylinder; not a whole number = bearing or belt |
| how fast did it drive past | `hear FILE pass` | "SPEED" with its range; all tones must fall together once |
| how far was the lightning, the explosion | `hear FILE gap` (or `--seen 3.2 --heard 9.4`) | distance; check that the bang belongs to the flash |
| big or small room, is there a wall | `hear FILE room` | "tail" and "ECHO", from claps or bangs |
| clock, drip, pump, metronome, pendulum | `hear FILE beat` | period, uneven tick and tock, length of a pendulum |
| 50 or 60 Hz mains | `hear FILE hum` | only believe "MAINS HUM" |
| what goes on in the background | `hear FILE faint` | names are families; "steady tones" and "goes up / down near" are surer than names |

Drop heights have been checked on made-up sounds only, the rest mostly so. Say that with a number that matters.

## How to judge
1. Every mode says CLEAR, FAIR, WEAK or NOT FOUND. Say CLEAR as a result with its range, FAIR only if the picture (video frames or the saved spectrogram) agrees, the rest not at all.
2. The command never knows WHAT made the sound. `bounce` calls a chain FAIR now and then where nothing bounces (1 of 71 clips of people handling things, CLEAR in none), a siren also "climbs" like a filling glass. First make sure from the picture that something bounces, fills or turns.
3. Give the numbers that you can see: vessel width and height, cylinders, blades, the moment of release. A mug is 8 cm wide, a tumbler 7 to 8, a champagne flute 5 to 6.
4. `turn` without a count gives a list of possible speeds. "the whole waveform comes back N times a second" with a whole number of base beats tells the cylinders of an engine.
5. Machine findings are leads. Say "this pattern usually points to", never "the bearing is broken". A small unevenness between cylinders is normal; a swing that is new against an older recording is not.

## Traps
- A thing thrown or pushed down is not dropped: the height is then the one it would have needed. Things that wobble or roll to rest also have shrinking gaps, but no height.
- Bottles and jars with a neck, and a second band at 3 times the pitch: the cm are wrong, the end of the climb is still right.
- Hot water: the air is warm and carries sound up to 5% faster, so there is a little more air than printed.
- `pass`: tyre and wind noise have no tones. Fine for motorbikes, sirens with a steady note, horns, trains, propellers. Wailing sirens and gear changes fool it.
- `turn` also hears a fridge or fan in the background. A steady rate just under 50 or 60 (49.1, 58.2) is a mains motor, and it is what you get when the machine you mean is quieter.
- `turn`: 49.8-50.2 or 59.8-60.2 (and twice that) is electric hum until proven otherwise. A phone loses tones under 100 Hz; the base rate is still found from the higher ones.
- Phone apps with noise removal destroy the background and the tail: `faint` and `room` then say nothing about the place.
- Don't use sound to work out what somebody types or enters on keys: the tool doesn't do it, and it isn't to be done by hand from hit times either.

## For a fair test, record
- bounce: a golf ball or hard rubber ball let go (not thrown) from a measured 50 to 150 cm onto stone or tile, phone within 1 m, 5 or more bounces, no talking. Five drops.
- fill: a straight glass on a table, tap or jug, phone 20 cm away, a ruler line at the final level; inside width and height measured.
- turn: 10 s at a steady speed, phone 30 cm away, twice: healthy and faulty, or a fan on two settings with the blade count; a rev counter or a slow-motion video for the truth.
- pass: standing 5 to 15 m from the road, 4 s before to 4 s after, a friend at a known steady speed, best a motorbike or a held horn.
- gap: a friend who claps two boards 100 to 300 m away, in the picture.
- room: three claps, then silence for 2 s after each. beat: a pendulum of measured length with a click at each end.
- faint: 20 s with somebody talking while a fan or fridge is switched off at a noted time.
