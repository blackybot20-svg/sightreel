# Hidden order: cards, cups, tiles, stacked things

Use when the question is "which card is at place 14", "where is the ball after the shuffle", "how many sheets are in the pile". Read what shows, write it down as notes, let `order` carry it through. Never carry 52 cards in your head.

## Which command
| question | run |
|---|---|
| the order at the start (a fan, a row) | `read --times T --sharp --crop x,y,w,h --pieces 3`: overlapping, enlarged pieces |
| how many cards (sheets, tiles) in a packet | `layers --at T --box x,y,w,h --box x,y,w,h --count 52`: a narrow upright strip on each packet's edge. Gives layers and share by height |
| how two riffled packets lie in each other | `layers --at T --left BOX --right BOX --count 22,30`, at a moment after the last card fell and before the push. The strips sit just outside the overlap |
| in which order the cards fell | `layers --falls --start S --end E --left BOX --right BOX --count 22,30`, from "both packets held up" on |
| who is where after all that | `order notes.txt` |

## Notes for `order`
```
start: 7H 2C KD ? 10S/10C 4? ...     top one first. ? = not read, 4? = suit not seen, 7H? = not sure
riffle top=L split 26+-1 face 9C: R3 L1 R2? (L1 R1) ?5+-2 L4
cut 18+-1 face KD
ask 1 5 10-14 7H
```
- `riffle`: top = the side where the upper packet went, split = how many cards it has, face = the card seen under it. Runs from the BOTTOM of the finished deck. `R2?` = may be one off, `(L1 R1)` = order of these unknown, `?5+-2` = about 5 cards nobody saw. Without runs it assumes an ordinary riffle.
- `cut N`: N cards off the top go under the rest. Also `overhand 5 8 12`, `turn`, `swap 1 3`, `swap 1 2 0.7 or 2 3 0.3`, `move 5 to 1`, `seen 7H 1`, `things 52`.
- Cups: `start: ball empty empty`, then `swap 1 3` for each swap.
- The number behind an answer is the share of tries that fit all notes. Pass it on. 0.02 is a bare guess for 52 cards.

## How to work
1. Fan: read every card. Two lines close together with no sign between them = a hidden card: write `?`. Count to 52. The missing cards are named by leaving them out, so `?` costs little, a wrong card costs a lot.
2. Which end is the top? A deck fanned face up from left to right and then turned over has the LEFT card on top.
3. Each split: `layers --box` twice (counts must add to 52), note which side the UPPER packet went, and look at every frame of the lift for a face: `read --fps 15 --crop`.
4. Each riffle: `layers --left --right` at 2 moments and compare. Open the picture. Boxes must hold lines of one side only and reach over the whole pile.
5. Run `order` after every step. A face that "hardly fits" means an earlier note is wrong: go back, don't shrug it off. A face right at the seam (24 or 25?) also mends a run.
6. Answer with the card and its chance.

## Traps
- One card too many or too few in a run shifts every place above it. So a wrong run hurts far more than a wrong card. If `layers` prints a second reading, look where the two part and mark those runs `?`.
- Under 2.5 px a card, neighbours melt together. Runs called sure can still be wrong there: mark thick lines `?` and lower your trust.
- Take the woven picture when nothing falls any more. Ghost lines = a card was still in the air; choose a later moment.
- `--falls` is the weaker way (a few cards slip by one place). Use it when a hand covers the pile. The part of the pile above the hand can still be read with `--left --right` without `--count`; join both lists there.
- At 30 fps two sides often drop in the same frame: that order is not in the video.

## Limits: say them
Needed: all faces (or nearly) shown once, the edge of the pile in view at 2.5 px a card or more, each split and cut in view. If a riffle isn't seen at all, one riffle leaves about 1 in 6 for the best guess, two about 1 in 10: say it's a guess. Off camera, under the table, or a false shuffle: can't be known. All of this was tested only on drawn clips, never on real footage.

## A real clip for a fair test
- Film: phone on a stand, camera at table height, square to the long edge of the deck, 60 fps or more, 4K or 1080p with the two packets filling the width (52 cards should be 130 px high or more), light from the front, dark plain table, no filter, one take without cuts.
- Do: a freshly mixed deck fanned face up for 2 to 3 seconds so that every corner shows (from above is fine: tilt the phone, or use a second phone that runs through). Square it, turn it over. Two slow table riffles (2 seconds each) with the hands behind the pile; leave the woven packets still for a moment before the push. One cut, both packets on the table for a moment.
- Answer: right after filming, deal the deck face up from the top and write down all 52 cards, place 1 = top. Photograph them. Keep that list away from the reader. Before reading, somebody else picks 8 places at random. Also note for yourself: top card before the shuffle, sizes of the packets.
- Make three: easy as above, a normal speed one, and one with the hand in front of the pile. Fair rules: same clip, same question, the answer only opened after both readers have written theirs down.
