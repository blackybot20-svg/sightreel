# A robot on a mat, filmed with a phone

`drive` turns one hand-held film of a robot run into the list of moves it really made, in mm and degrees.
It needs a flat picture of the mat (cut at its edges) and the real width of that picture, and the packages of
`pip install 'sightreel[lab]'`. A film of 20 seconds takes one to two minutes.

    sightreel drive run.mp4 --mat mat.png --width 2362
    sightreel drive run.mp4 --mat mat.png --width 2362 --plan "450 R90 380 L90 -160" --wheel 56 --track 114
    sightreel drive run2.mp4 --mat mat.png --width 2362 --against FOLDER/drive.json
    sightreel drive run.mp4 --mat mat.png --width 2362 --code

- Read the robot's program first and write its moves as `--plan`: mm, L and R with degrees, minus for backwards. In
  Pybricks a plus turn is to the right. The answer then has the wheel diameter and axle track to type in, and names the
  moves that are off by themselves (slipping, bumping, a drag).
- The axle track only matters when turns are made by wheel angle. A robot that turns by its gyro needs another fix.
- `--against` compares two runs move by move: what changed since the run that worked.
- `--code` writes the run down as a DriveBase program.
- It saves `drive.png` (the whole path, moves numbered), `drive.json` (every number, and the path 10 to 15 times a
  second) and `drive.mp4` (the film beside the same run seen from straight above). Look at the picture before you
  answer: the red path must lie where the robot drove. Give each film its own `--out` folder.
- It checks itself: every place is worked out twice more, each time from one half of the robot's points, and the line
  "checked by itself" says how far the moves differ. When that is under 1 mm and 0.5° and the red path lies right, the numbers
  are done: do not solve the film again in your own code.
- Moments it did not see well are named. Check those with `read` and do not state their numbers as sure.
- If the mat isn't found: pick four points of the mat that you can see in one frame (`read --times T`), look up the same
  points in the mat picture, and pass `--pin-at T --pin 'x,y=X,Y x,y=X,Y x,y=X,Y x,y=X,Y'` (film pixels = mm).

How to film: hold the phone above or beside the mat, robot and a good part of the mat in view, from a second before it
starts to a second after it stops. A robot with a plain, single-colour top is harder to follow.

What it cannot do: arms and claws are not measured, only the body. It needs a mat whose picture you have and that has
some print on it. Forward and back are told by the first move: if that one was backwards, say `--backwards`. It was
checked on drawn films with a known path, and on one real film whose path nobody had measured.
