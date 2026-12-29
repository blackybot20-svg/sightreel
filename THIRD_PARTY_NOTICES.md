# Third-party notices

sightreel's own code is under the [MIT license](LICENSE). It ships these things made by others:

## Silero VAD

`src/sightreel/models/silero_vad_16k_sequence.onnx` is the voice activity model from
[Silero VAD](https://github.com/snakers4/silero-vad), exported to take a whole clip in one run.

```
MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## YAMNet

`src/sightreel/models/yamnet_int8.onnx` names sounds. It is Google's
[YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), converted from the published weights to
ONNX and stored with 8 bit numbers. `yamnet_labels.txt` holds the names of its 521 classes. Copyright The TensorFlow Authors,
[Apache License 2.0](src/sightreel/models/LICENSE-yamnet-Apache-2.0.txt).

`yamnet_usual.txt` says how easily the network gives each name on everyday recordings. These are 521 numbers worked out from
the training videos of the [Perception Test](https://github.com/google-deepmind/perception_test) (Google DeepMind, CC BY 4.0).
No recording is included.

## Data behind `pen_ink.onnx`

`src/sightreel/models/pen_ink.onnx` tells ink from moves in the air. It was trained for this project on simulated pens that
write and draw strokes from two collections, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- [UJI Pen Characters (Version 2)](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) by F. Prat, M. J. Castro, D. Llorens, A. Marzal and
  J. M. Vilar, UCI Machine Learning Repository
- [The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google, Inc.

Neither collection is included, and the strokes were changed: scaled, bent, joined and played back at other speeds.

## Footage in `docs/images/pen.gif` and `examples/pen-puzzle.mp4`

"[Person Writing on a Paper](https://www.pexels.com/video/person-writing-on-a-paper-9034460/)" by RDNE Stock project on
Pexels, used under the [Pexels license](https://www.pexels.com/license/), cropped and edited. The footage is not under this
repository's MIT license.

## Not shipped, installed beside it

- [FFmpeg](https://ffmpeg.org) is called as a separate program. You install it yourself.
- NumPy, Pillow and ONNX Runtime are installed by pip under their own licenses. So are PocketSphinx and faster-whisper
  if you ask for them.
- The lettering in `docs/images/hero.png`, `docs/images/demo.gif`, `docs/images/pen.gif` and
  `examples/pen-puzzle.mp4` is set in
  [Inter](https://github.com/rsms/inter) (SIL Open Font License 1.1). The font file itself is not in this repository.
