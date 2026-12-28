"""Speech to text and word timing."""

import glob
import os
import re

import numpy as np

from .audio import load
from .util import die


def local_whisper_model():
    """a Whisper folder that is already on disk ($SIGHTREEL_WHISPER, or the usual download cache)"""
    c = [os.environ.get("SIGHTREEL_WHISPER", "")]
    c += sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--*faster*whisper*/snapshots/*"))
    )
    return next((p for p in c if p and os.path.exists(os.path.join(p, "model.bin"))), None)


def have(mod):
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def transcribe_whisper(path, a, b, lang, model=None):
    from faster_whisper import WhisperModel

    x = load(path, 16000)[int(a * 16000) : int(b * 16000)]
    name = model or local_whisper_model()
    try:
        whisper = WhisperModel(name, device="cpu", compute_type="int8")
    except Exception as e:  # no network, no such model, a broken folder
        die(f"could not load the Whisper model {name!r}: {str(e).splitlines()[0]}")
    segs, _ = whisper.transcribe(x, word_timestamps=True, vad_filter=True, language=lang)
    return [
        (
            s.start + a,
            s.end + a,
            s.text.strip(),
            [(w.start + a, w.word.strip(), w.probability) for w in s.words],
        )
        for s in segs
    ]


def transcribe_sphinx(path, spans):
    from pocketsphinx import Decoder

    x = load(path, 16000)
    d = Decoder(samprate=16000, loglevel="FATAL")
    out = []
    for a, b in spans:
        y = x[int(max(0, a - 0.1) * 16000) : int((b + 0.1) * 16000)]
        if len(y) < 3200:
            continue
        d.start_utt()
        d.process_raw(
            (np.clip(y / max(np.abs(y).max(), 1e-3) * 0.9, -1, 1) * 32767).astype(np.int16).tobytes(),
            full_utt=True,
        )
        d.end_utt()
        if not d.hyp():
            continue
        ws = [
            (max(0, a - 0.1) + s.start_frame / 100, re.sub(r"\(\d+\)$", "", s.word), 0.0)
            for s in d.seg()
            if s.word[0] not in "<["
        ]
        out.append((a, b, d.hyp().hypstr, ws))
    return out


def align_script(path, text, a, b):
    """times for words that are already known, by forced alignment"""
    from pocketsphinx import Decoder

    x = load(path, 16000)[int(a * 16000) : int(b * 16000)]
    d = Decoder(samprate=16000, loglevel="FATAL", beam=1e-80, wbeam=1e-60, pbeam=1e-80)
    ws = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    miss = sorted({w for w in ws if d.lookup_word(w) is None})
    use = [w for w in ws if w not in miss]
    d.set_align_text(" ".join(use))
    d.start_utt()
    d.process_raw((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes(), full_utt=True)
    d.end_utt()
    if not d.hyp():
        return None, miss
    return [
        (a + s.start_frame / 100, a + (s.end_frame + 1) / 100, re.sub(r"\(\d+\)$", "", s.word))
        for s in d.seg()
        if s.word[0] not in "<["
    ], miss
