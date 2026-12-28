"""Score a reader's answers against the key.

    python benchmark/score.py myset/key.json answers.json

answers.json is the JSON array that PROMPT.txt asks for. A fault counts as found when the answer's time range comes
within 0.35 s of the real one. For a shifted sound track the answer has to say that the sound is early, late or out of sync.
"""

import json
import re
import sys

SLACK = 0.35


def found(row, answer):
    if not answer or not answer.get("fault"):
        return False
    if "shift" in row["kind"]:
        return bool(re.search(r"sync|late|early|delay|offset|ahead|behind", answer.get("what", ""), re.I))
    a, b = float(answer.get("start", -9)), float(answer.get("end", answer.get("start", -9)))
    return a <= row["end"] + SLACK and b >= row["start"] - SLACK


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    key, answers = (json.load(open(p)) for p in sys.argv[1:])
    by = {x["clip"]: x for x in answers}
    hit = faulty = alarms = clean = 0
    for row in key:
        got = by.get(row["clip"])
        if row["kind"] == "clean":
            clean += 1
            bad = bool(got and got.get("fault"))
            alarms += bad
            print(f"{row['clip']}  {'FALSE ALARM' if bad else 'ok':<12} untouched")
        else:
            faulty += 1
            ok = found(row, got)
            hit += ok
            print(
                f"{row['clip']}  {'found' if ok else 'MISSED':<12} {row['kind']}: {row['note']}, {row['start']:.2f} s"
            )
    print(f"\n{hit} of {faulty} faults found, {alarms} false alarms on {clean} untouched clips")


if __name__ == "__main__":
    main()
