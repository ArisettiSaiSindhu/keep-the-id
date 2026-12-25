"""Does the whole-clip second look (keepid/offline.py) help?

    python -m evaluation.repair development   # 05, 09, 10: where its settings were chosen
    python -m evaluation.repair seen          # 02, 13, 04, 11: scored once after freezing them

02, 13, 04 and 11 were scored for earlier versions, so they are not unseen data. They were
not used to design or tune this step.
"""

import argparse

import numpy as np

from keepid.offline import refine

from .mot import ROOT, SPLIT, Sequence, load_config, score, track

GROUPS = {"development": ["development", "tune"], "seen": ["test", "followup_test"]}


def rows_of(shown):
    return [[f, i, b[0] + 1, b[1] + 1, b[2] - b[0], b[3] - b[1]]
            for f, boxes in enumerate(shown, 1) for i, (b, _) in boxes.items()]


def both(seq):
    """Rows before and after the second look."""
    frames = []

    def keep(f, tracker, dets, out):
        look = {t.id: t.look for t in tracker.tracks}
        frames.append({t.id: (t.box, look[t.id]) for t in out})

    before = track(seq, load_config(camera_motion=True, appearance=True), keep)
    return before, rows_of(refine(frames, seq.camera_motion(), seq.fps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=GROUPS)
    which = parser.parse_args().which
    sequences = [Sequence(n) for g in GROUPS[which] for n in SPLIT[g].values()]
    results = {s: both(s) for s in sequences}
    lines = ["| Sequence | Version | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|"]
    scores = [score(f"repair_{n}", {s: r[n] for s, r in results.items()}) for n in (0, 1)]
    for s in sequences:
        for name, result in zip(("Camera + colour", "+ whole-clip repair"), scores):
            m = result[s.name]
            lines.append(f"| {s.name[6:8]} | {name} | {m['HOTA']:.1f} | {m['IDF1']:.1f} | {m['MOTA']:.1f} | {m['IDSW']} |")
    mean = [{k: np.mean([r[s.name][k] for s in sequences]) for k in ("HOTA", "IDF1", "MOTA")} for r in scores]
    total = [sum(r[s.name]["IDSW"] for s in sequences) for r in scores]
    lines += ["", "Mean " + ", ".join(f"{k} {mean[0][k]:.1f} to {mean[1][k]:.1f}" for k in mean[0])
              + f"; ID switches {total[0]} to {total[1]}."]
    print("\n".join(lines))
    (ROOT / f"results/repair_{which}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
