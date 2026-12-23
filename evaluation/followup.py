"""Does clothing colour help keep IDs? Both versions use camera motion.

    python -m evaluation.followup development   # 05, 09, 10: where the settings were chosen
    python -m evaluation.followup test          # 04, 11: scored once, after freezing them
"""

import argparse
import json

import numpy as np

from .mot import ROOT, SPLIT, Sequence, load_config, score, track


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["development", "test"])
    which = parser.parse_args().which
    groups = ["development", "tune"] if which == "development" else ["followup_test"]
    sequences = [Sequence(n) for g in groups for n in SPLIT[g].values()]
    before, after = (
        score(f"followup_{on}", {s: track(s, load_config(camera_motion=True, appearance=on)) for s in sequences})
        for on in (False, True))

    lines = ["| Sequence | Version | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|"]
    for s in sequences:
        for version, result in (("Camera motion", before), ("+ clothing colour", after)):
            m = result[s.name]
            lines.append(f"| {s.name[6:8]} | {version} | {m['HOTA']:.1f} | {m['IDF1']:.1f} | {m['MOTA']:.1f} | {m['IDSW']} |")
    mean = lambda r, k: float(np.mean([r[s.name][k] for s in sequences]))
    total = lambda r: sum(r[s.name]["IDSW"] for s in sequences)
    worst = min(after[s.name]["IDF1"] - before[s.name]["IDF1"] for s in sequences)
    checks = {
        "mean HOTA rises": mean(after, "HOTA") > mean(before, "HOTA"),
        "mean IDF1 rises": mean(after, "IDF1") > mean(before, "IDF1"),
        "ID switches do not rise": total(after) <= total(before),
        "no sequence loses over 1 IDF1": worst >= -1,
    }
    lines += ["", f"Mean HOTA {mean(before, 'HOTA'):.1f} to {mean(after, 'HOTA'):.1f}, "
              f"mean IDF1 {mean(before, 'IDF1'):.1f} to {mean(after, 'IDF1'):.1f}, "
              f"ID switches {total(before)} to {total(after)}.", ""]
    lines += [f"- {name}: {'yes' if ok else 'no'}" for name, ok in checks.items()]
    lines += ["", "Result: " + ("pass" if all(checks.values()) else "fail")]
    text = "\n".join(lines)
    print(text)
    (ROOT / f"results/followup_{which}.md").write_text(text + "\n")
    (ROOT / f"results/followup_{which}.json").write_text(json.dumps({"before": before, "after": after}, indent=2) + "\n")


if __name__ == "__main__":
    main()
