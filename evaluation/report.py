"""Score the frozen settings on the test pair and write the README results table."""

import json
import re
import time

from .mot import ROOT, SPLIT, Sequence, load_config, score, track


def main():
    sequences = {kind: Sequence(n) for kind, n in SPLIT["test"].items()}
    table = ["| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|"]
    record = {}
    for version, on in (("Baseline", False), ("With camera motion", True)):
        missing = [s.name for s in sequences.values() if on and not s.video.exists()]
        if missing:
            print("skipped, preview video missing:", ", ".join(missing))
            table += [f"| {version} | {k} camera ({s.name[6:8]}) | pending | | | |" for k, s in sequences.items()]
            continue
        start = time.perf_counter()
        results = {s: track(s, load_config(camera_motion=on)) for s in sequences.values()}
        ms = 1000 * (time.perf_counter() - start) / sum(s.length for s in results)
        scores = score("improved" if on else "baseline", results)
        record[version] = scores
        for kind, seq in sequences.items():
            m = scores[seq.name]
            table.append(f"| {version} | {kind} camera ({seq.name[6:8]}) | {m['HOTA']:.1f} | "
                         f"{m['IDF1']:.1f} | {m['MOTA']:.1f} | {m['IDSW']} |")
        print(f"{version}: {ms:.1f} ms per frame, detections given")
    text = "\n".join(table)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/test_scores.json").write_text(json.dumps(record, indent=2) + "\n")
    readme = ROOT / "README.md"
    if readme.exists():
        readme.write_text(re.sub(r"(<!-- results -->\n).*?(\n<!-- /results -->)",
                                 lambda m: m[1] + text + m[2], readme.read_text(), flags=re.S))


if __name__ == "__main__":
    main()
