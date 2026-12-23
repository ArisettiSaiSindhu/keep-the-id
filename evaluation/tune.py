"""Tune the BASELINE on the tuning pair only, one setting at a time.

Each round sweeps one setting with the others held fixed and keeps the best value. We
select on mean IDF1, because keeping the identity is the job; MOTA barely notices an ID
switch. Writes tracker_config.json and a log of every run to results/tuning.csv.
"""

import csv
import json
from dataclasses import asdict

from .mot import CONFIG_FILE, ROOT, SPLIT, Sequence, score, track
from keepid.tracker import TrackerConfig

SWEEPS = {
    "det_score_min": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98],
    "iou_min": [0.1, 0.2, 0.3, 0.4, 0.5],
    "confirm_hits": [1, 2, 3, 5],
    "max_lost_s": [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
}
ROUNDS = 2


def main():
    sequences = [Sequence(n) for n in SPLIT["tune"].values()]
    seen, log = {}, []

    def mean_idf1(config):
        key = tuple(asdict(config).values())
        if key not in seen:
            result = score("tune", {s: track(s, config) for s in sequences})
            per_seq = [result[s.name] for s in sequences]
            seen[key] = sum(m["IDF1"] for m in per_seq) / len(per_seq)
            log.append({**asdict(config), "mean_IDF1": round(seen[key], 2),
                        **{f"{s.name[6:8]}_{k}": round(m[k], 2)
                           for s, m in zip(sequences, per_seq) for k in m}})
            print(f"{seen[key]:6.2f}  {asdict(config)}", flush=True)
        return seen[key]

    best = TrackerConfig()
    mean_idf1(best)
    for _ in range(ROUNDS):
        for setting, values in SWEEPS.items():
            options = [TrackerConfig(**{**asdict(best), setting: v}) for v in values]
            best = max(options + [best], key=mean_idf1)

    chosen = asdict(best)
    for later in ("camera_motion", "appearance", "look_refuse", "look_accept"):
        chosen.pop(later)  # the improvements are switched on separately, never tuned here
    CONFIG_FILE.write_text(json.dumps(chosen, indent=2) + "\n")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/tuning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
