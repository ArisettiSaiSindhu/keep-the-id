"""Choose the PRODUCT's own settings, using the detector it runs. (05, 09 and 10 only)

    python -m evaluation.product_check

The follow-up test uses MOT17's own detections. The product runs YOLOX-nano, which misses
more people and draws looser boxes, so its score threshold and the colour check are
decided here instead.
"""

import cv2
import numpy as np

from keepid.appearance import describe
from keepid.camera import CameraMotion
from keepid.tracker import Tracker, TrackerConfig
from service.detector import Detector
from service.video import tracker_config

from .mot import ROOT, SPLIT, Sequence, score


VERSIONS = [(0.40, False), (0.40, True), (0.35, True), (0.30, True)]   # (score threshold, colour)


def observe(seq, detector, score_min):
    """Everything the tracker needs for each frame, in label pixels, as the service makes it."""
    capture, motion, out = cv2.VideoCapture(str(seq.video)), CameraMotion(), []
    for _ in range(seq.length):
        frame = capture.read()[1]
        scale = seq.size[0] / frame.shape[1]
        boxes, scores, labels = detector(frame, score_min)
        person = labels == 0
        boxes, scores = boxes[person] * scale, scores[person]
        out.append((boxes, scores, motion.update(frame, boxes, scale), describe(frame, boxes, scale)))
    return out


def follow(seq, seen, config):
    tracker, rows = Tracker(config), []
    for f, (boxes, scores, camera, looks) in enumerate(seen, 1):
        for t in tracker.update(boxes, scores, 1 / seq.fps, camera=camera, looks=looks):
            x1, y1, x2, y2 = t.box
            rows.append([f, t.id, x1 + 1, y1 + 1, x2 - x1, y2 - y1])
    return rows


def main():
    detector = Detector()
    sequences = [Sequence(n) for g in ("development", "tune") for n in SPLIT[g].values()]
    lines = ["| Threshold | Colour | Sequence | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|---|"]
    for threshold, on in VERSIONS:
        config = TrackerConfig(**{**vars(tracker_config()), "det_score_min": threshold, "appearance": on})
        result = score("product", {s: follow(s, observe(s, detector, threshold), config) for s in sequences})
        name = f"{threshold:.2f} | {'on' if on else 'off'}"
        rows = [result[s.name] for s in sequences]
        for s, m in zip(sequences, rows):
            lines.append(f"| {name} | {s.name[6:8]} | {m['HOTA']:.1f} | {m['IDF1']:.1f} | {m['MOTA']:.1f} | {m['IDSW']} |")
        mean = {k: np.mean([m[k] for m in rows]) for k in ("HOTA", "IDF1", "MOTA")}
        lines.append(f"| {name} | mean, total | {mean['HOTA']:.1f} | {mean['IDF1']:.1f} | "
                     f"{mean['MOTA']:.1f} | {sum(m['IDSW'] for m in rows)} |")
    print("\n".join(lines))
    (ROOT / "results/product_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
