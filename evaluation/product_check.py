"""Does clothing colour help with the detector the PRODUCT uses? (05, 09 and 10 only)

    python -m evaluation.product_check

The follow-up test uses MOT17's own detections. The product runs YOLOX-nano, which misses
more people and draws looser boxes, so the default setting is decided here instead.
"""

import cv2
import numpy as np

from keepid.appearance import describe
from keepid.camera import CameraMotion
from keepid.tracker import Tracker, TrackerConfig
from service.detector import Detector
from service.video import DETECTOR_SCORE_MIN, tracker_config

from .mot import ROOT, SPLIT, Sequence, score


def observe(seq, detector):
    """Everything the tracker needs for each frame, in label pixels, as the service makes it."""
    capture, motion, out = cv2.VideoCapture(str(seq.video)), CameraMotion(), []
    for _ in range(seq.length):
        frame = capture.read()[1]
        scale = seq.size[0] / frame.shape[1]
        boxes, scores, labels = detector(frame, DETECTOR_SCORE_MIN)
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
    seen = {s: observe(s, detector) for s in sequences}
    lines = ["| Colour | Sequence | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|"]
    for on in (False, True):
        config = TrackerConfig(**{**vars(tracker_config()), "appearance": on})
        result = score("product", {s: follow(s, seen[s], config) for s in sequences})
        rows = [result[s.name] for s in sequences]
        for s, m in zip(sequences, rows):
            lines.append(f"| {'on' if on else 'off'} | {s.name[6:8]} | {m['HOTA']:.1f} | {m['IDF1']:.1f} | {m['MOTA']:.1f} | {m['IDSW']} |")
        mean = {k: np.mean([m[k] for m in rows]) for k in ("HOTA", "IDF1", "MOTA")}
        lines.append(f"| {'on' if on else 'off'} | mean, total | {mean['HOTA']:.1f} | {mean['IDF1']:.1f} | "
                     f"{mean['MOTA']:.1f} | {sum(m['IDSW'] for m in rows)} |")
    print("\n".join(lines))
    (ROOT / "results/product_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
