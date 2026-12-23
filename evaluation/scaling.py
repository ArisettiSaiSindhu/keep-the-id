"""Time each step of the product as the scene grows. Backs the scaling answers.

    python -m evaluation.scaling
"""

import time

import cv2
import numpy as np

from keepid.appearance import describe
from keepid.camera import CameraMotion
from keepid.geometry import iou_matrix
from keepid.motion import BoxFilter
from keepid.tracker import Tracker
from scipy.optimize import linear_sum_assignment

from .mot import ROOT


def ms(function, repeat=15):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def crowd(n, rng):
    """n person-shaped boxes in one 1920x1080 frame, so more targets means more overlap."""
    height = rng.uniform(80, 200, n)
    center = rng.uniform([50, 100], [1870, 980], (n, 2))
    half = np.stack([height * 0.2, height / 2], 1)
    return np.hstack([center - half, center + half])


def main():
    rng = np.random.default_rng(0)
    print("| Targets | Kalman predict | IoU table | Hungarian | Kalman update | Whole tracker frame |")
    print("|---|---|---|---|---|---|")
    for n in (20, 50, 100, 200, 500):
        boxes = crowd(n, rng)
        seen = boxes + rng.normal(0, 3, boxes.shape)
        filters = [BoxFilter(b) for b in boxes]
        iou = iou_matrix(boxes, seen)
        value = np.where(iou >= 0.3, iou, 0)
        tracker = Tracker()
        for _ in range(5):
            tracker.update(boxes, np.ones(n), 1 / 30)
        row = [
            ms(lambda: [f.predict(1 / 30) for f in filters]),
            ms(lambda: iou_matrix(boxes, seen)),
            ms(lambda: linear_sum_assignment(value, maximize=True)),
            ms(lambda: [f.update(b) for f, b in zip(filters, seen)]),
            ms(lambda: tracker.update(boxes + rng.normal(0, 3, boxes.shape), np.ones(n), 1 / 30)),
        ]
        print(f"| {n} | " + " | ".join(f"{t:.2f} ms" for t in row) + " |")

    from service.detector import Detector
    capture = cv2.VideoCapture(str(ROOT / "samples/people_moving_camera.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 50)
    frames = [capture.read()[1] for _ in range(30)]
    detector, motion = Detector(), CameraMotion()
    turn = iter(frames * 3)
    print(f"\nPer frame, whatever the crowd: detector {ms(lambda: detector(frames[0], 0.4), 30):.1f} ms, "
          f"camera motion {ms(lambda: motion.update(next(turn), []), 30):.1f} ms")
    people = np.array([[x, 80, x + 40, 180] for x in range(0, 500, 25)], float)
    print(f"Clothing colour: {ms(lambda: describe(frames[0], people), 30):.1f} ms for 20 people")


if __name__ == "__main__":
    main()
