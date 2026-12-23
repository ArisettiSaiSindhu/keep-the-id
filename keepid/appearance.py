"""Clothing colour, used only to decide whether a hidden person has come back.

A person is described by two colour histograms, one for the upper body and one for the
legs. Position is a poor guide after a long gap; clothes do not change.
"""

import cv2
import numpy as np

PARTS = ((0.15, 0.50), (0.50, 0.90))   # upper body and legs, as fractions of the box height
SIDE = 0.2                             # ignore this much of each side: mostly background
HUE, SATURATION, BRIGHTNESS = 8, 4, 8  # histogram bins; few, so small crops still fill them
SIZE = HUE * SATURATION + BRIGHTNESS


def describe(frame, boxes, scale=1.0) -> np.ndarray:
    """One row per box. `scale` = tracker pixels per frame pixel, as in camera.py."""
    looks = np.empty((len(boxes), len(PARTS) * SIZE), np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if len(boxes) else None
    for row, (x1, y1, x2, y2) in zip(looks, np.asarray(boxes, float).reshape(-1, 4) / scale):
        width, height = x2 - x1, y2 - y1
        left, right = max(x1 + SIDE * width, 0), max(x2 - SIDE * width, 1)
        for n, (top, bottom) in enumerate(PARTS):
            crop = hsv[int(max(y1 + top * height, 0)) : int(max(y1 + bottom * height, 1)),
                       int(left) : int(right)]
            row[n * SIZE : (n + 1) * SIZE] = _histogram(crop)
    # Square roots turn the dot product of two rows into the Bhattacharyya coefficient.
    return np.sqrt(looks / len(PARTS))


def _histogram(crop):
    if crop.size == 0:
        return np.full(SIZE, 1 / SIZE, np.float32)
    colour = cv2.calcHist([crop], [0, 1], None, [HUE, SATURATION], [0, 180, 0, 256]).ravel()
    light = cv2.calcHist([crop], [2], None, [BRIGHTNESS], [0, 256]).ravel()
    both = np.concatenate([colour, light])
    return both / both.sum()


def similarity(a, b) -> np.ndarray:
    """How alike every row of a is to every row of b: 0 = no shared colours, 1 = identical."""
    return np.asarray(a) @ np.asarray(b).T
