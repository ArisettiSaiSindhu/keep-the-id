"""Estimate how the background moved between two frames (the improvement).

Track corner points that are NOT on detected targets from the last frame to this one,
then fit one shift + rotation + zoom to them with RANSAC. Points on people we failed to
detect disagree with the majority and are voted out as outliers.
"""

import cv2
import numpy as np

STILL = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
WORK_WIDTH = 640     # estimate on a small copy; plenty for whole-frame motion
MIN_INLIERS = 12     # fewer than this and we would be guessing


class CameraMotion:
    def __init__(self):
        self.last_gray = None
        self.last_boxes = np.empty((0, 4))
        self.failures = 0

    def update(self, frame, boxes, scale=1.0) -> np.ndarray:
        """Return the 2x3 map from last frame to this one.

        `boxes` are in tracker pixels. `scale` = tracker pixels per frame pixel, needed
        when the video is smaller than the one the boxes were measured on.
        """
        shrink = min(1.0, WORK_WIDTH / frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        to_tracker = scale / shrink
        A = STILL
        if self.last_gray is not None and self.last_gray.shape == gray.shape:
            A = self._estimate(self.last_gray, gray, self.last_boxes / to_tracker)
            if A is None:
                self.failures += 1
                A = STILL
        self.last_gray = gray
        self.last_boxes = np.asarray(boxes, float).reshape(-1, 4)
        A = A.copy()
        A[:, 2] *= to_tracker
        return A

    @staticmethod
    def _estimate(before, after, boxes):
        mask = np.full(before.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.astype(int):
            mask[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = 0
        points = cv2.goodFeaturesToTrack(before, 400, 0.01, 8, mask=mask)
        if points is None or len(points) < MIN_INLIERS:
            return None
        moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21))
        found = found.ravel() == 1
        if found.sum() < MIN_INLIERS:
            return None
        A, inliers = cv2.estimateAffinePartial2D(
            points[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if A is None or inliers.sum() < MIN_INLIERS:
            return None
        zoom = np.hypot(A[0, 0], A[1, 0])
        return A if 0.8 < zoom < 1.25 else None  # a real camera cannot jump more than this
