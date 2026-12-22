"""Decide which detection belongs to which track."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_matrix


def associate(track_boxes, det_boxes, iou_min):
    """Match predicted track boxes to detections.

    Returns (matches, free_tracks, free_dets), all as index lists.

    A pair is only allowed when its IoU reaches iou_min. Among the allowed pairs we take
    the one-to-one set with the largest total IoU. Greedy matching would let the first
    pair grab a box that a neighbour needed more. Forbidden pairs are worth 0, so the
    solver gains nothing by choosing one, and we drop any it had to fill in.
    """
    n_tracks, n_dets = len(track_boxes), len(det_boxes)
    if n_tracks == 0 or n_dets == 0:
        return [], list(range(n_tracks)), list(range(n_dets))

    iou = iou_matrix(track_boxes, det_boxes)
    allowed = iou >= iou_min
    value = np.where(allowed, iou, 0.0)
    rows, cols = linear_sum_assignment(value, maximize=True)
    matches = [(int(t), int(d)) for t, d in zip(rows, cols) if allowed[t, d]]

    used_t = {t for t, _ in matches}
    used_d = {d for _, d in matches}
    return (
        matches,
        [t for t in range(n_tracks) if t not in used_t],
        [d for d in range(n_dets) if d not in used_d],
    )
