"""Decide which detection belongs to which track."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import similarity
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
    return best_pairs(iou, iou >= iou_min)


def best_pairs(score, allowed):
    """The one-to-one set of allowed pairs with the largest total score."""
    n_tracks, n_dets = score.shape
    value = np.where(allowed, score, 0.0)
    rows, cols = linear_sum_assignment(value, maximize=True)
    matches = [(int(t), int(d)) for t, d in zip(rows, cols) if allowed[t, d]]

    used_t = {t for t, _ in matches}
    used_d = {d for _, d in matches}
    return (
        matches,
        [t for t in range(n_tracks) if t not in used_t],
        [d for d in range(n_dets) if d not in used_d],
    )


def associate_lost(tracks, det_boxes, det_looks, config):
    """Match hidden tracks to detections, letting clothing colour confirm or refuse.

    First by overlap, but refuse a pair whose colours differ. Then search further away, in a
    circle that grows with the time hidden, but only accept a pair whose colours agree.
    """
    if len(tracks) == 0 or len(det_boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(det_boxes)))
    boxes = np.array([t.box for t in tracks])
    alike = similarity([t.look for t in tracks], det_looks)
    iou = iou_matrix(boxes, det_boxes)
    near, _, _ = best_pairs(iou, (iou >= config.iou_min) & (alike >= config.look_refuse))

    height, det_height = boxes[:, 3] - boxes[:, 1], det_boxes[:, 3] - det_boxes[:, 1]
    gap = (boxes[:, None, :2] + boxes[:, None, 2:] - det_boxes[None, :, :2] - det_boxes[None, :, 2:]) / 2
    distance = np.linalg.norm(gap, axis=2) / height[:, None]          # in body heights
    reach = np.array([min(0.5 + 0.5 * t.lost_s, 2.0) for t in tracks])  # in body heights
    ratio = height[:, None] / det_height[None, :]
    allowed = (distance < reach[:, None]) & (np.maximum(ratio, 1 / ratio) < 1.3)
    allowed &= alike >= config.look_accept
    for t, d in near:                                                 # already taken
        allowed[t, :] = allowed[:, d] = False
    far, _, _ = best_pairs(alike, allowed)

    matches = near + far
    used_t, used_d = {t for t, _ in matches}, {d for _, d in matches}
    return (matches, [t for t in range(len(tracks)) if t not in used_t],
            [d for d in range(len(det_boxes)) if d not in used_d])
