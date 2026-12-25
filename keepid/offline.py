"""Second look at a finished clip: rejoin broken tracks and fill short gaps.

The tracker in tracker.py works forwards and must answer at once. An uploaded clip is
already complete, so here we may also use what happens after a gap.

All positions are first moved into the coordinates of the first frame, using the camera
motion already measured, so a pan does not look like people walking.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class OfflineConfig:
    link_max_s: float = 5.0      # longest break between two pieces of one track
    link_distance: float = 1.0   # how far the two pieces may miss each other, in body heights
    link_alike: float = 0.90     # how alike their clothing colours must be
    fill_max_s: float = 0.5      # longest gap to fill with boxes
    speed_s: float = 0.5         # length of track used to measure speed at each end


class Piece:
    """One track as the tracker left it: centre, size and colour, in first-frame coordinates."""

    def __init__(self, frames, states, look):
        self.frames, self.states, self.look = np.array(frames), np.array(states), look

    def speed(self, at_end, window):
        """Pixels per frame at one end, from a straight-line fit."""
        near = self.frames >= self.frames[-1] - window if at_end else self.frames <= self.frames[0] + window
        t = self.frames[near]
        if len(t) < 3:
            return np.zeros(2)
        return np.polyfit(t - t[0], self.states[near, :2], 1)[0]


def camera_path(cameras):
    """For each frame, the 3x3 map from its pixels to the first frame's pixels."""
    path, total = [], np.eye(3)
    for n, A in enumerate(cameras):
        if n and A is not None:
            total = total @ np.linalg.inv(np.vstack([A, [0, 0, 1]]))
        path.append(total)
    return path


def _move(state, M):
    """Apply a 3x3 map to [cx, cy, w, h]."""
    scale = np.sqrt(abs(np.linalg.det(M[:2, :2])))
    return np.concatenate([M[:2, :2] @ state[:2] + M[:2, 2], state[2:] * scale])


def refine(frames, cameras, fps, config=OfflineConfig()):
    """frames: one {id: (box, look or None)} per frame -> one {id: (box, measured)} per frame."""
    path = camera_path(cameras)
    raw = {}
    for f, shown in enumerate(frames):
        for i, (box, look) in shown.items():
            x1, y1, x2, y2 = box
            state = _move(np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]), path[f])
            raw.setdefault(i, ([], [], []))
            for column, value in zip(raw[i], (f, state, look)):
                column.append(value)
    pieces = {i: Piece(f, s, _mean_look(l)) for i, (f, s, l) in raw.items()}
    owner = link(pieces, fps, config)

    out = [{} for _ in frames]
    joined = {}
    for i, piece in pieces.items():
        for f, state in zip(piece.frames, piece.states):
            joined.setdefault(owner[i], {})[int(f)] = state
    for i, known in joined.items():
        order = sorted(known)
        for f in order:
            out[f][i] = (_box(known[f], path[f]), True)
        for a, b in zip(order, order[1:]):
            if 1 < b - a <= config.fill_max_s * fps + 1:
                for f in range(a + 1, b):
                    part = (f - a) / (b - a)
                    out[f][i] = (_box((1 - part) * known[a] + part * known[b], path[f]), False)
    return out


def link(pieces, fps, config):
    """Join pieces end to start -> {old id: id to use}. The earliest ID is kept."""
    ids = sorted(pieces, key=lambda i: pieces[i].frames[0])
    score = np.zeros((len(ids), len(ids)))
    for a, i in enumerate(ids):
        for b, j in enumerate(ids):
            score[a, b] = _link_score(pieces[i], pieces[j], fps, config) if i != j else 0
    owner = {i: i for i in ids}
    rows, cols = linear_sum_assignment(score, maximize=True)
    for a, b in sorted(zip(rows, cols), key=lambda p: pieces[ids[p[1]]].frames[0]):
        if score[a, b] > 0:
            owner[ids[b]] = owner[ids[a]]
    return owner


def _link_score(first, second, fps, config):
    gap = second.frames[0] - first.frames[-1]
    if not 0 < gap <= config.link_max_s * fps:
        return 0
    if first.look is not None and second.look is not None:
        if float(first.look @ second.look) < config.link_alike:
            return 0
    end, start = first.states[-1], second.states[0]
    height = (end[3] + start[3]) / 2
    if max(end[3], start[3]) / min(end[3], start[3]) > 1.3:
        return 0
    # Run the first piece forwards and the second backwards; they should meet half way.
    window = config.speed_s * fps
    forward = end[:2] + first.speed(True, window) * gap / 2
    backward = start[:2] - second.speed(False, window) * gap / 2
    return max(0.0, 1 - np.linalg.norm(forward - backward) / height / config.link_distance)


def _mean_look(looks):
    looks = [l for l in looks if l is not None]
    if not looks:
        return None
    mean = np.mean(looks, axis=0)
    return mean / max(np.linalg.norm(mean), 1e-9)


def _box(state, M):
    cx, cy, w, h = _move(state, np.linalg.inv(M))
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
