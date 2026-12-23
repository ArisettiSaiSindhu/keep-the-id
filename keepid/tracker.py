"""The tracker: predict, match, then start, keep or end tracks.

Life of a track:

    new detection -> TENTATIVE --enough hits in a row--> VISIBLE <--> LOST --too long--> gone
                         |--one miss--> gone

An ID is handed out only on becoming VISIBLE, so a one-frame false alarm never uses one.
"""

from dataclasses import dataclass, field

import numpy as np

from .association import associate, associate_lost
from .motion import BoxFilter

TENTATIVE, VISIBLE, LOST = "tentative", "visible", "lost"


@dataclass(frozen=True)
class TrackerConfig:
    det_score_min: float = 0.5   # ignore detections below this score
    iou_min: float = 0.3         # smallest overlap that can count as the same target
    confirm_hits: int = 3        # detections in a row before a track gets an ID
    max_lost_s: float = 1.0      # seconds a hidden target keeps its ID
    camera_motion: bool = False  # the improvement: move predictions with the camera
    appearance: bool = False     # the follow-up: check clothing colour when someone returns
    look_refuse: float = 0.80    # a returning person must look at least this alike
    look_accept: float = 0.85    # and this alike to be accepted without overlap


@dataclass
class Track:
    filter: BoxFilter
    score: float
    label: int
    look: np.ndarray | None = None
    state: str = TENTATIVE
    hits: int = 1
    lost_s: float = 0.0
    id: int | None = None

    @property
    def box(self) -> np.ndarray:
        return self.filter.box


@dataclass
class TrackedBox:
    id: int
    box: np.ndarray
    score: float
    label: int


@dataclass
class Tracker:
    config: TrackerConfig = field(default_factory=TrackerConfig)

    def __post_init__(self):
        self.tracks: list[Track] = []
        self.next_id = 1
        self.predicted: list[dict] = []  # last frame's predictions, for explaining ID switches

    def update(self, boxes, scores, dt, labels=None, camera=None, looks=None) -> list[TrackedBox]:
        """Advance one frame.

        boxes (N,4) corners, scores (N,), dt seconds since the previous frame,
        camera the 2x3 background motion since the previous frame (or None),
        looks (N,D) clothing colours from appearance.describe (or None).
        """
        cfg = self.config
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        labels = np.zeros(len(boxes), int) if labels is None else np.asarray(labels, int)
        keep = scores >= cfg.det_score_min
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        looks = np.asarray(looks)[keep] if cfg.appearance and looks is not None else None

        # 1. Predict where every track should be now.
        for track in self.tracks:
            track.filter.predict(dt)
            if cfg.camera_motion and camera is not None:
                track.filter.warp(camera)
        self.predicted = [
            {"id": t.id, "state": t.state, "lost_s": t.lost_s, "box": t.box} for t in self.tracks
        ]

        # 2. Match in order of trust, so a stale guess or an unproven track can never
        #    take a detection that a currently visible track wants.
        free = list(range(len(boxes)))
        missed = []
        for state in (VISIBLE, LOST, TENTATIVE):
            group = [t for t in self.tracks if t.state == state]
            if state == LOST and looks is not None:
                matches, free_tracks, free_dets = associate_lost(group, boxes[free], looks[free], cfg)
            else:
                matches, free_tracks, free_dets = associate(
                    [t.box for t in group], boxes[free], cfg.iou_min
                )
            for t, d in matches:
                self._hit(group[t], boxes[free[d]], scores[free[d]], labels[free[d]])
                if looks is not None:   # blend slowly, so one bad crop cannot replace the look
                    group[t].look = 0.9 * group[t].look + 0.1 * looks[free[d]]
            missed += [group[t] for t in free_tracks]
            free = [free[d] for d in free_dets]

        # 3. Tracks with no detection: wait if proven, drop if not.
        for track in missed:
            self._miss(track, dt)

        # 4. Every unexplained detection may be a new target.
        for d in free:
            track = Track(BoxFilter(boxes[d]), scores[d], labels[d], None if looks is None else looks[d])
            self.tracks.append(track)
            self._maybe_confirm(track)

        self.tracks = [t for t in self.tracks if t.state is not None]
        return [
            TrackedBox(t.id, t.box, float(t.score), int(t.label))
            for t in self.tracks
            if t.state == VISIBLE
        ]

    def _hit(self, track, box, score, label):
        track.filter.update(box)
        track.score, track.label = score, label
        track.hits += 1
        track.lost_s = 0.0
        if track.state == LOST:
            track.state = VISIBLE
        self._maybe_confirm(track)

    def _maybe_confirm(self, track):
        if track.state == TENTATIVE and track.hits >= self.config.confirm_hits:
            track.state = VISIBLE
            track.id = self.next_id
            self.next_id += 1

    def _miss(self, track, dt):
        track.lost_s += dt
        track.filter.freeze_size()
        if track.state == TENTATIVE or track.lost_s > self.config.max_lost_s:
            track.state = None  # removed at the end of update()
        else:
            track.state = LOST
