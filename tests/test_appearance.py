import numpy as np

from keepid.appearance import describe, similarity
from keepid.tracker import Tracker, TrackerConfig

DT = 1 / 30
RED, BLUE = (40, 40, 200), (200, 60, 40)


def frame_with(colour, x):
    """A grey picture with one 40x100 person in `colour`; returns (picture, box)."""
    picture = np.full((400, 800, 3), 128, np.uint8)
    picture[150:250, x : x + 40] = colour
    return picture, [x, 150, x + 40, 250]


def follow(steps, **config):
    """Each step is (colour, x) or None for a hidden frame. Returns the last frame's IDs."""
    tracker = Tracker(TrackerConfig(max_lost_s=3, appearance=True, **config))
    for step in steps:
        picture, box = frame_with(*step) if step else (None, None)
        boxes = [box] if step else np.empty((0, 4))
        looks = describe(picture, boxes) if step else np.empty((0, 80))
        out = tracker.update(boxes, [0.9] * len(boxes), DT, looks=looks)
    return [t.id for t in out]


def test_same_clothes_score_high_and_different_clothes_low():
    red, blue = (describe(*[(p, [b]) for p, b in [frame_with(c, 100)]][0]) for c in (RED, BLUE))
    assert similarity(red, red)[0, 0] > 0.99
    assert similarity(red, blue)[0, 0] < 0.6


def test_returning_person_is_found_beyond_the_predicted_box():
    assert follow([(RED, 100)] * 10 + [None] * 30 + [(RED, 170)] * 5) == [1]


def test_stranger_in_the_same_place_gets_a_new_id():
    assert follow([(RED, 100)] * 10 + [None] * 30 + [(BLUE, 100)] * 5) == [2]


def test_box_outside_the_picture_is_harmless():
    picture, _ = frame_with(RED, 100)
    assert np.isfinite(describe(picture, [[-90, -90, -50, -10], [790, 390, 900, 600]])).all()
