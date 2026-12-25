import numpy as np

from keepid.offline import refine

RED, BLUE = np.eye(4)[0], np.eye(4)[1]
STILL = np.array([[1.0, 0, 0], [0, 1, 0]])
FPS = 10


def box(cx):
    return np.array([cx - 20, 100, cx + 20, 200], float)


def clip(first, second, gap, camera=STILL):
    """ID 1 walks 2 px a frame for 20 frames, hides for `gap`, returns as ID 2."""
    frames = [{1: (box(100 + 2 * f), first)} for f in range(20)] + [{} for _ in range(gap)]
    frames += [{2: (box(100 + 2 * f), second)} for f in range(20 + gap, 40 + gap)]
    return refine(frames, [camera] * len(frames), FPS)


def ids(shown):
    return {i for boxes in shown for i in boxes}


def test_broken_track_is_rejoined_under_the_first_id():
    assert ids(clip(RED, RED, gap=12)) == {1}


def test_different_clothes_are_never_joined():
    assert ids(clip(RED, BLUE, gap=12)) == {1, 2}


def test_short_gap_is_filled_and_marked_as_not_measured():
    shown = clip(RED, RED, gap=4)
    filled, measured = shown[21][1]
    assert not measured
    np.testing.assert_allclose(filled, box(142), atol=0.5)


def test_long_gap_is_joined_but_not_filled():
    assert clip(RED, RED, gap=12)[25] == {}


def test_filling_follows_the_camera():
    pan = np.array([[1.0, 0, -5], [0, 1, 0]])      # the picture slides 5 px left each frame
    frames = [{1: (box(300 - 5 * f), RED)} if f not in (10, 11, 12) else {} for f in range(25)]
    shown = refine(frames, [pan] * 25, FPS)
    np.testing.assert_allclose(shown[11][1][0], box(300 - 55), atol=0.5)
