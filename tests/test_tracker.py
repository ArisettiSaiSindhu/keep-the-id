import numpy as np
import pytest

from keepid.association import associate
from keepid.motion import BoxFilter
from keepid.tracker import Tracker, TrackerConfig

DT = 1 / 30


def box(cx, cy=200, w=40, h=100):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def run(tracker, frames, dt=DT, camera=None):
    return [tracker.update(f, [0.9] * len(f), dt, camera=camera) for f in frames]


def ids(output):
    return [t.id for t in output]


def test_matching_maximises_total_overlap_not_the_first_best_pair():
    # Greedy takes track0-det0 (the single best pair) and strands track1, whose
    # overlap with det1 is below the gate.
    tracks = [box(100), box(90)]
    dets = [box(96), box(108)]
    matches, free_t, free_d = associate(tracks, dets, 0.5)
    assert sorted(matches) == [(0, 1), (1, 0)] and not free_t and not free_d


def test_pairs_below_the_gate_are_never_matched():
    matches, free_t, free_d = associate([box(100)], [box(300)], 0.3)
    assert matches == [] and free_t == [0] and free_d == [0]


def test_one_frame_false_alarm_gets_no_id():
    tracker = Tracker(TrackerConfig(confirm_hits=3))
    out = run(tracker, [[box(100)], [], [], []])
    assert all(o == [] for o in out) and tracker.next_id == 1


def test_id_survives_a_short_gap_and_ends_after_a_long_one():
    path = [[box(100 + 2 * i)] for i in range(120)]
    short = path[:30] + [[]] * 20 + path[50:]          # 0.67 s hidden
    assert ids(run(Tracker(TrackerConfig(max_lost_s=1.0)), short)[-1]) == [1]
    long = path[:30] + [[]] * 60 + path[90:]           # 2 s hidden
    assert ids(run(Tracker(TrackerConfig(max_lost_s=1.0)), long)[-1]) == [2]


@pytest.mark.parametrize("fps", [10, 15, 30])
def test_lost_time_means_seconds_at_any_frame_rate(fps):
    def frames(hidden_s):
        n = lambda s: round(s * fps)
        return [[box(100)]] * n(1) + [[]] * n(hidden_s) + [[box(100)]] * n(1)

    assert ids(run(Tracker(), frames(0.8), 1 / fps)[-1]) == [1]
    assert ids(run(Tracker(), frames(1.5), 1 / fps)[-1]) == [2]


def test_lost_track_cannot_take_a_visible_tracks_detection():
    tracker = Tracker()
    run(tracker, [[box(100), box(130)]] * 10)
    out = run(tracker, [[box(130)]] * 5 + [[box(116)]])[-1]
    assert ids(out) == [2]


def test_crossing_targets_keep_their_ids():
    left = [[box(100 + 4 * i, w=40)] for i in range(80)]
    right = [[box(420 - 4 * i, cy=230, w=40)] for i in range(80)]
    out = run(Tracker(), [a + b for a, b in zip(left, right)])
    end = {t.id: (t.box[0] + t.box[2]) / 2 for t in out[-1]}
    assert end[1] > end[2]


def test_filter_learns_speed_in_pixels_per_second():
    f = BoxFilter(np.array(box(100)))
    for i in range(1, 60):
        f.predict(DT)
        f.update(np.array(box(100 + 3 * i)))
    assert f.x[4] == pytest.approx(90, rel=0.05)


def test_camera_motion_keeps_the_id_through_a_sudden_pan():
    still = [[box(300)]] * 20
    pan = np.array([[1, 0, -60], [0, 1, 0]], float)    # wider than the 40 px box
    for on, expected in ((False, 2), (True, 1)):
        tracker = Tracker(TrackerConfig(camera_motion=on))
        run(tracker, still)
        tracker.update([box(240)], [0.9], DT, camera=pan)
        assert ids(run(tracker, [[box(240)]] * 5)[-1]) == [expected]
