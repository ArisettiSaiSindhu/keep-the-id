# Keep the ID

Upload a clip of up to 20 seconds and get it back with a box and an ID on each person or boat,
plus a list of when each ID was first and last seen. It is built for a camera that moves.

## Run it

```
docker compose up
```

Open http://localhost:8080 (the first build takes a few minutes). Sample clips, good and bad, are in
`samples/`. No internet is needed after the build.

```
curl -F file=@samples/people_moving_camera.mp4 http://localhost:8080/track
# {"job_id": "3f…", "status": "queued", "status_url": "/track/3f…", …}
curl http://localhost:8080/track/3f…
# {"status": "done", "progress": 1.0, "video_url": "/track/3f…/video",
#  "tracks": [{"id": 1, "label": "person", "first_seen_s": 2.25, "last_seen_s": 5.42, …}]}
```

`GET /health` gives the tracker version, its settings and whether it is ready.

## How it works

```
page ─► gateway (nginx :8080) ─► web        the page and samples
                              └► tracker    POST /track ─► queue ─► one worker:
                                            YOLOX-nano ─► camera motion ─► tracker ─► H.264 clip
```

For each frame, the tracker (`keepid/`):

1. **Predicts** where every track should be, with a constant-velocity Kalman filter (`motion.py`).
2. **Moves those predictions with the camera** (the improvement, `camera.py`): follow background corners
   between frames and fit one shift, rotation and zoom.
3. **Matches** boxes one to one by largest total overlap, ignoring pairs below a minimum (`association.py`).
   Visible tracks choose first, then lost ones, then unproven ones.
4. **Starts, keeps or ends** tracks (`tracker.py`). An ID is given after `confirm_hits` detections in a
   row (1 for the clean MOT17 detections, 3 in the product, whose small detector raises more false alarms). A hidden
   target keeps its ID for `max_lost_s` seconds, then a returning one gets a new ID.

## Results

Test sequences only. Settings were tuned on 09 and 10 for the baseline, frozen, then reused unchanged for the
improvement. See `SEQUENCES.md` and `results/tuning.csv`.

<!-- results -->
| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still camera (02) | 35.6 | 41.3 | 30.5 | 16 |
| Baseline | moving camera (13) | 46.1 | 56.8 | 48.1 | 63 |
| With camera motion | still camera (02) | pending | | | |
| With camera motion | moving camera (13) | pending | | | |
<!-- /results -->

Development check on sequence 05 (moving, in neither pair, never used for tuning): camera motion raised IDF1
from 52.2 to 53.9 and HOTA from 41.3 to 43.0, and cut ID switches from 30 to 19.

Tuning differences under about one point of IDF1 come from two short sequences, so treat them as noise.

IDF1 and HOTA matter most here because they fall when an identity changes. MOTA mostly counts missed and
false boxes.

Reproduce (about 60 MB of downloads, CPU only):

```
pip install -r requirements-dev.txt
python -m evaluation.fetch_data
python -m evaluation.tune
python -m evaluation.report
python -m evaluation.id_switches moving
pytest
```

## One decision and what it cost

Track settings are in seconds, not frames, so a 14 fps clip and a 30 fps clip behave alike. The cost is that
every caller must know the true time between frames. Phone clips with an uneven frame rate are treated as
even, so their timing is slightly off.

## What still fails

- A target hidden for longer than `max_lost_s`, or that leaves the picture and returns, gets a new ID.
  There is no appearance matching.
- YOLOX-nano sees the frame at 416 px, so small, distant targets are missed.
- Camera motion is one flat transform. Strong parallax, or a frame with little background, breaks it; with too
  few points it falls back to "no motion".

## Other people's work

YOLOX-nano (Megvii, Apache 2.0), TrackEval (MIT, used for scoring only), SciPy's Hungarian solver, OpenCV's
optical flow and RANSAC, and sample clips from Intel's sample-videos (CC BY 4.0). The idea of moving Kalman
predictions with the camera follows BoT-SORT; the code is written here.

**AI use:** Claude wrote the first version of the code, tests and this README.
