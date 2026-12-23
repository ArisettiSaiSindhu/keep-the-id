# Keep the ID

Upload a clip of up to 20 seconds and get it back with a box and an ID on each person or boat,
plus a list of when each ID was first and last seen. It is built for a camera that moves.

## Run it

```
docker compose up
```

Open http://localhost:8080 (the first build takes a few minutes). Sample clips, good and bad, are in
`samples/`. No internet is needed after the build.

If port 8080 is already in use, pick another: `GATEWAY_PORT=8090 docker compose up`, or in PowerShell
`$env:GATEWAY_PORT=8090; docker compose up`. Then open http://localhost:8090.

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
| With camera motion | still camera (02) | 34.8 | 40.6 | 30.5 | 17 |
| With camera motion | moving camera (13) | 47.9 | 56.6 | 49.0 | 41 |
<!-- /results -->

Speed on an ASUS Vivobook (Intel Core i7-1255U, 16 GB, Windows 11, in Docker): detector 14.9 ms, camera motion
2.7 ms and tracking 1.9 ms per frame with 20 targets. More in `results/scaling.md`.

**Did camera motion help? Partly.** On the moving camera, ID switches fell from 63 to 41 and HOTA rose 1.8 points,
but IDF1 did not improve (56.8 to 56.6). It removed switches without making people keep one ID for longer overall.
On the still camera there is no motion to correct, and it was slightly worse (one more switch, IDF1 down 0.7). We
keep it on in the product because that is meant for moving cameras. Set `CAMERA_MOTION=off` in a `.env` file to turn it off.

IDF1 and HOTA matter most here because they fall when an identity changes. MOTA mostly counts missed and false
boxes. All scores are limited by detection: on 02 the supplied file averages 13.6 boxes per frame for 31 labelled
people. Tuning differences under about one point of IDF1 come from two short sequences, so treat them as noise.

Reproduce (about 60 MB of downloads, CPU only):

```
pip install -r requirements-dev.txt
python -m evaluation.fetch_data
python -m evaluation.tune
python -m evaluation.report
python -m evaluation.id_switches moving
python -m evaluation.id_warnings
pytest
```

## Three ID switches

Green is the old ID, red the new one, dashed blue where the old ID was predicted to be.

**1. The wrong track chose first** (02, frame 273: ID 19 becomes ID 3)
![](results/id_switches/02_frame273.jpg)
ID 19 missed one detection, so it became "lost". Next frame its prediction overlapped the person by 0.88, but visible
tracks choose before lost ones, and ID 3 beside it overlapped by 0.32, above `iou_min` = 0.1. ID 3 took the box.
The rule that protects visible tracks caused this. Letting both groups compete on overlap would have kept the ID. We
found this on a test sequence, so we report it and did not change the tracker.

**2. The prediction drifted** (13, frame 657: ID 70 becomes ID 73)
![](results/id_switches/13_frame657.jpg)
The person was hidden behind another for 1.9 s. ID 70 coasted on its last speed and ended up beside them with no overlap.

**3. Hidden too long** (02, frame 463: ID 8 becomes ID 45)
![](results/id_switches/02_frame463.jpg)
The person had no detection for 7.2 s. The track ended after `max_lost_s` = 5 s, so they returned as a new ID.

## An experiment that failed: warning the operator

We tried to flag IDs the tracker should doubt, such as a new ID beside a lost one. The pass mark, set beforehand, was
half the warnings correct and half the switches caught. The best rule reached 42% and 42% on the sequences it was
fitted to, and 28% and 26% on held-out ones. An operator would learn to ignore it, so it is not in the product. Position
and time alone cannot separate a returning person from a new one; appearance would be the next thing to try.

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
