# Keep the ID

Upload a clip of up to 20 seconds and get it back with a box and an ID on each person or boat, plus a list of when
each ID was first seen, last seen and hidden. It is built for a camera that moves.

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

nginx (one address) serves the page and passes API calls to the tracking service. A queue feeds one worker, so a long
clip never freezes the page. For each frame, the tracker in `keepid/`:

1. **Predicts** where each track should be, with a Kalman filter.
2. **Moves the predictions with the camera**, using background points. This is the improvement we measured.
3. **Matches** boxes one to one by largest total overlap. Visible tracks choose first, then hidden ones.
4. **Checks clothing colour** before giving a returning person their old ID.
5. **Repairs the finished clip** (`offline.py`): an upload is already complete, so it rejoins broken tracks and fills
   gaps of up to half a second. Filled-in boxes are drawn thin.
6. **Starts and ends tracks.** A hidden target keeps its ID for up to 5 seconds, so a 2-second gap is survivable if the
   prediction still overlaps or the colours agree.

## Results

Test sequences only. Settings were tuned on 09 and 10, then frozen (`SEQUENCES.md`). Reproduced on an ASUS Vivobook
(Core i7-1255U, 16 GB, Windows 11, Docker).

<!-- results -->
| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still camera (02) | 35.6 | 41.3 | 30.5 | 16 |
| Baseline | moving camera (13) | 46.1 | 56.8 | 48.1 | 63 |
| With camera motion | still camera (02) | 34.8 | 40.6 | 30.5 | 17 |
| With camera motion | moving camera (13) | 47.9 | 56.6 | 49.0 | 41 |
<!-- /results -->

**Camera motion helped only partly.** On the moving camera, ID switches fell by a third, but IDF1 did not improve. On
the still camera it was slightly worse. IDF1 and HOTA matter most here, because they fall when an identity changes.

**Follow-up:** clothing colour was added later and scored once on two unseen sequences, 04 and 11. Mean IDF1 rose from
61.8 to 63.4, and ID switches went from 38 to 37. The table above does not include it.

**Whole-clip repair** was added last, with settings chosen on 05, 09 and 10. On 02, 13, 04 and 11, which earlier versions
had already been scored on, ID switches fell from 105 to 93 and mean IDF1 rose from 56.5 to 57.3. It cannot run live,
because it needs the end of the clip. With every step on, 13 (moving) reaches HOTA 49.8, IDF1 59.7 and 32 switches,
against 63 for the baseline. Still camera 02 gets worse, from 16 to 25 switches, mostly from the colour check.

Commands to reproduce, and the ideas that failed, are in [docs/experiments.md](docs/experiments.md).

## Three ID switches

These are from the version with camera motion only.


Green is the old ID, red the new one, dashed blue where the old ID was predicted to be.

**1. The wrong track chose first** (02, frame 273: ID 19 becomes ID 3)
![](results/id_switches/02_frame273.jpg)
ID 19 missed one detection, so it became "lost". Next frame its prediction overlapped the person by 0.88, but visible
tracks choose before lost ones, and ID 3 beside it overlapped by 0.32, above `iou_min` = 0.1. ID 3 took the box.
The rule that protects visible tracks caused this. Letting both groups compete would have kept this ID, but on 05, 09
and 10 it raised switches from 76 to 87, so the rule stays.

**2. The prediction drifted** (13, frame 657: ID 70 becomes ID 73)
![](results/id_switches/13_frame657.jpg)
The person was hidden behind another for 1.9 s. ID 70 coasted on its last speed and ended up beside them with no overlap.

**3. Hidden too long** (02, frame 463: ID 8 becomes ID 45)
![](results/id_switches/02_frame463.jpg)
The person had no detection for 7.2 s. The track ended after `max_lost_s` = 5 s, so they returned as a new ID.

## One decision and what it cost

Track settings are in seconds, not frames, so a 14 fps clip and a 30 fps clip behave alike. The cost is that
every caller must know the true time between frames. Phone clips with an uneven frame rate are treated as
even, so their timing is slightly off.

## What still fails

- **Long gaps:** a target hidden for over 5 seconds, or one that turns while hidden, usually gets a new ID.
- **People first seen cut off by the picture's edge:** their stored colours are wrong, so the right match can be refused.
- **Small, distant targets:** YOLOX-nano sees the frame at 416 px and misses them.
- **Depth:** camera motion is one flat transform, so strong parallax breaks it.

## Other people's work

YOLOX-nano (Megvii, Apache 2.0), TrackEval (MIT, used for scoring only), SciPy's Hungarian solver, OpenCV's
optical flow and RANSAC, and sample clips from Intel's sample-videos (CC BY 4.0). The idea of moving Kalman
predictions with the camera follows BoT-SORT; the code is written here.

**AI use:** Claude wrote the code, tests and this README, and ran the experiments. The product was run, good and bad clips
were tried, and both result tables were reproduced by hand on the laptop named above.
