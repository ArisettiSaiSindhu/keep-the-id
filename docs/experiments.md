# Experiments and detail

The README has the short version. The scores can be rerun with the commands under "Notes on the main results". The position-rule variants, the
larger detector, the whole-body test and the detector-feature comparison were one-off trials whose scripts are not kept here.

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
4. **Checks clothing colour when someone returns** (`appearance.py`). A hidden person's match is refused if the
   colours differ, and searched for further away if they agree.
5. **Starts, keeps or ends** tracks (`tracker.py`). An ID is given after `confirm_hits` detections in a
   row (1 for the clean MOT17 detections, 3 in the product, whose small detector raises more false alarms). A hidden
   target keeps its ID for `max_lost_s` seconds, then a returning one gets a new ID.

## Notes on the main results

Test sequences only. Settings were tuned on 09 and 10 for the baseline, frozen, then reused unchanged for the
improvement. See `SEQUENCES.md` and `results/tuning.csv`.


Speed on an ASUS Vivobook (Intel Core i7-1255U, 16 GB, Windows 11, in Docker): detector 14.9 ms, camera motion
2.7 ms and tracking 1.9 ms per frame with 20 targets. More in `results/scaling.md`.

**Did camera motion help? Partly.** On the moving camera, ID switches fell from 63 to 41 and HOTA rose 1.8 points,
but IDF1 did not improve (56.8 to 56.6). It removed switches without making people keep one ID for longer overall.
On the still camera there is no motion to correct, and it was slightly worse (one more switch, IDF1 down 0.7). We
keep it on in the product because that is meant for moving cameras. Set `CAMERA_MOTION=off` in a `.env` file to turn it off.

IDF1 and HOTA matter most here because they fall when an identity changes. MOTA mostly counts missed and false
boxes. All scores are limited by detection: on 02 the supplied file averages 13.6 boxes per frame for 31 labelled
people. Tuning differences under about one point of IDF1 come from two short sequences, so treat them as noise.

Reproduce (about 75 MB of downloads, CPU only):

```
pip install -r requirements-dev.txt
python -m evaluation.fetch_data
python -m evaluation.tune
python -m evaluation.report
python -m evaluation.id_switches moving
python -m evaluation.id_warnings
python -m evaluation.followup test
python -m evaluation.product_check
python -m evaluation.repair development
python -m evaluation.repair seen
pytest
```

## Follow-up: clothing colour

On 05, 09 and 10, 71 of the 76 switches left after camera motion came while the person had no detection for most of
the gap. Position rules did not help (centre distance, direction, growing search areas, varying thresholds: about 20
variants, none a clear gain). Colour did. We froze its settings, then scored 04 and 11 **once**; they had never been scored.

| Sequence | Version | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| still camera (04) | Camera motion | 53.0 | 60.7 | 53.1 | 26 |
| still camera (04) | + clothing colour | 53.7 | 62.9 | 53.1 | 28 |
| moving camera (11) | Camera motion | 53.8 | 62.9 | 56.4 | 12 |
| moving camera (11) | + clothing colour | 55.3 | 64.0 | 56.5 | 9 |

It met the rule in `SEQUENCES.md`. The product uses a weaker detector, so we checked it there too, on 05, 09 and 10:
switches fell from 112 to 95 and mean IDF1 rose 0.8 (`results/product_check.md`). It is therefore on in the product;
`CLOTHING_COLOUR=off` in a `.env` file turns it off. It is not free: in our own `people.mp4` sample, the woman in black goes undetected for two frames, then
scores only 0.59 against her stored colours (0.80 needed) and gets a new ID. Without colour she keeps it. The gain
is modest: mean IDF1 up 1.7, total switches 38 to 37, and two more switches on 04. The main table above is
unchanged and does not include colour, because 02 and 13 had already been seen.

## An experiment that failed: warning the operator

We tried to flag IDs the tracker should doubt, such as a new ID beside a lost one. The pass mark, set beforehand, was
half the warnings correct and half the switches caught. The best rule reached 42% and 42% on the sequences it was
fitted to, and 28% and 26% on held-out ones. An operator would learn to ignore it, so it is not in the product. Position
and time alone cannot separate a returning person from a new one, which led to the clothing-colour follow-up. Adding
colour to the warnings did not rescue them: 30% and 23% on held-out sequences. The page shows a fact instead of a
guess: gaps in each ID's bar mark when it was hidden.

## Two changes we rejected

Both were tried with the product's own detector on 05, 09 and 10, under the rule in `SEQUENCES.md`
(now: IDF1 48.3, 95 switches). A lower score threshold, 0.35, gave IDF1 49.8 but 98 switches. The larger YOLOX-tiny gave
IDF1 50.5 and found more people (MOTA 40.0 to 45.6), but 104 switches. Both break the rule that switches must not rise.

## Whole-clip repair

Two pieces are joined if the break is under 5 s, their colours agree by at least 0.90, their heights are within 30%, and
running one forwards and the other backwards brings them within one body height of each other. Longer fills (1 to 3 s)
raised HOTA and IDF1 further but added ID switches with the product's detector, so we kept half a second.

Development, where the settings were chosen:

| Sequence | Version | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| 05 | Camera + colour | 44.7 | 58.6 | 47.3 | 21 |
| 05 | + whole-clip repair | 46.0 | 60.0 | 48.9 | 20 |
| 09 | Camera + colour | 50.5 | 63.5 | 53.2 | 9 |
| 09 | + whole-clip repair | 52.9 | 65.5 | 56.4 | 10 |
| 10 | Camera + colour | 47.0 | 58.5 | 51.3 | 44 |
| 10 | + whole-clip repair | 48.1 | 60.0 | 52.9 | 41 |

Mean HOTA 47.4 to 49.0, IDF1 60.2 to 61.8, MOTA 50.6 to 52.7; ID switches 74 to 71.

Other sequences, scored once after freezing. Earlier versions had been scored on them, so they are not unseen:

| Sequence | Version | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| 02 | Camera + colour | 34.5 | 40.5 | 30.4 | 26 |
| 02 | + whole-clip repair | 35.2 | 41.5 | 31.4 | 25 |
| 13 | Camera + colour | 48.7 | 58.7 | 49.0 | 42 |
| 13 | + whole-clip repair | 49.8 | 59.7 | 51.1 | 32 |
| 04 | Camera + colour | 53.7 | 62.9 | 53.1 | 28 |
| 04 | + whole-clip repair | 53.7 | 62.7 | 53.4 | 27 |
| 11 | Camera + colour | 55.3 | 64.0 | 56.5 | 9 |
| 11 | + whole-clip repair | 56.4 | 65.2 | 57.7 | 9 |

Mean HOTA 48.0 to 48.8, IDF1 56.5 to 57.3, MOTA 47.2 to 48.4; ID switches 105 to 93.

With the product's own detector on 05, 09 and 10: HOTA 36.2 to 37.9, IDF1 48.3 to 51.0, MOTA 40.0 to 42.3, ID switches
95 to 92.

## A cue we did not add: the detector's own features

YOLOX-nano already computes features for every person, so we compared seven of its layers with clothing colour as a way
to recognise someone. On 05, 09 and 10, after a 1.2 s gap, colour ranked the right person above a wrong one in 98.9%
of comparisons. The best layer reached 96.8%. This used only well-detected people, where colour is at its best. It
suggests that most lost IDs come from missed or cut-off people, not from colour being too weak to tell people apart.

## What still fails

- A target hidden for longer than `max_lost_s`, or that leaves the picture and returns, gets a new ID.
  Clothing colour helps within that time, but not for people dressed alike or in changing light.
- Clothing colour can refuse the right person. Someone who walks in from the picture's edge is first seen cut off, so
  their stored colours are wrong. After a 0.8 s blank picture in our sample, all three people got new IDs, although two
  were predicted with 0.67 overlap. Ignoring cut-off boxes sounds right, but on 05, 09 and 10 it gave no gain
  (IDF1 48.3 to between 46.9 and 48.4), so we did not adopt it.
- YOLOX-nano sees the frame at 416 px, so small, distant targets are missed.
- Camera motion is one flat transform. Strong parallax, or a frame with little background, breaks it; with too
  few points it falls back to "no motion".
