# Tuning and test sequences

Chosen before any tuning, and before any score was computed. `sequences.json` holds
the same choice in the form the code reads.

| Use  | Still camera | Moving camera |
|------|--------------|---------------|
| Tune | MOT17-09     | MOT17-10      |
| Test | MOT17-02     | MOT17-13      |

Why this split: 13 is filmed from a turning bus, the strongest camera motion in the
set, so it is the hardest fair test for a moving-camera tracker. 10 is a milder
hand-carried camera, so tuning never sees motion like the test's.

Rule: `evaluation/tune.py` only ever reads the "tune" pair. Settings are frozen before
the "test" pair is scored. The improvement uses the same frozen settings as the baseline.

## Follow-up: clothing colour

Added later, after 02 and 13 had been scored, so those two cannot judge it fairly.

| Use | Sequences |
|---|---|
| Develop and choose settings | 05, 09, 10 |
| Final test, scored once | MOT17-04 (still), MOT17-11 (moving) |

04 and 11 had never been scored when this was written. Pass rule, set before any follow-up
idea was tried: mean HOTA and mean IDF1 both rise, total ID switches do not, and no sequence
loses more than 1 point of IDF1. If it fails, the product stays without it.
