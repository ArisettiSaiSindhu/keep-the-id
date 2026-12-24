"""Find every ID switch on a test sequence, say why it happened, and draw three of them.

    python -m evaluation.id_switches moving            # list all of them
    python -m evaluation.id_switches moving --draw 3 17 42

A switch is counted the way MOTA counts it: a real person was matched to one ID and is
later matched to another (IoU 0.5, keeping the previous pairing when it still holds).
"""

import argparse
import copy

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from keepid.geometry import iou_matrix

from .mot import ROOT, SPLIT, Sequence, load_config, track


def find_switches(seq, config):
    truth, last_id, last_frame, frames, switches = seq.truth(), {}, {}, {}, []

    def on_frame(f, tracker, dets, out):
        frames[f] = {"predicted": copy.deepcopy(tracker.predicted), "dets": dets[0],
                     "out": {t.id: t.box.copy() for t in out},
                     "looks": {t.id: t.look for t in tracker.tracks if t.id is not None}}
        gt_boxes, gt_ids = truth[f]
        ids = list(frames[f]["out"])
        if not ids or not len(gt_ids):
            return
        iou = iou_matrix(gt_boxes, [frames[f]["out"][i] for i in ids])
        bonus = np.array([[last_id.get(g) == i and last_frame.get(g) == f - 1 for i in ids] for g in gt_ids])
        value = np.where(iou >= 0.5, iou + 1000 * bonus, 0)
        for g, t in zip(*linear_sum_assignment(value, maximize=True)):
            if iou[g, t] < 0.5:
                continue
            person, new = gt_ids[g], ids[t]
            old = last_id.get(person)
            if old is not None and old != new:
                switches.append({"frame": f, "person": int(person), "old": old, "new": new,
                                 "last_seen": last_frame[person], "gt": gt_boxes[g]})
            last_id[person], last_frame[person] = new, f

    track(seq, config, on_frame)
    for s in switches:
        s["why"] = explain(s, frames, truth, seq.fps, config)
    return switches, frames


def explain(s, frames, truth, fps, config):
    """Name the rule in the tracker that lost this person."""
    old, new, start, end = s["old"], s["new"], s["last_seen"], s["frame"]
    gap = end - start
    prediction = next((p for p in frames[end]["predicted"] if p["id"] == old), None)
    if prediction is None:
        return (f"ended: ID {old} was unmatched for more than max_lost_s={config.max_lost_s} s "
                f"or left the picture ({gap / fps:.2f} s between matches)")
    if old in frames[end]["out"]:
        boxes, ids = truth[end]
        overlap = iou_matrix([frames[end]["out"][old]], boxes)[0] if len(ids) else np.zeros(1)
        owner = f"person {int(ids[overlap.argmax()])}" if overlap.max() >= 0.5 else "no labelled person"
        return f"swapped: ID {old} is now on {owner}, {gap} frame(s) after its last match here"
    overlap = float(iou_matrix([prediction["box"]], [s["gt"]])[0, 0])
    if overlap < config.iou_min:
        return (f"drifted: ID {old} predicted a box with IoU {overlap:.2f} to the person, "
                f"below iou_min={config.iou_min}, after {prediction['lost_s']:.2f} s lost")
    return f"beaten: ID {old} was close enough (IoU {overlap:.2f}) but ID {new} was matched first"


def draw(seq, s, frames, path):
    """Before and after, same crop: old ID green, new ID red, old prediction dashed blue."""
    scale_to = 480
    x1, y1, x2, y2 = s["gt"]
    half = max(y2 - y1, 120) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    panels = []
    for f, title in ((s["last_seen"], "before"), (s["frame"], "after")):
        capture = cv2.VideoCapture(str(seq.video))
        for _ in range(f):
            ok, image = capture.read()
        assert ok, f"cannot read frame {f}"
        image = cv2.resize(image, seq.size)
        left = int(np.clip(cx - half, 0, max(seq.size[0] - 2 * half, 0)))
        top = int(np.clip(cy - half, 0, max(seq.size[1] - 2 * half, 0)))
        crop = image[top : top + int(2 * half), left : left + int(2 * half)]
        k = scale_to / crop.shape[0]
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)

        def place(b):
            return [int(round(v)) for v in ((b[0] - left) * k, (b[1] - top) * k,
                                            (b[2] - left) * k, (b[3] - top) * k)]

        for i, b in frames[f]["out"].items():
            color = {s["old"]: (80, 200, 60), s["new"]: (60, 60, 230)}.get(i, (170, 170, 170))
            a = place(b)
            cv2.rectangle(crop, a[:2], a[2:], color, 3 if i in (s["old"], s["new"]) else 1)
            cv2.putText(crop, f"ID {i}", (a[0] + 4, max(a[1] - 6, 44)), 0, 0.6, color, 2, cv2.LINE_AA)
        if title == "after":
            for p in frames[f]["predicted"]:
                if p["id"] == s["old"] and s["old"] not in frames[f]["out"]:
                    a = place(p["box"])
                    for t in range(a[0], a[2], 12):
                        cv2.line(crop, (t, a[1]), (min(t + 6, a[2]), a[1]), (255, 160, 40), 2)
                        cv2.line(crop, (t, a[3]), (min(t + 6, a[2]), a[3]), (255, 160, 40), 2)
                    for t in range(a[1], a[3], 12):
                        cv2.line(crop, (a[0], t), (a[0], min(t + 6, a[3])), (255, 160, 40), 2)
                        cv2.line(crop, (a[2], t), (a[2], min(t + 6, a[3])), (255, 160, 40), 2)
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 26), (30, 30, 30), -1)
        cv2.putText(crop, f"{title}: frame {f}", (8, 19), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panels += [crop, np.full((crop.shape[0], 8, 3), 255, np.uint8)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.hstack(panels[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("camera", choices=["still", "moving"])
    parser.add_argument("--baseline", action="store_true", help="explain the baseline instead")
    parser.add_argument("--draw", type=int, nargs="*", default=[], metavar="N")
    args = parser.parse_args()
    seq = Sequence(SPLIT["test"][args.camera])
    switches, frames = find_switches(seq, load_config(camera_motion=not args.baseline))
    for n, s in enumerate(switches, 1):
        print(f"{n:3}. frame {s['frame']:4}  person {s['person']:3}  ID {s['old']} -> {s['new']}  {s['why']}")
    for n in args.draw:
        path = ROOT / "results/id_switches" / f"{seq.name[6:8]}_frame{switches[n - 1]['frame']}.jpg"
        draw(seq, switches[n - 1], frames, path)
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
