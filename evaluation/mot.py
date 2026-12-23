"""Read MOT17 files, run the tracker on them, and score the result with TrackEval."""

import configparser
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from keepid.appearance import describe
from keepid.camera import CameraMotion
from keepid.tracker import Tracker, TrackerConfig

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
SPLIT = json.loads((ROOT / "sequences.json").read_text())
CONFIG_FILE = ROOT / "tracker_config.json"


class Sequence:
    def __init__(self, name):
        self.name = name
        found = sorted(DATA.glob(f"labels/**/{name}/seqinfo.ini"))
        if not found:
            sys.exit(f"{name} not found under {DATA}. Run: python -m evaluation.fetch_data")
        self.folder = found[0].parent
        info = configparser.ConfigParser()
        info.read(found[0])
        info = info["Sequence"]
        self.fps = float(info["frameRate"])
        self.length = int(info["seqLength"])
        self.size = int(info["imWidth"]), int(info["imHeight"])
        self.video = DATA / "videos" / f"{name}-raw.webm"

    def detections(self):
        """frame number -> (boxes, scores). MOT pixels start at 1, ours at 0."""
        return self._by_frame(np.loadtxt(self.folder / "det/det.txt", delimiter=",", ndmin=2))

    def truth(self):
        """frame number -> (boxes, ids), pedestrians that count for scoring only."""
        rows = np.loadtxt(self.folder / "gt/gt.txt", delimiter=",", ndmin=2)
        rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1)]
        return self._by_frame(rows, value=1)

    def _by_frame(self, rows, value=6):
        boxes = rows[:, 2:6].copy()
        boxes[:, :2] -= 1
        boxes[:, 2:] += boxes[:, :2]
        return {
            f: (boxes[rows[:, 0] == f], rows[rows[:, 0] == f, value])
            for f in range(1, self.length + 1)
        }

    def camera_motion(self):
        """Per-frame camera motion from the preview video, cached on disk.

        The preview can be smaller than the original, so motion is scaled to label pixels.
        """
        cache = RUNS / "camera" / f"{self.name}.npy"
        if cache.exists():
            return np.load(cache)
        capture = cv2.VideoCapture(str(self.video))
        dets, motion, out = self.detections(), CameraMotion(), []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            boxes = dets.get(len(out) + 1, (np.empty((0, 4)),))[0]
            out.append(motion.update(frame, boxes, scale=self.size[0] / frame.shape[1]))
        if len(out) != self.length:
            sys.exit(f"{self.video.name} has {len(out)} frames, labels have {self.length}")
        print(f"  {self.name}: camera motion not found on {motion.failures} of {len(out)} frames")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, np.array(out))
        return np.array(out)


    def looks(self):
        """Clothing colours of every detection, one array per frame, cached on disk."""
        cache = RUNS / "looks" / f"{self.name}.npz"
        dets = self.detections()
        if not cache.exists():
            capture, out = cv2.VideoCapture(str(self.video)), []
            for f in range(1, self.length + 1):
                ok, frame = capture.read()
                if not ok:
                    sys.exit(f"{self.video.name} ended at frame {f}, labels have {self.length}")
                out.append(describe(frame, dets[f][0], scale=self.size[0] / frame.shape[1]))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, np.concatenate(out))
        rows = np.load(cache)["arr_0"]
        ends = np.cumsum([len(dets[f][0]) for f in range(1, self.length + 1)])
        return np.split(rows, ends[:-1])


def load_config(**changes) -> TrackerConfig:
    values = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    return TrackerConfig(**{**values, **changes})


def track(seq: Sequence, config: TrackerConfig, on_frame=None):
    """Run the tracker over one sequence -> rows [frame, id, x, y, w, h] in MOT pixels."""
    tracker = Tracker(config)
    dets = seq.detections()
    camera = seq.camera_motion() if config.camera_motion else None
    looks = seq.looks() if config.appearance else None
    rows = []
    for f in range(1, seq.length + 1):
        out = tracker.update(*dets[f], dt=1 / seq.fps,
                             camera=None if camera is None else camera[f - 1],
                             looks=None if looks is None else looks[f - 1])
        for t in out:
            x1, y1, x2, y2 = t.box
            rows.append([f, t.id, x1 + 1, y1 + 1, x2 - x1, y2 - y1])
        if on_frame:
            on_frame(f, tracker, dets[f], out)
    return rows


def score(name: str, results: dict) -> dict:
    """Score {Sequence: rows} with TrackEval -> {sequence name: metrics, "COMBINED": ...}."""
    trackeval = _import_trackeval()
    folder = RUNS / "trackeval" / name
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    for seq, rows in results.items():
        (folder / "data" / f"{seq.name}.txt").write_text("".join(
            f"{f},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n" for f, i, x, y, w, h in rows))
    first = next(iter(results))
    with contextlib.redirect_stdout(io.StringIO()):
        dataset = trackeval.datasets.MotChallenge2DBox({
            "GT_FOLDER": str(first.folder.parent), "TRACKERS_FOLDER": str(folder.parent),
            "TRACKERS_TO_EVAL": [name], "SKIP_SPLIT_FOL": True, "PRINT_CONFIG": False,
            "SEQ_INFO": {s.name: s.length for s in results},
        })
        evaluator = trackeval.Evaluator({
            "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
            "BREAK_ON_ERROR": True, "LOG_ON_ERROR": None,
        })
        quiet = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
        raw, _ = evaluator.evaluate([dataset], [
            trackeval.metrics.HOTA(quiet), trackeval.metrics.CLEAR(quiet),
            trackeval.metrics.Identity(quiet)])
    out = {}
    for key, classes in raw["MotChallenge2DBox"][name].items():
        m = classes["pedestrian"]
        out["COMBINED" if key == "COMBINED_SEQ" else key] = {
            "HOTA": 100 * float(np.mean(m["HOTA"]["HOTA"])),
            "AssA": 100 * float(np.mean(m["HOTA"]["AssA"])),
            "IDF1": 100 * float(m["Identity"]["IDF1"]),
            "MOTA": 100 * float(m["CLEAR"]["MOTA"]),
            "IDSW": int(m["CLEAR"]["IDSW"]),
        }
    return out


def _import_trackeval():
    source = ROOT / "third_party" / "TrackEval"
    if not source.exists():
        sys.exit("TrackEval missing. Run: python -m evaluation.fetch_data")
    # TrackEval still uses aliases that NumPy removed in 1.24.
    for alias, real in {"float": float, "int": int, "bool": bool}.items():
        if alias not in np.__dict__:
            setattr(np, alias, real)
    sys.path.insert(0, str(source))
    import trackeval
    return trackeval
