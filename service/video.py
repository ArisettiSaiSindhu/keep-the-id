"""Check an uploaded clip, then track it and write an annotated copy.

Two passes: the first detects and tracks, the second draws. In between, keepid/offline.py
uses the whole clip to rejoin broken tracks and fill short gaps.
"""

import colorsys
import json
import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

from keepid.appearance import describe
from keepid.camera import CameraMotion
from keepid.offline import OfflineConfig, refine
from keepid.tracker import Tracker, TrackerConfig

from .detector import CLASSES

MAX_SECONDS = 20
MAX_WIDTH = 1280                       # bigger clips are shrunk; the detector sees 416 px anyway
CONFIG_FILE = Path(__file__).parent.parent / "tracker_config.json"
# Two settings belong to the detector, not to the tracker, so the MOT17 values do not carry
# over. YOLOX-nano gives lower scores, and at this threshold it raises more false alarms,
# so a target must be seen three times before it gets an ID.
CONFIRM_HITS = 3
DETECTOR_SCORE_MIN = float(os.environ.get("DETECTOR_SCORE_MIN", 0.4))
CAMERA_MOTION = os.environ.get("CAMERA_MOTION", "on") != "off"
CLOTHING_COLOUR = os.environ.get("CLOTHING_COLOUR", "on") != "off"
TRACK_REPAIR = os.environ.get("TRACK_REPAIR", "on") != "off"
TRACKING_SHARE = 0.85                  # of the progress bar; drawing takes the rest


class BadClip(ValueError):
    """The clip cannot be processed. The message is shown to the user."""


def tracker_config() -> TrackerConfig:
    tuned = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    return TrackerConfig(**{**tuned, "det_score_min": DETECTOR_SCORE_MIN,
                            "confirm_hits": CONFIRM_HITS, "camera_motion": CAMERA_MOTION,
                            "appearance": CLOTHING_COLOUR})


def check_clip(path) -> None:
    """Reject anything we can tell is wrong before queueing it."""
    capture = cv2.VideoCapture(str(path))
    ok, _ = capture.read() if capture.isOpened() else (False, None)
    fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    if not ok:
        raise BadClip("This file is not a video we can read. Please upload an MP4, MOV, WebM or AVI clip.")
    if not 1 <= fps <= 240:
        raise BadClip("This clip has no usable frame rate. Please re-export it as MP4 and try again.")
    if frames > 0 and frames / fps > MAX_SECONDS + 0.5:
        raise BadClip(f"This clip is {frames / fps:.0f} seconds long. The limit is {MAX_SECONDS} seconds.")


def process(source, target, detector, on_progress) -> dict:
    """Track `source`, write an H.264 copy with boxes to `target`, return the track list."""
    frames, cameras, labels, fps = _track(source, detector, lambda p: on_progress(p * TRACKING_SHARE))
    repair = OfflineConfig() if TRACK_REPAIR else OfflineConfig(link_max_s=0, fill_max_s=0)
    shown = refine(frames, cameras, fps, repair)
    _write(source, target, shown, fps, lambda p: on_progress(TRACKING_SHARE + p * (0.99 - TRACKING_SHARE)))
    return {"fps": fps, "frames": len(shown), "duration_s": round(len(shown) / fps, 2),
            "tracks": _summary(shown, labels, fps)}


def _track(source, detector, on_progress):
    """First pass -> ({id: (box, look)} per frame, camera motion per frame, {id: label}, fps)."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    limit = int((MAX_SECONDS + 0.5) * fps)
    total = expected if 0 < expected <= limit else limit
    tracker, camera, frames, cameras, label_of = Tracker(tracker_config()), CameraMotion(), [], [], {}
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if len(frames) >= limit:   # some files do not state their length, so check again here
                raise BadClip(f"This clip is longer than the {MAX_SECONDS} second limit.")
            frame = _fit(frame)
            boxes, scores, labels = detector(frame, DETECTOR_SCORE_MIN)
            motion = camera.update(frame, boxes) if CAMERA_MOTION else None
            looks = describe(frame, boxes) if CLOTHING_COLOUR else None
            out = tracker.update(boxes, scores, 1 / fps, labels, motion, looks)
            look_of = {t.id: t.look for t in tracker.tracks}
            frames.append({t.id: (t.box, look_of[t.id]) for t in out})
            cameras.append(motion)
            label_of.update({t.id: CLASSES[t.label] for t in out})
            on_progress(min(len(frames) / total, 1))
    finally:
        capture.release()
    if not frames:
        raise BadClip("No frames could be read from this clip.")
    return frames, cameras, label_of, fps


def _write(source, target, shown, fps, on_progress):
    """Second pass: draw the finished tracks."""
    capture, writer = cv2.VideoCapture(str(source)), None
    try:
        for n, boxes in enumerate(shown):
            frame = _fit(capture.read()[1])
            for track_id, (box, measured) in boxes.items():
                _draw(frame, track_id, box, measured)
            if writer is None:
                writer = _writer(target, frame.shape[1], frame.shape[0], fps)
            writer.stdin.write(frame.tobytes())
            on_progress((n + 1) / len(shown))
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg could not write the annotated clip")
    finally:
        capture.release()
        if writer and writer.poll() is None:
            writer.kill()


def _summary(shown, labels, fps):
    """One entry per ID. A frame counts as seen only if the detector really saw the target."""
    seen = {}
    for n, boxes in enumerate(shown):
        for track_id, (_, measured) in boxes.items():
            if measured:
                seen.setdefault(track_id, []).append(n)
    return [{
        "id": i, "label": labels[i],
        "first_seen_s": round(at[0] / fps, 2), "last_seen_s": round(at[-1] / fps, 2),
        "frames_seen": len(at),
        "hidden_s": [[round((a + 1) / fps, 2), round(b / fps, 2)] for a, b in zip(at, at[1:]) if b - a > 1],
        "color": "#%02x%02x%02x" % _color(i),
    } for i, at in sorted(seen.items())]


def _fit(frame):
    """Shrink to MAX_WIDTH and make both sides even, which H.264 requires."""
    h, w = frame.shape[:2]
    k = min(1.0, MAX_WIDTH / max(h, w))
    size = max(int(w * k) // 2 * 2, 2), max(int(h * k) // 2 * 2, 2)
    return frame if size == (w, h) else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _color(track_id):
    """RGB. Stepping the hue by the golden ratio keeps neighbouring IDs far apart."""
    r, g, b = colorsys.hsv_to_rgb(track_id * 0.618034 % 1, 0.75, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def _draw(frame, track_id, box, measured):
    """A thin box means the target was hidden and its position was filled in."""
    color = _color(track_id)[::-1]
    size = max(frame.shape[:2]) / 1280
    line = max(2, round(3 * size)) if measured else 1
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, line, cv2.LINE_AA)
    text, font = f"ID {track_id}", max(0.5, 0.8 * size)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
    top = max(y1 - h - base - 4, 0)
    left = min(max(x1, 0), frame.shape[1] - w - 8)
    cv2.rectangle(frame, (left, top), (left + w + 8, top + h + base + 4), color, -1)
    cv2.putText(frame, text, (left + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, font,
                (255, 255, 255), 2, cv2.LINE_AA)


def _writer(target, width, height, fps):
    """Browsers cannot play OpenCV's own MP4 output, so pipe raw frames to ffmpeg."""
    return subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(target),
    ], stdin=subprocess.PIPE)
