"""YOLOX-nano on ONNX Runtime. Pretrained on COCO; nothing here is trained by us."""

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(os.environ.get("DETECTOR_MODEL", Path(__file__).parent.parent / "models/yolox_nano.onnx"))
CLASSES = {0: "person", 8: "boat"}   # COCO class numbers we keep
NMS_IOU = 0.5


class Detector:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("DETECTOR_THREADS", os.cpu_count() or 1))
        self.session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]
        # The network predicts offsets from a grid of cells at three scales.
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.size // stride
            x, y = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack([x, y], 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, frame, score_min):
        """Return boxes (N,4) in frame pixels, scores (N,), COCO class numbers (N,)."""
        ratio = self.size / max(frame.shape[:2])
        small = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_LINEAR)
        small = small[: self.size, : self.size]
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        padded[: small.shape[0], : small.shape[1]] = small
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)   # BGR, 0-255, as trained
        out = self.session.run(None, {self.input_name: blob})[0][0]

        wanted = list(CLASSES)
        class_scores = out[:, 4:5] * out[:, [5 + c for c in wanted]]
        best = class_scores.argmax(1)
        scores = class_scores[np.arange(len(out)), best]
        keep = scores >= score_min
        center = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / ratio
        size = np.exp(out[keep, 2:4]) * self.stride[keep] / ratio
        scores, labels = scores[keep], np.array(wanted)[best[keep]]
        top_left = center - size / 2
        rects = np.hstack([top_left, size])
        chosen = np.array(cv2.dnn.NMSBoxesBatched(rects.tolist(), scores.tolist(), labels.tolist(),
                                                  score_min, NMS_IOU), int).reshape(-1)
        return np.hstack([top_left, top_left + size])[chosen], scores[chosen], labels[chosen]
