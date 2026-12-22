"""A small job queue: one worker thread, one clip at a time, results kept on disk.

Requests only add to the queue or read a status, so the API stays quick while a long clip
is being tracked. One worker, because a single clip already uses every CPU core.
"""

import json
import logging
import queue
import shutil
import threading
import uuid
from pathlib import Path

from .video import BadClip, process

MAX_WAITING = 10
KEEP_JOBS = 50


class QueueFull(Exception):
    pass


class Jobs:
    def __init__(self, folder: Path, load_detector):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.load_detector = load_detector
        self.waiting = queue.Queue(MAX_WAITING)
        self.lock = threading.Lock()
        self.jobs = {}
        self.ready = False
        self.error = None
        self._restore()
        threading.Thread(target=self._work, daemon=True).start()

    def new_folder(self) -> Path:
        path = self.folder / uuid.uuid4().hex
        path.mkdir()
        return path

    def submit(self, path: Path) -> dict:
        job = {"job_id": path.name, "status": "queued", "progress": 0.0, "message": "Waiting to start"}
        with self.lock:
            self.jobs[path.name] = job
        try:
            self.waiting.put_nowait(path)
        except queue.Full:
            with self.lock:
                del self.jobs[path.name]
            raise QueueFull from None
        self._drop_oldest()
        return dict(job)

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _set(self, job_id, **values):
        with self.lock:
            self.jobs[job_id].update(values)

    def _work(self):
        try:
            detector = self.load_detector()
        except Exception:
            logging.exception("detector failed to load")
            self.error = "The detector could not be loaded. See the service log."
            return
        self.ready = True
        while True:
            path = self.waiting.get()
            job_id = path.name
            self._set(job_id, status="processing", message="Tracking")
            try:
                result = process(path / "input", path / "annotated.mp4", detector,
                                 lambda p: self._set(job_id, progress=round(p, 3)))
                self._set(job_id, status="done", progress=1.0, message="Finished",
                          video_url=f"/track/{job_id}/video", **result)
            except BadClip as e:
                self._set(job_id, status="failed", message=str(e))
            except Exception:
                logging.exception("job %s failed", job_id)
                self._set(job_id, status="failed",
                          message="Something went wrong while tracking this clip. Please try another one.")
            (path / "input").unlink(missing_ok=True)   # the upload itself is not kept
            (path / "job.json").write_text(json.dumps(self.get(job_id)))

    def _restore(self):
        """Finished jobs survive a restart. Half-done ones are cleared."""
        for path in sorted(self.folder.iterdir(), key=lambda p: p.stat().st_mtime):
            if (path / "job.json").exists():
                self.jobs[path.name] = json.loads((path / "job.json").read_text())
            else:
                shutil.rmtree(path, ignore_errors=True)

    def _drop_oldest(self):
        with self.lock:
            finished = [j for j, v in self.jobs.items() if v["status"] in ("done", "failed")]
            old = finished[: max(0, len(self.jobs) - KEEP_JOBS)]
            for job_id in old:
                del self.jobs[job_id]
        for job_id in old:
            shutil.rmtree(self.folder / job_id, ignore_errors=True)
