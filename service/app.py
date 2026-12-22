"""HTTP API: POST /track, GET /track/{job_id}, GET /health."""

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile

import keepid

from .jobs import Jobs, QueueFull
from .video import BadClip, check_clip, tracker_config

MAX_BYTES = 200 * 1024 * 1024


def _load_detector():
    from .detector import Detector
    return Detector()


app = FastAPI(title="Keep the ID", version=keepid.__version__)
jobs = Jobs(Path(os.environ.get("JOBS_DIR", "runs/jobs")), _load_detector)


def problem(status, message):
    return JSONResponse({"error": message}, status)


@app.post("/track", status_code=202)
async def start(request: Request):
    """Accept a clip as a multipart form file (any field name) or as the raw request body."""
    if int(request.headers.get("content-length") or 0) > MAX_BYTES:
        return problem(413, f"This file is too big. The limit is {MAX_BYTES >> 20} MB.")
    folder = jobs.new_folder()
    accepted = False
    try:
        size = await _save(request, folder / "input")
        if not size:
            return problem(400, "No clip was sent. Attach a video file.")
        await run_in_threadpool(check_clip, folder / "input")
        job = jobs.submit(folder)
        accepted = True
        return {**job, "status_url": f"/track/{job['job_id']}"}
    except BadClip as e:
        return problem(400, str(e))
    except OverflowError:
        return problem(413, f"This file is too big. The limit is {MAX_BYTES >> 20} MB.")
    except QueueFull:
        return problem(503, "Too many clips are waiting. Please try again in a minute.")
    finally:
        if not accepted:
            shutil.rmtree(folder, ignore_errors=True)


async def _save(request, target) -> int:
    size = 0
    with open(target, "wb") as out:
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            async with request.form() as form:
                clip = next((v for v in form.values() if isinstance(v, UploadFile)), None)
                while clip and (chunk := await clip.read(1 << 20)):
                    size += out.write(chunk)
        else:
            async for chunk in request.stream():
                size += out.write(chunk)
                if size > MAX_BYTES:
                    raise OverflowError
    return size


@app.get("/track/{job_id}")
def status(job_id: str):
    return jobs.get(job_id) or problem(404, "No job with this ID. It may have been cleared.")


@app.get("/track/{job_id}/video")
def video(job_id: str):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return problem(404, "There is no finished clip for this job.")
    return FileResponse(jobs.folder / job_id / "annotated.mp4", media_type="video/mp4")


@app.get("/health")
def health():
    body = {
        "status": "ready" if jobs.ready else ("error" if jobs.error else "starting"),
        "ready": jobs.ready, "tracker_version": keepid.__version__,
        "settings": vars(tracker_config()), "jobs_waiting": jobs.waiting.qsize(),
    }
    if jobs.error:
        body["error"] = jobs.error
    return JSONResponse(body, 200 if jobs.ready else 503)
