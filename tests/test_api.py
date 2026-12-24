import os
import tempfile
import time
from pathlib import Path

import pytest

os.environ["JOBS_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from service.app import app  # noqa: E402

SAMPLES = Path(__file__).parent.parent / "samples"
client = TestClient(app)


def send(name):
    with open(SAMPLES / name, "rb") as f:
        return client.post("/track", files={"file": (name, f, "video/mp4")})


def test_clip_goes_from_upload_to_tracks_and_video():
    job = send("people.mp4")
    assert job.status_code == 202
    url, deadline = job.json()["status_url"], time.time() + 180
    while (state := client.get(url).json())["status"] in ("queued", "processing"):
        assert time.time() < deadline
        time.sleep(0.3)
    assert state["status"] == "done", state
    assert state["tracks"]
    for t in state["tracks"]:
        assert 0 <= t["first_seen_s"] <= t["last_seen_s"] <= state["duration_s"]
        for start, end in t["hidden_s"]:
            assert t["first_seen_s"] < start < end <= t["last_seen_s"] + 0.01
        hidden = sum(end - start for start, end in t["hidden_s"])
        in_view = t["last_seen_s"] - t["first_seen_s"] - hidden
        assert abs(in_view - t["frames_seen"] / state["fps"]) < 0.15 + 0.02 * len(t["hidden_s"])
    assert client.get(state["video_url"]).headers["content-type"] == "video/mp4"
    assert client.get("/health").json()["ready"]


@pytest.mark.parametrize("name, words", [("too_long.mp4", "limit is 20 seconds"), ("not_a_video.mp4", "not a video")])
def test_bad_clips_get_a_clear_message(name, words):
    answer = send(name)
    assert answer.status_code == 400 and words in answer.json()["error"]


def test_missing_file_and_unknown_job():
    assert client.post("/track").status_code == 400
    assert client.get("/track/nope").status_code == 404
