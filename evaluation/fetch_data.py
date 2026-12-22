"""Download the MOT17 labels, four preview videos and TrackEval (about 60 MB).

Files already in data/ are kept, so you can also place them there by hand.
"""

import subprocess
import urllib.request
import zipfile

from .mot import DATA, ROOT, SPLIT

SITE = "https://motchallenge.net"
TRACKEVAL = "https://github.com/JonathonLuiten/TrackEval"
TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"


def download(url, target):
    if target.exists():
        return
    print("downloading", url)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "keep-the-id"})
    with urllib.request.urlopen(request) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    part.rename(target)


def main():
    labels = DATA / "MOT17Labels.zip"
    download(f"{SITE}/data/MOT17Labels.zip", labels)
    if not (DATA / "labels").exists():
        with zipfile.ZipFile(labels) as z:
            z.extractall(DATA / "labels")
    for pair in SPLIT.values():
        for name in pair.values():
            download(f"{SITE}/sequenceVideos/{name}-raw.webm", DATA / "videos" / f"{name}-raw.webm")
    target = ROOT / "third_party" / "TrackEval"
    if not target.exists():
        subprocess.run(["git", "clone", "-q", TRACKEVAL, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", TRACKEVAL_COMMIT], check=True)
    print("ready")


if __name__ == "__main__":
    main()
