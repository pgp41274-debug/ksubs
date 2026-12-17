# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "python-multipart", "httpx", "imageio-ffmpeg"]
# ///
"""Upload -> subtitles, end to end with real ffmpeg. Run: uv run test_files.py

Whisper is faked (no Groq key needed), but everything around it is real:
the upload endpoint, audio extraction from a video, cutting into overlapping
pieces, and stitching the pieces back onto the file's clock. The fake hears a
numbered line every 20 s of the file, so the finished .srt must contain each
line exactly once, at exactly its time.
"""
import glob
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
from fastapi.testclient import TestClient

import app

FF = imageio_ffmpeg.get_ffmpeg_exe()
STEP = 20.0
work = Path(tempfile.mkdtemp(prefix="ksubs-test-"))


def make(name: str, seconds: int, video: bool) -> Path:
    out = work / name
    args = [FF, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    if video:
        args += ["-f", "lavfi", "-i", f"testsrc=size=160x120:rate=5:duration={seconds}",
                 "-c:v", "mpeg4", "-shortest"]
    args += ["-ac", "1", "-ar", "16000", str(out)]
    subprocess.run(args, check=True)
    return out


def fake_whisper(total: float, seen: list):
    """Stands in for transcribe_groq: knows the file's grid of lines and
    returns the ones inside this piece, on the piece's own clock."""
    plans = app.plan_chunks(total)

    def transcribe(piece: Path, log=print, language="en"):
        k = int(re.search(r"part(\d+)", piece.name).group(1))
        p = plans[k]
        got = app.media_duration(piece)
        assert abs(got - p["cut_len"]) < 0.2, f"piece {k} is {got:.2f}s, planned {p['cut_len']:.2f}s"
        seen.append((k, language))
        segs, t = [], 0.0
        while t < total:
            if p["cut_start"] <= t and t + 1.0 <= p["cut_start"] + p["cut_len"]:
                segs.append({"start": t - p["cut_start"], "end": t + 1.0 - p["cut_start"],
                             "ko": f"line at {t:.0f}s", "en": ""})
            t += STEP
        return segs
    return transcribe


def run(client: TestClient, path: Path, language: str) -> dict:
    with path.open("rb") as f:
        r = client.post("/jobs/upload", files={"file": (path.name, f, "application/octet-stream")},
                        data={"language": language})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    for _ in range(600):
        j = client.get(f"/jobs/{job_id}").json()
        if j["stage"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["stage"] == "done", j.get("error")
    srt = client.get(f"/jobs/{job_id}/srt").text
    return {"job": j, "srt": srt}


def srt_lines(srt: str) -> list[tuple[str, str]]:
    blocks = [b.split("\n") for b in srt.strip().split("\n\n")]
    return [(b[1].split(" --> ")[0], b[2]) for b in blocks]


def ts(sec: float) -> str:
    return app.fmt_ts(sec)


app.GROQ_KEYS = ["fake"]
client = TestClient(app.app)
before = set(glob.glob(os.path.join(tempfile.gettempdir(), "ksubs-file-*")))

# ---- a 25-minute English audio file: 3 pieces, 75 lines, each once --------

total = 1500
audio = make("talk.mp3", total, video=False)
seen: list = []
app.transcribe_groq = fake_whisper(app.media_duration(audio), seen)
translated = []
real_translate = app.translate
app.translate = lambda *a, **k: translated.append(1) or 0

out = run(client, audio, "en")
lines = srt_lines(out["srt"])
want = [(ts(t), f"line at {t:.0f}s") for t in [i * STEP for i in range(int(total / STEP))]]
assert lines == want, f"{len(lines)} lines; first mismatch: " + str(
    next(((a, b) for a, b in zip(lines, want) if a != b), (lines[len(want):], want[len(lines):])))
assert [k for k, _ in seen] == [0, 1, 2], seen
assert all(lang == "en" for _, lang in seen), "language must reach whisper"
assert translated == [], "English must not be sent for translation"
assert out["job"]["title"] == "talk"
print(f"ok  25-min audio: {len(seen)} pieces, {len(lines)} lines, each once at its exact time")

# ---- a video file: audio extracted, Korean path translates -----------------

video = make("clip.mp4", 45, video=True)
seen.clear()
app.transcribe_groq = fake_whisper(45.0, seen)


def fake_translate(cues, job=None, log=print, **kw):
    for c in cues:
        c["en"] = "EN " + c["ko"]
    return 0


app.translate = fake_translate
out = run(client, video, "ko")
lines = srt_lines(out["srt"])
assert lines == [(ts(t), f"EN line at {t:.0f}s") for t in (0, 20, 40)], lines
assert seen == [(0, "ko")], seen
print("ok  video upload: audio extracted, Korean translated, srt on the video's clock")

# ---- bad input: clear error, nothing left on disk ---------------------------

junk = work / "notes.txt"
junk.write_text("not a movie")
with junk.open("rb") as f:
    job_id = client.post("/jobs/upload", files={"file": ("notes.txt", f, "text/plain")},
                         data={"language": "en"}).json()["id"]
for _ in range(100):
    j = client.get(f"/jobs/{job_id}").json()
    if j["stage"] == "error":
        break
    time.sleep(0.1)
assert j["stage"] == "error" and "ffmpeg" in j["error"], j
r = client.post("/jobs/upload", files={"file": ("a.mp3", b"x", "audio/mpeg")}, data={"language": "fr"})
assert r.status_code == 400, r.status_code
time.sleep(0.3)
leftover = set(glob.glob(os.path.join(tempfile.gettempdir(), "ksubs-file-*"))) - before
assert not leftover, f"work dirs not cleaned up: {leftover}"
print("ok  non-media file fails cleanly, bad language rejected, temp files removed")

app.translate = real_translate
print("\nall passed")
