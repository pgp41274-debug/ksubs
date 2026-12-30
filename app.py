# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "python-multipart", "uvicorn", "faster-whisper", "yt-dlp[default]>=2026.11.23", "imageio-ffmpeg", "deno"]
# ///
"""Korean YouTube -> bilingual subtitles, watched in place. All local, no paid API."""
from __future__ import annotations

import html
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import threading
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

# Windows consoles default to cp1252, which raises on Korean titles and cue text
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

HERE = Path(__file__).parent
MODEL = os.environ.get("KSUBS_MODEL", "large-v3-turbo")
# set when deployed (Render etc): skip local Whisper (too heavy for a free 512MB
# host) and gate every request behind a shared password so a public URL can't
# spend someone else's Groq key
HOSTED = bool(os.environ.get("KSUBS_PASSWORD"))
KSUBS_PASSWORD = os.environ.get("KSUBS_PASSWORD", "")
DEVICE = os.environ.get("KSUBS_DEVICE", "cpu")  # set KSUBS_DEVICE=cuda to try the MX450
BATCH = 40
WORKERS = 4  # parallel claude calls; translation is the bottleneck once captions are free
# Groq's free chat models meter OUTPUT tokens per minute (qwen3.8-27b: 1000).
# Dec 30: 4 parallel 40-line batches spent the whole minute at once, quick
# retries all failed, and 330 of 610 lines stayed Korean. So on Groq: smaller
# batches, one at a time, a reply cap under the limit, and real waits on 429.
GROQ_BATCH = 20       # ~500 output tokens - a 40-line batch was ~1000 and got "Request too large"
GROQ_WORKERS = 1      # the per-minute budget is shared; parallel calls just collide
GROQ_MAX_TOKENS = 900  # sent as max_tokens, so Groq never judges a request over the limit
RATE_WAIT_BUDGET = 900  # seconds one batch may spend waiting out rate limits

# Groq runs the same Whisper weights on LPU hardware at ~220x realtime, free tier,
# no card: 28,800 audio-seconds/day. Key: https://console.groq.com/keys
def _user_env(name: str) -> str:
    """Windows only. A shell opened before `setx` ran keeps the old environment
    forever, so fall back to the persistent user value in the registry."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return str(winreg.QueryValueEx(k, name)[0])
    except Exception:
        return ""


# comma-separate several keys to fail over between orgs you actually hold:
#   setx GROQ_API_KEY "gsk_personal,gsk_work"
_raw_keys = os.environ.get("GROQ_API_KEY") or _user_env("GROQ_API_KEY")
KEY_SOURCE = "environment" if os.environ.get("GROQ_API_KEY") else "saved user setting"
GROQ_KEYS = [k.strip() for k in _raw_keys.split(",") if k.strip()]
GROQ_KEY = GROQ_KEYS[0] if GROQ_KEYS else ""
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = os.environ.get("KSUBS_GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_CHAT_MODEL = os.environ.get("KSUBS_CHAT_MODEL", "qwen/qwen3.8-27b")
GROQ_MAX_MB = 25
# claude gives better Korean slang but needs `claude` + /login; groq needs only the key
TRANSLATOR = os.environ.get("KSUBS_TRANSLATOR", "groq" if GROQ_KEY else "claude")
# warnings stay ON: "Requested format is not available" is only explained by
# the warnings before it (unsolved JS challenge, missing PO token, bad cookie line)
YDL = {"quiet": True, "no_warnings": False, "noprogress": True,
       "js_runtimes": {"deno": {}, "node": {}}}  # node is installed; without it YT extraction degrades

# YouTube blocks cloud hosts' IPs outright (Nov 26: Render Oregon AND Singapore
# got 403 on every player request, with and without cookies). Routing only the
# YouTube traffic through a proxy gets a different IP; Groq calls go direct.
#   KSUBS_PROXY=http://user:pass@host1:port,http://user:pass@host2:port,...
# Several proxies fail over like cookie sets: a blocked or dead one is skipped
# and whichever last worked is tried first. (Webshare's free plan: 10 proxies
# sharing one 1 GB/month allowance - more proxies, not more data.)
PROXIES = [p.strip() for p in os.environ.get("KSUBS_PROXY", "").split(",") if p.strip()]
PROXY_TRIES = 3  # per job step: each dead proxy costs ~20-30s of 403 retries
_proxy_idx = 0  # sticky: the proxy that last got through
# free proxies meter bandwidth (Webshare: 1 GB/month), so through a proxy take
# the smallest audio-only stream that's still fine for speech: ~50 kbps opus is
# a third of "bestaudio", and Whisper downsamples to 16 kHz mono regardless
AUDIO_FORMAT_PROXIED = "bestaudio[abr<=?70]/worstaudio/bestaudio/best"


def proxy_opts(proxy: str | None) -> dict:
    return {"proxy": proxy} if proxy else {}


def current_proxy() -> str | None:
    return PROXIES[_proxy_idx % len(PROXIES)] if PROXIES else None


def _is_proxy_error(e: Exception) -> bool:
    msg = str(e)
    return any(k in msg for k in ("Unable to connect to proxy", "ProxyError",
                                  "Tunnel connection failed", "407"))


def with_proxies(fn, log=print):
    """Call fn(proxy) with up to PROXY_TRIES proxies, starting from the one that
    last worked, until YouTube lets one through. fn(None) if none configured.
    If every try fails, the next job starts past them instead of on the same
    dead ones."""
    global _proxy_idx
    if not PROXIES:
        return fn(None)
    tries = min(len(PROXIES), PROXY_TRIES)
    last: Exception | None = None
    for attempt in range(tries):
        i = (_proxy_idx + attempt) % len(PROXIES)
        try:
            result = fn(PROXIES[i])
            if attempt:
                log(f"  proxy {i + 1}/{len(PROXIES)} ({proxy_label(PROXIES[i])}) worked")
            _proxy_idx = i
            return result
        except Exception as e:
            if not (_is_bot_check(e) or _is_proxy_error(e)):
                raise
            last = e
            log(f"  proxy {i + 1}/{len(PROXIES)} ({proxy_label(PROXIES[i])}) failed: "
                f"{'cannot connect' if _is_proxy_error(e) else 'blocked by YouTube'}")
    _proxy_idx = (_proxy_idx + tries) % len(PROXIES)
    raise last


def proxy_label(url: str) -> str:
    """host:port only - never put the proxy's username/password in a log line."""
    p = urllib.parse.urlsplit(url)
    return f"{p.hostname}:{p.port}" if p.hostname else "proxy"


def youtube_urlopen(url: str, timeout: int = 60):
    """urlopen for YouTube URLs (caption tracks) - through the proxy that last
    got through, since that's the IP the caption URLs were issued to."""
    proxy = current_proxy()
    if not proxy:
        return urllib.request.urlopen(url, timeout=timeout)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return opener.open(url, timeout=timeout)

# YouTube's bot-check on datacenter IPs is intermittent, not a clean pass/fail
# per account - the same cookies can succeed right after failing. Multiple
# throwaway accounts don't guarantee a fix (the shared server IP is still one
# factor), but give more chances per job. Separate cookie sets in YTDLP_COOKIES
# with this marker line (won't collide with real cookies.txt content):
COOKIE_SEP = "-----KSUBS-COOKIE-SEPARATOR-----"

_cookie_files: list[str] | None = None
_cookie_idx = 0  # sticky: keep using whichever set last worked


def fix_cookie_tabs(text: str) -> str:
    """cookies.txt needs TAB-separated fields. Pasting it into a web form (the
    Render dashboard) turns tabs into spaces, and yt-dlp then skips every line
    ("invalid length 1") - silently running with no cookies at all. Rebuild the
    tabs: each entry has exactly 7 fields and cookie values contain no spaces."""
    out = []
    for line in text.splitlines():
        entry = line.strip()
        is_entry = entry and (not entry.startswith("#") or entry.startswith("#HttpOnly_"))
        if is_entry and "\t" not in entry:
            fields = entry.split(None, 6)
            if len(fields) == 7:
                line = "\t".join(fields)
        out.append(line)
    return "\n".join(out) + "\n"


def _load_cookie_files() -> list[str]:
    global _cookie_files
    if _cookie_files is None:
        raw = os.environ.get("YTDLP_COOKIES", "")
        blocks = [b.strip() for b in raw.split(COOKIE_SEP) if b.strip()]
        _cookie_files = []
        for i, block in enumerate(blocks):
            f = Path(tempfile.gettempdir()) / f"ksubs_cookies_{i}.txt"
            f.write_text(fix_cookie_tabs(block), encoding="utf-8")
            _cookie_files.append(str(f))
    return _cookie_files


def cookie_opts(path: str | None) -> dict:
    """Build yt-dlp opts for one cookie file (or {} for no cookies)."""
    if not path:
        return {}
    return {
        "cookiefile": path,
        # once cookies are set, YouTube's default (tv_downgraded) client is
        # broken server-side - this pair is yt-dlp's documented workaround
        "extractor_args": {"youtube": {"player_client": ["default", "web_embedded"]}},
        # even with that, most clients now need YouTube's "n" JS challenge
        # solved or every format gets silently dropped ("page needs to be
        # reloaded"). This downloads yt-dlp's own solver script from
        # github.com/yt-dlp/ejs on first use and caches it - it's yt-dlp's own
        # official release, not arbitrary code, but it is a runtime fetch+run.
        "remote_components": {"ejs:github"},
    }


def _is_bot_check(e: Exception) -> bool:
    """YouTube refusing this server, as opposed to the video itself being
    unavailable. Nov 26: the player API answered HTTP 403 to every logged-in
    request, which surfaces as "Requested format is not available"."""
    msg = str(e)
    return ("not a bot" in msg or "Sign in to confirm" in msg
            or "page needs to be reloaded" in msg
            or "Requested format is not available" in msg
            or "HTTP Error 403" in msg
            or "Failed to extract any player response" in msg)


def _label(path: str | None, files: list[str]) -> str:
    return f"cookie set {files.index(path) + 1}/{len(files)}" if path else "no cookies"


def with_cookies(fn, log=print):
    """Call fn(cookie_path) for each cookie set and finally with no cookies at
    all, starting from whichever last worked, until YouTube stops refusing.
    A refused or flagged account makes YouTube reject every logged-in request,
    while an anonymous one from the same IP can still get through - so "no
    cookies" is one more option, not only the default."""
    global _cookie_idx
    files = _load_cookie_files()
    options = files + [None]
    last: Exception | None = None
    for attempt in range(len(options)):
        i = (_cookie_idx + attempt) % len(options)
        try:
            result = fn(options[i])
            if attempt:
                log(f"  {_label(options[i], files)} worked")
            _cookie_idx = i
            return result
        except Exception as e:
            if not _is_bot_check(e):
                raise
            last = e
            if attempt + 1 < len(options):
                nxt = options[(i + 1) % len(options)]
                log(f"  {_label(options[i], files)} refused by YouTube, "
                    f"trying {_label(nxt, files)}")
    raise last


CLAUDE = shutil.which("claude") or "claude"

# ---------------------------------------------------------------- srt


def fmt_ts(t: float) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(cues: list[dict]) -> str:
    """English only - Korean doubles the on-screen height. A cue that failed to
    translate falls back to its Korean so you never get a blank subtitle."""
    blocks = []
    for i, c in enumerate(cues, 1):
        text = c.get("en") or c["ko"]
        blocks.append(f"{i}\n{fmt_ts(c['start'])} --> {fmt_ts(c['end'])}\n{text}")
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------- translation

PROMPT = """You are translating Korean subtitles from a hidden-camera prank video into natural, colloquial English.

Rules:
- Output EXACTLY one line per input line, with the SAME number, in the SAME order.
- Format every line as: N|||English text
- Never merge, split, reorder, add or omit lines. A line that is just laughter or a filler sound still gets its own numbered output line.
- These are friends joking around. Use casual spoken English, not formal prose. Keep the joke intact rather than translating word-for-word.
- Korean drops subjects constantly. Use the surrounding lines to work out who is doing what.
- No commentary, no preamble, no code fences. Only the N|||text lines.

Lines:
{lines}"""

LINE_RE = re.compile(r"^\s*(\d+)\s*\|\|\|\s*(.*)$")


def _claude(prompt: str) -> str:
    p = subprocess.run(
        [CLAUDE, "-p", "--output-format", "text"],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    out = (p.stdout or "").strip()
    if p.returncode != 0 or "Not logged in" in out:
        raise RuntimeError(f"claude failed: {(out or p.stderr or '')[:200]}")
    return out


# quota, auth and overload errors are worth trying the next key for; a 400 is
# our own bad request and retrying it anywhere is pointless
GROQ_FAILOVER = {401, 403, 429, 500, 502, 503, 504}
_key_idx = 0  # stick to whichever key last worked, so an exhausted one isn't retried


def _http_send(url: str, data: bytes, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def groq_request(url: str, data: bytes, content_type: str, timeout: int = 180,
                 send=_http_send, log=print, keys: list[str] | None = None) -> dict:
    """keys=None: every key, starting from the one that last worked, failing
    over on quota errors. keys=[k]: that key only (a translation worker that
    owns it), so a rate limit is waited out there instead of spilling onto a
    key another worker is busy with."""
    global _key_idx
    pool = keys or GROQ_KEYS
    if not pool:
        raise RuntimeError("no GROQ_API_KEY set")
    start = 0 if keys else _key_idx
    last = "no attempt made"
    for attempt in range(len(pool)):
        i = (start + attempt) % len(pool)
        headers = {"Authorization": f"Bearer {pool[i]}",
                   "Content-Type": content_type,
                   "User-Agent": "ksubs/1.0"}
        try:
            out = send(url, data, headers, timeout)
            if not keys:
                _key_idx = i  # stick here for next time
            return out
        except urllib.error.HTTPError as e:
            # the "Please try again in 38.2s" hint sits ~250 chars into Groq's
            # message - keep enough of it for the caller to wait the right time
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:600]}"
            retry = (e.headers or {}).get("retry-after") if hasattr(e, "headers") else None
            if retry:
                last += f" retry-after={retry}"
            if e.code not in GROQ_FAILOVER:
                break
            if attempt + 1 < len(pool):
                log(f"  key {i + 1} gave {e.code}, trying key {(i + 1) % len(pool) + 1}")
            elif e.code == 429 and not keys:
                time.sleep(8)  # every key is rate-limited: wait out the window
    raise RuntimeError(f"Groq failed on {len(pool)} key(s) - {last}")


def _groq_chat(prompt: str, key: str | None = None) -> str:
    body = json.dumps({
        "model": GROQ_CHAT_MODEL, "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
        # Groq counts a request against the per-minute output budget by its
        # reply cap; uncapped, a big batch is refused outright as too large
        "max_tokens": GROQ_MAX_TOKENS,
    }).encode()
    data = groq_request(GROQ_CHAT_URL, body, "application/json", timeout=180,
                        keys=[key] if key else None)
    return data["choices"][0]["message"]["content"]


def translator():
    return _groq_chat if TRANSLATOR == "groq" else _claude


def _parse(reply: str, want: set[int]) -> dict[int, str]:
    got = {}
    for line in reply.splitlines():
        m = LINE_RE.match(line)
        if m:
            i = int(m.group(1))
            if i in want and m.group(2).strip():
                got[i] = m.group(2).strip()
    return got


RETRY_IN_RE = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)")
RETRY_AFTER_RE = re.compile(r"retry-after=(\d+(?:\.\d+)?)")


def rate_limit_wait(err: str) -> float | None:
    """Seconds to wait before retrying, if err is a rate limit that clears by
    waiting; None if it isn't one (or is a daily cap, which waiting won't fix)."""
    if "429" not in err or "per day" in err or "Request too large" in err:
        return None
    m = RETRY_IN_RE.search(err)
    if m:
        mins, num, unit = m.groups()
        secs = float(num) / (1000 if unit == "ms" else 1) + 60 * int(mins or 0)
    else:
        m = RETRY_AFTER_RE.search(err)
        secs = float(m.group(1)) if m else 20.0  # no hint: a third of the window
    return min(secs + 0.5, 70.0)  # never more than one per-minute window


def translate_batch(batch: list[tuple[int, str]], call=None, log=print,
                    sleep=None, note=None) -> dict[int, str]:
    """Return idx -> English. A missing idx means that cue failed; caller keeps Korean.
    A rate limit is waited out (up to RATE_WAIT_BUDGET) without using up one of
    the 3 attempts; a batch Groq calls too large is split in half."""
    call = call or translator()
    sleep = sleep or time.sleep
    got: dict[int, str] = {}
    remaining = list(batch)
    waited = 0.0
    attempt = 1
    while attempt <= 3:
        body = "\n".join(f"{i}|||{ko}" for i, ko in remaining)
        try:
            got.update(_parse(call(PROMPT.format(lines=body)), {i for i, _ in remaining}))
        except Exception as e:
            err = str(e)
            if "Request too large" in err and len(remaining) > 1:
                half = len(remaining) // 2
                log(f"  batch too large for the rate limit, splitting {len(remaining)} lines")
                for part in (remaining[:half], remaining[half:]):
                    got.update(translate_batch(part, call, log, sleep, note))
                remaining = [(i, ko) for i, ko in remaining if i not in got]
                break
            wait = rate_limit_wait(err)
            if wait is not None and waited + wait <= RATE_WAIT_BUDGET:
                waited += wait
                log(f"  rate-limited, waiting {wait:.0f}s")
                if note:
                    note(f"waiting {wait:.0f}s for Groq's rate limit")
                sleep(wait)
                if note:
                    note("")
                continue  # a rate limit isn't the model failing: same attempt again
            log(f"  attempt {attempt} errored: {e}")
        # only chase the lines still missing - a 1-line retry almost always lands,
        # where resending all 40 just rolls the dice on a different 39
        remaining = [(i, ko) for i, ko in remaining if i not in got]
        if not remaining:
            break
        if attempt < 3:
            log(f"  {len(remaining)}/{len(batch)} line(s) missing, retrying just those")
        attempt += 1
    if remaining:
        log(f"  gave up on {len(remaining)} line(s), keeping Korean")
    return got


def translate(cues: list[dict], job: dict | None = None, call=None, log=print,
              workers=None, sleep=None) -> int:
    """Fill c['en'] in place. Cues are never dropped, merged or reordered, so
    timestamps survive untouched no matter what the model returns."""
    on_groq = TRANSLATOR == "groq"
    # Groq limits are per organization: keys from different orgs are separate
    # per-minute budgets. One worker per key, each sending only through its own
    # key, spends all of them at once - two orgs, twice the speed.
    key_pool = None
    if call is None and on_groq and len(GROQ_KEYS) > 1:
        key_pool = queue.Queue()
        for k in GROQ_KEYS:
            key_pool.put(k)
    call = call or translator()
    size = GROQ_BATCH if on_groq else BATCH
    workers = workers or (len(GROQ_KEYS) if key_pool else
                          GROQ_WORKERS if on_groq else WORKERS)
    batches = [(s, cues[s : s + size]) for s in range(0, len(cues), size)]
    done = 0
    note = (lambda msg: job.update(note=msg)) if job is not None else None

    def run(item):
        start, chunk = item
        lines = [(start + n, c["ko"]) for n, c in enumerate(chunk)]
        if key_pool is None:
            return start, chunk, translate_batch(lines, call, log, sleep, note)
        key = key_pool.get()  # this worker owns the key until the batch is done
        try:
            got = translate_batch(lines, lambda p: _groq_chat(p, key), log, sleep, note)
        finally:
            key_pool.put(key)
        return start, chunk, got

    def apply(start, chunk, got):
        nonlocal done
        for n, c in enumerate(chunk):
            c["en"] = got.get(start + n, "")
        done += len(chunk)
        if job is not None:
            job["percent"] = int(done / len(cues) * 100)
            job["cues"] = cues

    # first batch alone: a broken translator (usually "not logged in") should
    # fail in 30 seconds, not after grinding through every batch
    start, chunk, got = run(batches[0])
    if not got:
        raise RuntimeError(
            "translator returned nothing - check it with:  uv run app.py --check"
            "  (the Korean-only .srt is still downloadable)"
        )
    apply(start, chunk, got)

    # the rest in parallel - batches are independent and merged back by index
    if len(batches) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for start, chunk, got in ex.map(run, batches[1:]):
                apply(start, chunk, got)
    return sum(1 for c in cues if not c["en"])


# ---------------------------------------------------------------- youtube captions

SRV1_RE = re.compile(r'<text start="([\d.]+)" dur="([\d.]+)">(.*?)</text>', re.S)


def _pick_track(track, exts=("srv1", "vtt", "json3")):
    for ext in exts:
        for f in track or ():
            if f.get("ext") == ext and f.get("url"):
                return ext, f["url"]
    return None, None


def parse_srv1(raw: str) -> list[dict]:
    cues = []
    for start, dur, text in SRV1_RE.findall(raw):
        # YouTube double-escapes: "&amp;#39;" -> "&#39;" -> "'", so unescape twice
        t = html.unescape(html.unescape(re.sub(r"<[^>]+>", "", text))).strip()
        if t:
            cues.append({"start": float(start), "end": float(start) + float(dur),
                         "ko": t, "en": ""})
    # auto-captions roll: each line's dur runs past the next line's start, which
    # would make two cues live at once. Clamp every cue to where the next begins.
    for a, b in zip(cues, cues[1:]):
        a["end"] = min(a["end"], b["start"])
    return [c for c in cues if c["end"] > c["start"]]


def merge_cues(cues, max_gap=0.8, max_dur=5.5, max_chars=42) -> list[dict]:
    """YouTube breaks lines mid-sentence. Glue them back into readable cues -
    it also gives the translator whole thoughts instead of fragments."""
    out: list[dict] = []
    for c in cues:
        if out:
            p = out[-1]
            if (c["start"] - p["end"] <= max_gap
                    and c["end"] - p["start"] <= max_dur
                    and len(p["ko"]) + len(c["ko"]) + 1 <= max_chars):
                p["ko"] += " " + c["ko"]
                p["end"] = c["end"]
                continue
        out.append(dict(c))
    return out


def collapse_repeats(cues: list[dict]) -> list[dict]:
    """Whisper loops the same short line over non-speech (screaming, music), and the
    Groq API takes no vad_filter. Collapse consecutive identical text into one cue
    spanning the whole run - one steady subtitle instead of 19 flickering ones."""
    out: list[dict] = []
    for c in cues:
        if out and out[-1]["ko"] == c["ko"]:
            out[-1]["end"] = c["end"]
            continue
        out.append(dict(c))
    return out


def has_audio_or_captions(info: dict) -> bool:
    """False when YouTube's player API refused us and only thumbnails came back."""
    audio = any(f.get("acodec") not in (None, "none") for f in info.get("formats") or ())
    tracks = list(info.get("subtitles") or {}) + list(info.get("automatic_captions") or {})
    return audio or any(t == "ko" or t.startswith("ko-") for t in tracks)


def fetch_captions(info: dict, log=print):
    """Korean subtitles straight from YouTube: seconds instead of minutes.
    Returns (cues, source) or (None, None) if this video has no Korean track."""
    for tracks, label in ((info.get("subtitles") or {}, "creator Korean subtitles"),
                          (info.get("automatic_captions") or {}, "YouTube auto-captions")):
        ext, url = _pick_track(tracks.get("ko"))
        if not url:
            continue
        try:
            raw = youtube_urlopen(url, timeout=60).read().decode("utf-8", "replace")
        except Exception as e:
            log(f"  {label} fetch failed: {e}")
            continue
        cues = parse_srv1(raw) if ext == "srv1" else []
        if cues:
            log(f"  got {len(cues)} segments from {label}")
            return cues, label
    return None, None


# ---------------------------------------------------------------- groq whisper


def _multipart(fields: dict, filename: str, data: bytes):
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.append(
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode()
    )
    out.append(data)
    out.append(f"\r\n--{b}--\r\n".encode())
    return b, b"".join(out)


def transcribe_groq(path: Path, log=print, language: str = "ko") -> list[dict]:
    """Same Whisper weights as a local run, but ~220x realtime on Groq's LPUs."""
    size_mb = path.stat().st_size / 1e6
    if size_mb > GROQ_MAX_MB:
        raise RuntimeError(f"audio is {size_mb:.0f} MB, over Groq's {GROQ_MAX_MB} MB limit")
    boundary, body = _multipart(
        {"model": GROQ_MODEL, "language": language,
         "response_format": "verbose_json", "temperature": "0"},
        path.name, path.read_bytes(),
    )
    # without a User-Agent, Cloudflare in front of Groq replies 403 code 1010
    data = groq_request(GROQ_URL, body, f"multipart/form-data; boundary={boundary}",
                        timeout=600, log=log)
    cues = []
    for s in data.get("segments", []):
        t = (s.get("text") or "").strip()
        if t and s.get("no_speech_prob", 0) <= 0.6:
            cues.append({"start": s["start"], "end": s["end"], "ko": t, "en": ""})
    log(f"  Groq returned {len(cues)} segments from {size_mb:.1f} MB")
    return cues


# ---------------------------------------------------------------- uploaded files

# A movie is far past Groq's 25 MB per request, so it is converted to speech-
# grade audio (16 kHz mono 32 kbps mp3: ~14 MB/hour) and sent in pieces. Each
# piece overlaps its neighbours by FILE_OVERLAP seconds so no word is cut in
# half; a cue is kept only from the piece where it starts inside its own slot.
FILE_CHUNK = 600  # seconds per Groq request (~2.4 MB)
FILE_OVERLAP = 3.0
FILE_LANGUAGES = {"en": "English", "ko": "Korean"}


def plan_chunks(duration: float, chunk: float = FILE_CHUNK,
                overlap: float = FILE_OVERLAP) -> list[dict]:
    """Slots tile [0, duration) exactly; each cut reaches `overlap` past both
    ends of its slot (clamped to the file)."""
    out, t = [], 0.0
    while t < duration:
        slot_end = min(t + chunk, duration)
        cut_start = max(0.0, t - overlap)
        out.append({"keep_start": t, "keep_end": slot_end, "cut_start": cut_start,
                    "cut_len": min(slot_end + overlap, duration) - cut_start})
        t = slot_end
    return out


def place_chunk(segs: list[dict], plan: dict, last: bool) -> list[dict]:
    """Shift a piece's segments onto the movie's clock and keep those that
    start inside the piece's slot (the overlap belongs to the neighbour)."""
    out = []
    for s in segs:
        start, end = s["start"] + plan["cut_start"], s["end"] + plan["cut_start"]
        if plan["keep_start"] <= start and (start < plan["keep_end"] or last):
            out.append(dict(s, start=start, end=end))
    return out


def media_duration(path: Path) -> float:
    """Seconds, read from ffmpeg's own banner - no ffprobe in imageio-ffmpeg."""
    import imageio_ffmpeg

    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       capture_output=True, text=True, errors="replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
    if not m:
        raise RuntimeError("couldn't read this file's length - is it an audio or video file?")
    h, mi, se = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(se)


def _ffmpeg(*args: str):
    import imageio_ffmpeg

    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-y", *args], capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.strip()[-300:]}")


def transcribe_file(src: Path, language: str, job: dict, workdir: Path,
                    transcribe=None, log=print, wait: float = 60) -> list[dict]:
    """Any audio/video file -> cues on its own clock, piece by piece."""
    transcribe = transcribe or transcribe_groq
    job.update(stage="extract", percent=0, message="Extracting the audio")
    audio = workdir / "speech.mp3"
    # -vn drops the video, -sn/-dn subtitles and data tracks; whisper wants
    # 16 kHz mono anyway, and 32 kbps keeps a 2.5 h movie around 36 MB
    _ffmpeg("-i", str(src), "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000",
            "-b:a", "32k", str(audio))
    src.unlink(missing_ok=True)  # a movie can be GBs; the free host's disk is small
    duration = media_duration(audio)
    plans = plan_chunks(duration)
    log(f"  {duration / 60:.1f} min of audio -> {len(plans)} piece(s)")
    cues: list[dict] = []
    for k, plan in enumerate(plans):
        job.update(stage="transcribe_file", percent=int(k / len(plans) * 100),
                   message=f"Transcribing part {k + 1} of {len(plans)}")
        piece = workdir / f"part{k:03d}.mp3"
        _ffmpeg("-ss", f"{plan['cut_start']:.3f}", "-t", f"{plan['cut_len']:.3f}",
                "-i", str(audio), "-c", "copy", str(piece))
        for attempt in range(5):
            try:
                segs = transcribe(piece, log=log, language=language)
                break
            except RuntimeError as e:
                # every key rate-limited (audio-seconds per hour on the free
                # tier): the window frees up within minutes, so wait it out
                if "429" not in str(e) or attempt == 4:
                    raise
                log(f"  part {k + 1}: rate-limited, waiting {wait * (attempt + 1):.0f}s")
                time.sleep(wait * (attempt + 1))
        piece.unlink(missing_ok=True)
        cues.extend(place_chunk(segs, plan, last=k == len(plans) - 1))
        job["cues"] = cues
    return cues


def run_file_job(job_id: str, src: Path, language: str, workdir: Path):
    job = JOBS[job_id]

    def log(msg):
        print(f"[{job_id[:6]}] {msg}", flush=True)

    try:
        log(f"file: {job['title']} ({FILE_LANGUAGES[language]})")
        if not GROQ_KEYS:
            raise RuntimeError("file transcription needs GROQ_API_KEY")
        cues = collapse_repeats(transcribe_file(src, language, job, workdir, log=log))
        job.update(cues=cues, source=f"Groq {GROQ_MODEL}")
        if not cues:
            raise RuntimeError("no speech found in this file")
        log(f"{len(cues)} cues")
        missing = 0
        if language != "en":  # English needs no translation: the srt shows it as heard
            job.update(stage="translate", percent=0, message="Translating")
            missing = translate(cues, job, log=log)
        job.update(stage="done", percent=100, untranslated=missing, message="")
        log(f"done ({missing} cues left untranslated)")
    except Exception as e:
        job.update(stage="error", error=friendly_error(e))
        log(f"FAILED: {e}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------- audio + whisper


def fetch_audio(url: str, outdir: Path, job: dict, cookies: bool = False,
                fmt: str = "wav", log=print):
    import imageio_ffmpeg
    import yt_dlp

    def hook(d):
        if d.get("status") == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate")
            if tot:
                job["percent"] = int(d.get("downloaded_bytes", 0) / tot * 100)

    def attempt(cookie_path, proxy):
        opts = {
            "format": AUDIO_FORMAT_PROXIED if proxy else "bestaudio/best",
            "outtmpl": str(outdir / "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": False,
            "noprogress": True,
            "progress_hooks": [hook],
            # YouTube extraction is degraded without a JS runtime; node is already installed
            "js_runtimes": {"deno": {}, "node": {}},
            # bundled static binary - no system ffmpeg needed, so this also runs on a
            # bare Render container with nothing but Python installed
            "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
            # audio only, never the video; 16 kHz mono is what whisper wants anyway.
            # mp3 32k keeps a 30-min video ~7 MB, well under Groq's 25 MB limit.
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": fmt}],
            "postprocessor_args": {
                "extractaudio": ["-ar", "16000", "-ac", "1"]
                + ([] if fmt == "wav" else ["-b:a", "32k"])
            },
            **cookie_opts(cookie_path),
            **proxy_opts(proxy),
        }
        if cookies:
            opts["cookiesfrombrowser"] = ("chrome",)
        with yt_dlp.YoutubeDL(opts) as y:
            return y.extract_info(url, download=True)

    info = with_proxies(lambda px: with_cookies(lambda c: attempt(c, px), log), log)
    return outdir / f"audio.{fmt}", info.get("title", ""), info.get("id", "")


_model = None


def load_model(log=print):
    global _model
    if HOSTED:
        raise RuntimeError(
            "local Whisper isn't available on this deployment "
            "(Groq and YouTube captions both missed on this video - try another)"
        )
    if _model is None:
        from faster_whisper import WhisperModel

        ct = "int8_float16" if DEVICE == "cuda" else "int8"
        log(f"loading {MODEL} on {DEVICE}/{ct} (first run downloads ~1.6 GB)")
        _model = WhisperModel(MODEL, device=DEVICE, compute_type=ct, cpu_threads=8)
    return _model


def transcribe(wav: Path, job: dict, log=print) -> list[dict]:
    segments, info = load_model(log).transcribe(
        str(wav),
        language="ko",  # pinned: auto-detect drifts to Japanese on noisy Korean
        task="transcribe",  # turbo cannot translate; Claude does that step
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=400),
        condition_on_previous_text=False,  # stops hallucination loops
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
    )
    total = info.duration or 0
    cues: list[dict] = []
    for s in segments:
        text = s.text.strip()
        if not text or s.no_speech_prob > 0.6:
            continue
        cues.append({"start": s.start, "end": s.end, "ko": text, "en": ""})
        job["cues"] = cues
        if total:
            job["percent"] = min(99, int(s.end / total * 100))
    return cues


# ---------------------------------------------------------------- job runner

# Render sets RENDER_SERVICE_ID on every service, so the link in error
# messages points at whichever service (Oregon, Singapore...) is running
RENDER_ENV_URL = ("https://dashboard.render.com/web/"
                  f"{os.environ.get('RENDER_SERVICE_ID', 'srv-da7o937avr4c73bb6qb0')}/env")


def friendly_error(e: Exception) -> str:
    """YouTube cookies on a datacenter IP die every few hours to days (a known,
    widely-reported 2026 limitation, not a bug here) - turn yt-dlp's raw error
    into the actual fix instead of a wall of technical text."""
    msg = str(e)
    if PROXIES and _is_proxy_error(e):
        return (
            "Couldn't connect through the proxies in KSUBS_PROXY - check their "
            "addresses and password, or that the free bandwidth isn't used up: "
            f"{RENDER_ENV_URL}"
        )
    if PROXIES and ("HTTP Error 403" in msg or "HTTP Error 429" in msg
                  or "Requested format is not available" in msg
                  or "Failed to extract any player response" in msg):
        return (
            "YouTube blocked the proxies tried for this job. The next job "
            "automatically tries the next ones in KSUBS_PROXY - just run it "
            f"again. If all of them are blocked, replace them: {RENDER_ENV_URL}"
        )
    if "not a bot" in msg or "Sign in to confirm" in msg:
        return (
            "YouTube's session cookies have expired (normal after a few hours "
            f"on a cloud server) - refresh YTDLP_COOKIES at {RENDER_ENV_URL}"
        )
    if "Requested format is not available" in msg:
        return (
            "YouTube refused this server's requests (HTTP 403 in the Render "
            "log), with every cookie set and without cookies. If the log shows "
            "403s, the Google account behind YTDLP_COOKIES is likely rejected: "
            "export cookies from a different throwaway account: " + RENDER_ENV_URL
        )
    if "page needs to be reloaded" in msg:
        return (
            "YouTube rejected this request (challenge failed) - try again in a "
            f"moment, or refresh YTDLP_COOKIES if it persists: {RENDER_ENV_URL}"
        )
    return msg


# ponytail: in-memory jobs, no persistence - add sqlite only if you want history
JOBS: dict[str, dict] = {}


def run_job(job_id: str, url: str, cookies: bool, force_whisper: bool = False):
    job = JOBS[job_id]

    def log(msg):
        print(f"[{job_id[:6]}] {msg}", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="ksubs-"))
    try:
        import yt_dlp

        log(f"youtube via proxy {_proxy_idx % len(PROXIES) + 1}/{len(PROXIES)} "
            f"({proxy_label(current_proxy())})" if PROXIES else "youtube direct (no KSUBS_PROXY)")

        job.update(stage="captions", percent=0)

        def attempt(cookie_path, proxy):
            # only title, id and caption tracks are read here. Without this, a
            # video whose audio is blocked fails right here and the captions
            # fallback never gets its turn
            opts = dict(YDL, skip_download=True, ignore_no_formats_error=True,
                        **cookie_opts(cookie_path), **proxy_opts(proxy))
            if cookies:
                opts["cookiesfrombrowser"] = ("chrome",)
            with yt_dlp.YoutubeDL(opts) as y:
                info = y.extract_info(url, download=False)
            if not has_audio_or_captions(info):
                # thumbnails only: the player API refused us. Say so, so the
                # next cookie set (or no cookies) gets a turn
                raise RuntimeError("Requested format is not available "
                                   "(YouTube returned no audio and no captions)")
            return info

        info = with_proxies(lambda px: with_cookies(lambda c: attempt(c, px), log), log)
        job.update(title=info.get("title", ""), video_id=info.get("id", ""))
        log(f"video: {info.get('title', '')}")

        cues, source = None, None

        # 1. Groq: real Whisper large-v3-turbo at ~220x realtime, free tier.
        if GROQ_KEY and not force_whisper:
            try:
                job.update(stage="audio", percent=0)
                mp3, _, _ = fetch_audio(url, tmp, job, cookies, fmt="mp3", log=log)
                job.update(stage="groq", percent=0)
                cues = transcribe_groq(mp3, log)
                source = f"Groq {GROQ_MODEL}"
            except Exception as e:
                log(f"Groq failed ({e}) - falling back")
                cues = None

        # 2. YouTube's own Korean captions: seconds, no key needed.
        if not cues and not force_whisper:
            job.update(stage="captions", percent=0)
            cues, source = fetch_captions(info, log)
            if cues:
                cues = merge_cues(cues)

        # 3. Local Whisper: same quality as Groq but ~1x video length on this CPU.
        if not cues and HOSTED:
            raise RuntimeError(
                "no Korean captions on this video, and YouTube gave this server no "
                "audio to transcribe (Requested format is not available)")
        if not cues:
            log("Whisper requested" if force_whisper else "no captions - using local Whisper")
            job.update(stage="audio", percent=0)
            wav, _, _ = fetch_audio(url, tmp, job, cookies, fmt="wav", log=log)
            job.update(stage="transcribe", percent=0)
            cues = transcribe(wav, job, log)
            source = "local Whisper"
        before = len(cues)
        cues = collapse_repeats(cues)
        if len(cues) != before:
            log(f"  collapsed {before - len(cues)} repeated cues (hallucination loops)")
        job["cues"] = cues
        log(f"{len(cues)} cues from {source}")
        job["source"] = source
        if not cues:
            raise RuntimeError("no Korean speech or captions found in this video")

        job.update(stage="translate", percent=0)
        missing = translate(cues, job, log=log)
        job.update(stage="done", percent=100, untranslated=missing)
        log(f"done ({missing} cues left untranslated)")
    except Exception as e:
        job.update(stage="error", error=friendly_error(e))
        log(f"FAILED: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- web

# injected into index.html only when hosted (KSUBS_PASSWORD set). Prompts once,
# caches in this browser's localStorage, and patches fetch() so every POST /jobs
# carries it - index.html itself needs no changes for the hosted case.
INLINE_PASSWORD_SCRIPT = """
<script>
(function () {
  const KEY = 'ksubs_pw';
  const realFetch = window.fetch;
  window.fetch = function (url, opts) {
    if (typeof url === 'string' && url.startsWith('/jobs') && (!opts || !opts.method || opts.method === 'POST')) {
      let pw = localStorage.getItem(KEY);
      if (!pw) { pw = prompt('Password:') || ''; localStorage.setItem(KEY, pw); }
      opts = opts || {};
      opts.headers = Object.assign({}, opts.headers, {'X-Ksubs-Password': pw});
      return realFetch(url, opts).then(r => {
        if (r.status === 401) { localStorage.removeItem(KEY); alert('Wrong password - try again.'); }
        return r;
      });
    }
    return realFetch(url, opts);
  };
})();
</script>
"""

app = FastAPI()


def require_password(request: Request):
    if HOSTED and request.headers.get("x-ksubs-password") != KSUBS_PASSWORD:
        raise HTTPException(401, "wrong or missing password")


@app.get("/")
def index():
    page = (HERE / "index.html").read_text(encoding="utf-8")
    if HOSTED:
        page = page.replace("</main>", INLINE_PASSWORD_SCRIPT + "</main>")
    return HTMLResponse(page)


@app.post("/jobs")
def create_job(body: dict, _=Depends(require_password)):
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {
        "stage": "captions",
        "percent": 0,
        "cues": [],
        "title": "",
        "video_id": "",
        "source": "",
        "error": "",
        "untranslated": 0,
    }
    threading.Thread(
        target=run_job,
        args=(job_id, body["url"], bool(body.get("cookies")), bool(body.get("whisper"))),
        daemon=True,
    ).start()
    return {"id": job_id}


@app.post("/jobs/upload")
def create_file_job(file: UploadFile = File(...), language: str = Form("en"),
                    _=Depends(require_password)):
    """A movie or audio file -> subtitles. Under /jobs so the hosted password
    gate covers it. Sync def: FastAPI runs it in a worker thread, so streaming
    a big upload to disk doesn't block other requests."""
    if language not in FILE_LANGUAGES:
        raise HTTPException(400, f"language must be one of {sorted(FILE_LANGUAGES)}")
    job_id = uuid.uuid4().hex
    workdir = Path(tempfile.mkdtemp(prefix="ksubs-file-"))
    src = workdir / ("input" + Path(file.filename or "").suffix.lower()[:8])
    with src.open("wb") as f:
        shutil.copyfileobj(file.file, f, 1 << 20)
    JOBS[job_id] = {
        "stage": "extract", "percent": 0, "message": "Starting", "cues": [],
        "title": Path(file.filename or "subtitles").stem, "video_id": "",
        "source": "", "error": "", "untranslated": 0, "kind": "file",
    }
    threading.Thread(target=run_file_job, args=(job_id, src, language, workdir),
                     daemon=True).start()
    return {"id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    return JOBS.get(job_id, {"stage": "error", "error": "unknown job"})


@app.get("/jobs/{job_id}/srt")
def get_srt(job_id: str):
    job = JOBS.get(job_id, {})
    title = (job.get("title") or job_id)[:80]
    # HTTP headers are latin-1 only, so a Korean title needs an ASCII fallback
    # plus the real name in RFC 5987 form
    ascii_name = re.sub(r"[^A-Za-z0-9._ -]", "_", title).strip("_ ") or "subtitles"
    utf8_name = urllib.parse.quote(f"{title}.srt")
    return PlainTextResponse(
        build_srt(job.get("cues", [])),
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_name}.srt"; '
                f"filename*=UTF-8''{utf8_name}"
            )
        },
        media_type="application/x-subrip",
    )


def check():
    """uv run app.py --check - verify the pipeline before burning a whole video."""
    if GROQ_KEY:
        n = len(GROQ_KEYS)
        print(f"transcribe : Groq {GROQ_MODEL}  (~200x realtime)")
        print(f"keys       : {n} key{'s' if n > 1 else ''}"
              + (" - fails over automatically" if n > 1 else ""))
    else:
        print("transcribe : GROQ_API_KEY not set - falling back to YouTube captions.")
        print("             Free key, no card: https://console.groq.com/keys")
        print("             PowerShell, persists across windows:")
        print('               setx GROQ_API_KEY "gsk_..."   (then open a NEW window)')
    if TRANSLATOR == "groq":
        print(f"translate  : Groq {GROQ_CHAT_MODEL}")
    else:
        print(f"translate  : claude cli {CLAUDE}")
        print("             not logged in? run  claude  then type  /login  inside it")
    try:
        got = translate_batch([(1, "야 이거 진짜 대박이다"), (2, "차라리 그냥 집에 가자")])
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    if len(got) == 2:
        for k, v in sorted(got.items()):
            print(f"OK  {k}: {v}")
        return 0
    print(f"FAIL: got {len(got)}/2 lines back")
    return 1


if __name__ == "__main__":
    if "--check" in sys.argv:
        raise SystemExit(check())
    import uvicorn

    if GROQ_KEYS:
        n = len(GROQ_KEYS)
        print(f"transcribe : Groq {GROQ_MODEL} - {n} key{'s' if n > 1 else ''}"
              f" from {KEY_SOURCE}")
        print(f"translate  : Groq {GROQ_CHAT_MODEL}")
    else:
        print("transcribe : NO GROQ KEY - will use YouTube auto-captions (lower quality)")
        print('             fix: setx GROQ_API_KEY "gsk_..."   then restart this')
        print(f"translate  : {TRANSLATOR}")
    if PROXIES:
        print(f"youtube    : via {len(PROXIES)} prox{'ies' if len(PROXIES) > 1 else 'y'}, "
              f"first {proxy_label(PROXIES[0])}")
    print("open http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
