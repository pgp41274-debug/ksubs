# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "python-multipart"]
# ///
"""Subtitle sync integrity. Run: uv run test_srt.py

The one thing that must never break: a bad translation reply must not shift
subtitles onto the wrong timestamps. Everything else is cosmetic.
"""
import app


def ids_in(prompt):
    """Pull the cue numbers back out of a prompt, ignoring the instructions."""
    out = []
    for line in prompt.splitlines():
        if "|||" in line:
            head = line.split("|||")[0].strip()
            if head.isdigit():
                out.append(int(head))
    return out


def make_cues(n):
    return [
        {"start": i * 2.0, "end": i * 2.0 + 1.5, "ko": f"한국어{i}", "en": ""}
        for i in range(n)
    ]


# ---- timestamps ----------------------------------------------------------

assert app.fmt_ts(0) == "00:00:00,000"
assert app.fmt_ts(3722.5) == "01:02:02,500"
assert app.fmt_ts(59.999) == "00:00:59,999"
assert app.fmt_ts(-1) == "00:00:00,000"
print("ok  timestamps")

# ---- bilingual layout ----------------------------------------------------

srt = app.build_srt([{"start": 842.12, "end": 844.88, "ko": "야 대박", "en": "Dude, insane"}])
assert srt == "1\n00:14:02,120 --> 00:14:04,880\nDude, insane\n", repr(srt)
assert "야 대박" not in srt, "Korean must not appear when a translation exists"

# an untranslated cue falls back to Korean rather than emitting a blank subtitle
solo = app.build_srt([{"start": 0, "end": 1, "ko": "야", "en": ""}])
assert solo == "1\n00:00:00,000 --> 00:00:01,000\n야\n", repr(solo)
print("ok  english-only srt, korean fallback when untranslated")

# ---- parsing a messy reply ----------------------------------------------

reply = "Sure, here you go:\n```\n0|||Hello\n1|||Bye\n```\n99|||not asked for"
got = app._parse(reply, {0, 1})
assert got == {0: "Hello", 1: "Bye"}, got
print("ok  parse ignores preamble, fences and unasked ids")

# ---- THE CHECK: a dropped line must not desync the rest ------------------

cues = make_cues(40)
before = [(c["start"], c["end"]) for c in cues]
calls = []


def drops_one(prompt):
    ids = ids_in(prompt)
    calls.append(len(ids))
    return "\n".join(f"{i}|||EN{i}" for i in ids[:-1])  # loses the last cue, every time


missing = app.translate(cues, call=drops_one, log=lambda *a: None)

assert len(cues) == 40, f"cue count changed: {len(cues)}"
assert [(c["start"], c["end"]) for c in cues] == before, "timestamps moved"
assert missing == 1, missing
assert cues[39]["en"] == "", "dropped cue should have no English"
assert cues[38]["en"] == "EN38", "surviving cues must keep their own translation"
assert all(c["en"] == f"EN{i}" for i, c in enumerate(cues[:39])), "translations shifted"
assert calls == [40, 1, 1], f"retries must resend ONLY the missing line, sent {calls}"
assert app.build_srt(cues).count(" --> ") == 40
print("ok  dropped line falls back to Korean, nothing shifts")

# ---- a flaky first attempt recovers on retry -----------------------------

cues = make_cues(5)
state = {"n": 0}


def flaky(prompt):
    state["n"] += 1
    if state["n"] == 1:
        return "sorry, I could not do that"
    return "\n".join(f"{i}|||EN{i}" for i in ids_in(prompt))


assert app.translate(cues, call=flaky, log=lambda *a: None) == 0
assert [c["en"] for c in cues] == [f"EN{i}" for i in range(5)]
print("ok  retry recovers a failed batch")

# ---- a dead translator fails fast instead of grinding every batch --------

cues = make_cues(3)
before = [(c["start"], c["end"]) for c in cues]


def always_raises(prompt):
    raise RuntimeError("claude failed: Not logged in")


try:
    app.translate(cues, call=always_raises, log=lambda *a: None)
    raise AssertionError("a dead translator should raise on the first batch")
except RuntimeError as e:
    assert "--check" in str(e), e
assert [(c["start"], c["end"]) for c in cues] == before, "timestamps moved"
assert app.build_srt(cues).count(" --> ") == 3, "Korean-only srt must still build"
print("ok  dead translator fails fast, Korean transcript survives")

# ---- but a LATER batch failing only degrades that batch ------------------

cues = make_cues(app.BATCH + 5)
state = {"n": 0}


def dies_after_first_batch(prompt):
    state["n"] += 1
    if state["n"] >= 2:  # first batch (1 call) ok, then every later call fails
        raise RuntimeError("transient")
    return "\n".join(f"{i}|||EN{i}" for i in ids_in(prompt))


missing = app.translate(cues, call=dies_after_first_batch, log=lambda *a: None)
assert missing == 5, missing
assert all(c["en"] == f"EN{i}" for i, c in enumerate(cues[: app.BATCH])), "batch 1 lost"
assert all(c["en"] == "" for c in cues[app.BATCH :]), "batch 2 should be empty"
assert app.build_srt(cues).count(" --> ") == app.BATCH + 5
print("ok  a later batch failing degrades only itself")

# ---- batching boundary ---------------------------------------------------

cues = make_cues(app.BATCH * 2 + 7)
sizes = []


def perfect(prompt):
    ids = ids_in(prompt)
    sizes.append(len(ids))
    return "\n".join(f"{i}|||EN{i}" for i in ids)


assert app.translate(cues, call=perfect, log=lambda *a: None) == 0
assert sorted(sizes) == [7, app.BATCH, app.BATCH], sizes  # parallel: order not fixed
assert all(c["en"] == f"EN{i}" for i, c in enumerate(cues)), "indices wrong across batches"
print("ok  batching keeps global indices (parallel)")

# ---- youtube caption parsing --------------------------------------------

srv1 = (
    '<?xml version="1.0" encoding="utf-8"?><transcript>'
    '<text start="0.0" dur="1.7">내가 어제 배우는 여자 동생들</text>'
    '<text start="1.7" dur="1.1">많았다고 했잖아</text>'
    '<text start="12.8" dur="2.0">근데 반면에 나는 &amp;quot;막&amp;quot; 우악스럽고</text>'
    "</transcript>"
)
parsed = app.parse_srv1(srv1)
assert len(parsed) == 3, parsed
assert parsed[0]["start"] == 0.0 and round(parsed[0]["end"], 2) == 1.7
assert "&" not in parsed[2]["ko"], parsed[2]["ko"]  # entities decoded
print("ok  srv1 captions parse with entities decoded")

# real auto-captions roll: dur runs past the next line's start, so two cues
# would be live at once and the player would show the wrong one
rolling = app.parse_srv1(
    '<text start="0.0" dur="4.6">가</text>'
    '<text start="2.8" dur="5.0">나</text>'
    '<text start="6.5" dur="5.2">다</text>'
)
assert [round(c["end"], 1) for c in rolling] == [2.8, 6.5, 11.7], rolling
assert all(a["end"] <= b["start"] for a, b in zip(rolling, rolling[1:])), "still overlapping"
print("ok  rolling caption overlap clamped")

# ---- merging youtube's mid-sentence breaks -------------------------------

merged = app.merge_cues(parsed)
assert len(merged) == 2, [c["ko"] for c in merged]
assert merged[0]["ko"] == "내가 어제 배우는 여자 동생들 많았다고 했잖아"
assert merged[0]["start"] == 0.0 and round(merged[0]["end"], 2) == 2.8, merged[0]
assert merged[1]["start"] == 12.8, "a 10s gap must not be merged"
print("ok  choppy caption lines merge back into sentences")

# merging must never invent, lose or reorder time
long_run = [{"start": i * 0.5, "end": i * 0.5 + 0.5, "ko": "가", "en": ""} for i in range(50)]
m = app.merge_cues(long_run)
assert m[0]["start"] == 0.0
assert m[-1]["end"] == long_run[-1]["end"], "merge lost the tail"
assert all(m[i]["end"] <= m[i + 1]["start"] for i in range(len(m) - 1)), "merged cues overlap"
assert all(c["end"] - c["start"] <= 5.5 + 1e-9 for c in m), "merged cue too long to read"
print("ok  merging preserves span, order and readable length")

# ---- hallucination loops collapse into one steady cue --------------------

loop = [{"start": float(i), "end": float(i + 1), "ko": "아!", "en": ""} for i in range(19)]
loop = [{"start": -1.0, "end": 0.0, "ko": "시작", "en": ""}] + loop
loop.append({"start": 19.0, "end": 20.0, "ko": "끝", "en": ""})
col = app.collapse_repeats(loop)
assert len(col) == 3, [c["ko"] for c in col]
assert col[1]["ko"] == "아!" and col[1]["start"] == 0.0 and col[1]["end"] == 19.0, col[1]
assert col[0]["ko"] == "시작" and col[2]["ko"] == "끝", "surrounding cues must survive"
# a repeat that is NOT consecutive must be left alone
sep = app.collapse_repeats([
    {"start": 0, "end": 1, "ko": "네", "en": ""},
    {"start": 5, "end": 6, "ko": "아니", "en": ""},
    {"start": 9, "end": 10, "ko": "네", "en": ""},
])
assert len(sep) == 3, "non-consecutive repeats are real speech, keep them"
print("ok  hallucination loops collapse, real repeats survive")

# ---- multi-key failover --------------------------------------------------

import io
import urllib.error


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b'{"error":"x"}'))


app.GROQ_KEYS = ["KEY_A", "KEY_B"]
app._key_idx = 0
seen = []


def send_a_exhausted(url, data, headers, timeout):
    key = headers["Authorization"].split()[-1]
    seen.append(key)
    if key == "KEY_A":
        raise http_error(429)
    return {"ok": True}


assert app.groq_request("u", b"", "application/json", send=send_a_exhausted,
                        log=lambda *a: None) == {"ok": True}
assert seen == ["KEY_A", "KEY_B"], seen
# it must now stick to B rather than burning a request on the exhausted A
seen.clear()
app.groq_request("u", b"", "application/json", send=send_a_exhausted, log=lambda *a: None)
assert seen == ["KEY_B"], f"should stick to the working key, tried {seen}"
print("ok  exhausted key fails over and the working key sticks")

# a 400 is our own bad request - do not burn the other key on it
app._key_idx = 0
tried = []


def always_400(url, data, headers, timeout):
    tried.append(headers["Authorization"])
    raise http_error(400)


try:
    app.groq_request("u", b"", "application/json", send=always_400, log=lambda *a: None)
    raise AssertionError("should have raised")
except RuntimeError as e:
    assert "400" in str(e), e
assert len(tried) == 1, f"a 400 must not rotate keys, tried {len(tried)}"
print("ok  non-quota errors do not waste the backup key")

# ---- friendly_error rewrites known YouTube failures -----------------------

# exact strings pulled from real Render logs, not paraphrased
bot_check = Exception(
    "ERROR: [youtube] xj1NBNnlk4o: Sign in to confirm you’re not a bot. "
    "Use --cookies-from-browser or --cookies for the authentication."
)
msg = app.friendly_error(bot_check)
assert "YTDLP_COOKIES" in msg and "dashboard.render.com" in msg, msg
assert "Sign in to confirm" not in msg, "raw yt-dlp text should be replaced, not appended"

reload_err = Exception("ERROR: [youtube] xj1NBNnlk4o: The page needs to be reloaded.")
msg = app.friendly_error(reload_err)
assert "YTDLP_COOKIES" in msg, msg

# an unrelated error must pass through untouched - this isn't a catch-all
other = Exception("ERROR: [youtube] xj1NBNnlk4o: Video unavailable")
assert app.friendly_error(other) == str(other)
print("ok  friendly_error rewrites known YouTube failures, leaves others alone")

# ---- multi-cookie-set failover -------------------------------------------

app._cookie_files = ["/set0.txt", "/set1.txt"]
app._cookie_idx = 0
seen = []


def bot_checks_set0(path):
    seen.append(path)
    if path == "/set0.txt":
        raise Exception("Sign in to confirm you’re not a bot.")
    return "ok via " + path


assert app.with_cookies(bot_checks_set0, log=lambda *a: None) == "ok via /set1.txt"
assert seen == ["/set0.txt", "/set1.txt"], seen
# must now stick to set1 rather than re-trying the bot-checked set0 first
seen.clear()
app.with_cookies(bot_checks_set0, log=lambda *a: None)
assert seen == ["/set1.txt"], f"should stick to the working set, tried {seen}"
print("ok  bot-checked cookie set fails over, working set sticks")

# an unrelated failure (e.g. "Video unavailable") must not burn every cookie set
app._cookie_idx = 0
tried = []


def unrelated_failure(path):
    tried.append(path)
    raise Exception("ERROR: [youtube] xj1NBNnlk4o: Video unavailable")


try:
    app.with_cookies(unrelated_failure, log=lambda *a: None)
    raise AssertionError("should have raised")
except Exception as e:
    assert "Video unavailable" in str(e), e
assert len(tried) == 1, f"a non-bot-check error must not rotate cookie sets, tried {tried}"
print("ok  non-bot-check errors do not waste the backup cookie set")

# no cookies configured at all -> fn(None) once, untouched
app._cookie_files = []
app._cookie_idx = 0
assert app.with_cookies(lambda p: p) is None
print("ok  no cookies configured -> single call with None")

# every cookie set refused (Nov 26: HTTP 403 on all logged-in requests):
# try once with no cookies, and stick to that while it keeps working
app._cookie_files = ["/set0.txt", "/set1.txt"]
app._cookie_idx = 0
seen = []


def cookies_refused(path):
    seen.append(path)
    if path:
        raise Exception("ERROR: [youtube] x: Requested format is not available.")
    return "anonymous ok"


assert app.with_cookies(cookies_refused, log=lambda *a: None) == "anonymous ok"
assert seen == ["/set0.txt", "/set1.txt", None], seen
seen.clear()
app.with_cookies(cookies_refused, log=lambda *a: None)
assert seen == [None], f"should stick to no-cookies once it works, tried {seen}"
print("ok  refused cookie sets fall back to no cookies, and that sticks")

# a thumbnails-only reply is a refusal; captions alone are enough to go on
assert not app.has_audio_or_captions({"formats": [{"acodec": "none", "ext": "mhtml"}]})
assert app.has_audio_or_captions({"formats": [], "automatic_captions": {"ko": []}})
assert app.has_audio_or_captions({"formats": [{"acodec": "opus"}]})
print("ok  thumbnails-only reply detected as a refusal")

# ---- cookies pasted through a web form lose their tabs --------------------

spaced = (
    "# Netscape HTTP Cookie File\n"
    ".youtube.com  TRUE  /  TRUE  0  YSC  tRZTEI7xYvI\n"
    "#HttpOnly_.youtube.com TRUE / TRUE 1810658056 __Secure-YNID Cu0BCAUSnwEB\n"
)
fixed = app.fix_cookie_tabs(spaced).splitlines()
assert fixed[0] == "# Netscape HTTP Cookie File", "comments must be left alone"
assert fixed[1].split("\t") == [".youtube.com", "TRUE", "/", "TRUE", "0", "YSC", "tRZTEI7xYvI"], fixed[1]
assert fixed[2].split("\t")[0] == "#HttpOnly_.youtube.com", "HttpOnly entries are cookies, not comments"
good = ".youtube.com\tTRUE\t/\tTRUE\t0\tYSC\tabc"
assert app.fix_cookie_tabs(good).strip() == good, "an already-correct file must not change"
print("ok  cookie lines with spaces get their tabs back")

msg = app.friendly_error(Exception("ERROR: [youtube] IU4gpmCAZhc: Requested format is not available."))
assert "403" in msg and "throwaway account" in msg, msg
print("ok  format error explained, points at the log")

# ---- proxies: only YouTube traffic, fail over, credentials never logged ---

assert app.proxy_opts(None) == {}, "no proxy -> yt-dlp opts untouched"
assert app.proxy_opts("http://u:p@h:1") == {"proxy": "http://u:p@h:1"}
label = app.proxy_label("http://user1:s3cret@p.webshare.io:80")
assert label == "p.webshare.io:80" and "s3cret" not in label and "user1" not in label, label

quiet = lambda *a: None
P = [f"http://u:pw@p{i}.webshare.io:80" for i in range(5)]
app.PROXIES, app._proxy_idx = list(P), 0
tried = []


def blocked_until_p2(proxy):
    tried.append(proxy)
    if proxy in (P[0], P[1]):
        raise Exception("ERROR: [youtube] x: Failed to extract any player response")
    return "ok via " + proxy


assert app.with_proxies(blocked_until_p2, log=quiet) == "ok via " + P[2]
assert tried == P[:3], tried
tried.clear()
app.with_proxies(blocked_until_p2, log=quiet)
assert tried == [P[2]], f"should stick to the proxy that worked, tried {tried}"
print("ok  blocked proxies fail over, the working one sticks")

# a proxy that can't even connect also fails over
app._proxy_idx = 0
tried.clear()


def p0_dead(proxy):
    tried.append(proxy)
    if proxy == P[0]:
        raise Exception("Unable to connect to proxy: 407 Proxy Authentication Required")
    return "ok"


assert app.with_proxies(p0_dead, log=quiet) == "ok" and tried == P[:2], tried
print("ok  unreachable proxy fails over")

# at most PROXY_TRIES per job; the next job starts on fresh proxies
app._proxy_idx = 0
tried.clear()


def all_blocked(proxy):
    tried.append(proxy)
    raise Exception("ERROR: [youtube] x: Unable to download API page: HTTP Error 403: Forbidden")


try:
    app.with_proxies(all_blocked, log=quiet)
    raise AssertionError("should raise when every tried proxy is blocked")
except Exception as e:
    assert "403" in str(e), e
assert tried == P[: app.PROXY_TRIES], f"must cap tries per job, tried {len(tried)}"
tried.clear()
try:
    app.with_proxies(all_blocked, log=quiet)
except Exception:
    pass
assert tried[0] == P[app.PROXY_TRIES], f"next job should start on untried proxies, got {tried[0]}"
print("ok  tries capped per job, next job moves on to untried proxies")

# a real video problem must not burn through proxies
app._proxy_idx = 0
tried.clear()
try:
    app.with_proxies(lambda px: tried.append(px) or (_ for _ in ()).throw(
        Exception("ERROR: [youtube] x: Video unavailable")), log=quiet)
except Exception as e:
    assert "Video unavailable" in str(e)
assert len(tried) == 1, tried
print("ok  'video unavailable' does not rotate proxies")

# through proxies, errors point at proxies instead of blaming cookies
msg = app.friendly_error(Exception("Unable to connect to proxy ... 407 Proxy Authentication Required"))
assert "KSUBS_PROXY" in msg and "password" in msg, msg
msg = app.friendly_error(Exception("ERROR: [youtube] x: Failed to extract any player response"))
assert "next ones in KSUBS_PROXY" in msg, msg
app.PROXIES = []
assert app.with_proxies(lambda px: px, log=quiet) is None, "no proxies -> one direct call"
msg = app.friendly_error(Exception("ERROR: [youtube] x: Failed to extract any player response"))
assert "prox" not in msg.lower(), "without proxies, don't mention them"
print("ok  proxy-aware error messages")

alts = app.AUDIO_FORMAT_PROXIED.split("/")
assert alts[0].startswith("bestaudio[abr<=?") and alts[-1] == "best", alts
print("ok  proxied audio format prefers a small stream, falls back to anything")

# ---- long files: pieces tile the timeline, overlaps never duplicate -------

for dur in (5.0, 600.0, 601.0, 9000.0, 9123.4):
    plans = app.plan_chunks(dur)
    assert plans[0]["keep_start"] == 0 and plans[-1]["keep_end"] == dur, (dur, plans[-1])
    assert all(a["keep_end"] == b["keep_start"] for a, b in zip(plans, plans[1:])), "slots must tile"
    for p in plans:
        assert p["cut_start"] <= max(0, p["keep_start"] - app.FILE_OVERLAP) + 1e-9
        assert p["cut_start"] + p["cut_len"] <= dur + 1e-9
        assert p["cut_len"] <= app.FILE_CHUNK + 2 * app.FILE_OVERLAP + 1e-9, "piece too big for Groq"
assert len(app.plan_chunks(9000.0)) == 15, "a 2.5 h movie is 15 ten-minute pieces"

# a line spoken across a boundary is heard by both pieces but kept once
plans = app.plan_chunks(1200.0)
seg = {"start": 599.0, "end": 601.5, "ko": "boundary line", "en": ""}
from_a = app.place_chunk([dict(seg, start=599.0 - plans[0]["cut_start"],
                               end=601.5 - plans[0]["cut_start"])], plans[0], last=False)
from_b = app.place_chunk([dict(seg, start=599.0 - plans[1]["cut_start"],
                               end=601.5 - plans[1]["cut_start"])], plans[1], last=True)
assert [(c["start"], c["end"]) for c in from_a] == [(599.0, 601.5)], from_a
assert from_b == [], "the overlap belongs to the piece the line starts in"
print("ok  long files split into Groq-sized pieces, boundary lines kept once")

# ---- translation under Groq's per-minute output limit ---------------------
# Dec 30 on Render: 4 parallel 40-line batches hit "OTPM: Limit 1000", three
# quick retries all failed, and 330 of 610 lines stayed Korean.

LIMIT = ("Groq failed on 2 key(s) - HTTP 429: {\"error\":{\"message\":\"Rate limit reached for model "
         "`qwen/qwen3.8-27b` in organization `org_x` service tier `on_demand` on output tokens per "
         "minute (OTPM): Limit 1000, Used 687, Requested 520. Please try again in 12.3s. Need more "
         "tokens? Upgrade to Dev Tier today\"}}")
assert app.rate_limit_wait(LIMIT) == 12.8
assert app.rate_limit_wait(LIMIT.replace("12.3s", "1m2.5s")) == 63.0
assert app.rate_limit_wait(LIMIT.replace("12.3s", "450ms")) == 0.95
assert app.rate_limit_wait(LIMIT.replace("12.3s", "3m0s")) == 70.0, "never wait past one window"
assert app.rate_limit_wait("HTTP 429: limit hit retry-after=7") == 7.5
assert app.rate_limit_wait("HTTP 429: limit hit, no hint") == 20.5
assert app.rate_limit_wait(LIMIT.replace("per minute (OTPM)", "per day (TPD)")) is None, "daily cap: waiting won't help"
assert app.rate_limit_wait("HTTP 429: Request too large for model x") is None
assert app.rate_limit_wait("claude failed: Not logged in") is None
print("ok  rate-limit wait read from Groq's own 'try again in' hint")

# a rate limit is waited out without using up the 3 attempts
calls, slept = [], []
def limited_4_times(prompt):
    calls.append(1)
    if len(calls) <= 4:
        raise RuntimeError(LIMIT)
    return "\n".join(f"{i}|||EN{i}" for i in ids_in(prompt))

got = app.translate_batch([(i, f"한{i}") for i in range(5)], limited_4_times,
                          log=lambda *a: None, sleep=slept.append)
assert got == {i: f"EN{i}" for i in range(5)}, got
assert slept == [12.8] * 4, slept
print("ok  4 rate limits in a row still end fully translated (waits don't use attempts)")

# ...but not forever: past the wait budget it gives up, keeping Korean
slept = []
got = app.translate_batch([(0, "한")], lambda p: (_ for _ in ()).throw(RuntimeError(LIMIT)),
                          log=lambda *a: None, sleep=slept.append)
assert got == {} and 0 < sum(slept) <= app.RATE_WAIT_BUDGET, (got, sum(slept))
print("ok  a limit that never clears stops after the wait budget")

# "Request too large" splits the batch instead of failing it
sizes = []
def too_large_over_5(prompt):
    ids = ids_in(prompt)
    sizes.append(len(ids))
    if len(ids) > 5:
        raise RuntimeError("Groq failed - HTTP 429: Request too large for model x ... OTPM: Limit 1000, Requested 1400")
    return "\n".join(f"{i}|||EN{i}" for i in ids)

got = app.translate_batch([(i, f"한{i}") for i in range(20)], too_large_over_5, log=lambda *a: None)
assert got == {i: f"EN{i}" for i in range(20)}, sorted(got)
assert sizes[0] == 20 and sizes.count(20) == 1, f"the too-large batch must be split, not resent: {sizes}"
print("ok  'Request too large' splits the batch until it fits")

# on Groq: small batches, strictly one at a time, the page told about waits
app.TRANSLATOR = "groq"
cues = make_cues(app.GROQ_BATCH * 3 + 4)
order, notes, job, sent = [], [], {}, []
state = {"n": 0}
def groq_like(prompt):
    state["n"] += 1
    ids = ids_in(prompt)
    order.append(ids[0])
    sent.append(len(ids))
    if state["n"] == 2:  # second request hits the limit once
        raise RuntimeError(LIMIT)
    return "\n".join(f"{i}|||EN{i}" for i in ids)

missing = app.translate(cues, job, call=groq_like, log=lambda *a: None,
                        sleep=lambda s: notes.append(job.get("note")))
assert missing == 0, missing
assert all(c["en"] == f"EN{i}" for i, c in enumerate(cues))
assert order == sorted(order), f"batches must run one at a time, in order: {order}"
assert max(sent) == app.GROQ_BATCH and sent[-1] == 4, f"batch sizes sent: {sent}"
assert notes == ["waiting 13s for Groq's rate limit"], notes
assert job.get("note") == "", "note cleared once the wait is over"
app.TRANSLATOR = "claude"
print("ok  Groq: 20-line batches in order, a wait shown on the page, every line translated")

# the hint survives groq_request: long body kept, Retry-After header added
app.GROQ_KEYS = ["K"]
app._key_idx = 0
body = ('{"error":{"message":"' + "x" * 300 + ' Please try again in 9.5s."}}').encode()
def limited_send(url, data, headers, timeout):
    raise urllib.error.HTTPError("u", 429, "Too Many", {"retry-after": "9"}, io.BytesIO(body))
try:
    app.groq_request("u", b"", "application/json", send=limited_send, log=lambda *a: None)
except RuntimeError as e:
    assert "try again in 9.5s" in str(e) and "retry-after=9" in str(e), str(e)[-120:]
print("ok  groq_request keeps Groq's retry hint and Retry-After header")

# ---- several Groq keys translate at the same time, one worker per key -----

import threading as _th

app.TRANSLATOR = "groq"
app.GROQ_KEYS = ["KEY_A", "KEY_B"]
busy, peak, per_key, seen_keys, lock = set(), [0], {}, [], _th.Lock()
real_chat = app._groq_chat


def fake_chat(prompt, key=None):
    with lock:
        assert key in ("KEY_A", "KEY_B"), f"each request must carry one key, got {key!r}"
        assert key not in busy, f"{key} used by two workers at once"
        busy.add(key)
        seen_keys.append(key)
        peak[0] = max(peak[0], len(busy))
    time.sleep(0.05)  # long enough for the other worker to overlap
    with lock:
        busy.discard(key)
    return "\n".join(f"{i}|||EN{i}" for i in ids_in(prompt))


import time
app._groq_chat = fake_chat
cues = make_cues(app.GROQ_BATCH * 6)
assert app.translate(cues, log=lambda *a: None) == 0
assert all(c["en"] == f"EN{i}" for i, c in enumerate(cues)), "lines misplaced across workers"
assert peak[0] == 2, f"both keys should translate at once, peak was {peak[0]}"
assert set(seen_keys) == {"KEY_A", "KEY_B"}, seen_keys
app._groq_chat = real_chat
app.TRANSLATOR = "claude"
print("ok  two keys translate in parallel, never sharing a key, every line in place")

# a worker's request goes through its own key only - no spill onto the other
app._key_idx = 0
tried = []


def a_limited(url, data, headers, timeout):
    tried.append(headers["Authorization"].split()[-1])
    raise http_error(429)


try:
    app.groq_request("u", b"", "application/json", send=a_limited, log=lambda *a: None, keys=["KEY_A"])
except RuntimeError:
    pass
assert tried == ["KEY_A"], f"a pinned request must not fail over, tried {tried}"

# failover log names the key it actually moves to (was "trying key 3" of 2)
app._key_idx = 1
logs = []
app.groq_request("u", b"", "application/json",
                 send=lambda u, d, h, t: (_ for _ in ()).throw(http_error(429))
                 if h["Authorization"].endswith("KEY_B") else {"ok": 1},
                 log=logs.append)
assert logs == ["  key 2 gave 429, trying key 1"], logs
print("ok  pinned key never spills over; failover log names the right key")

print("\nall passed")
