"""Test client for serve.py (stdlib HTTP; numpy / soundfile / soxr only to make test audio).

  python3 serve_test.py ident  [--conc 8] [--limit N] [--out rows.jsonl]   FLEURS ja + en alternating, verbose_json,
                               ids against the references (g28), client vs server latency, first request per bucket
  python3 serve_test.py robust [--upload-limit-mb 2048] [--max-audio-s 14400]   bad inputs, routing (mode), formats,
                               long-path edge cases; after each, a good request must still match
  python3 serve_test.py auth --key K                            (server started with ASR_API_KEY=K)
  python3 serve_test.py api                                     GET /v1/models, default language, segment keys on both
                               paths, no speech -> empty answer (all formats), vad_filter=false -> as before
  python3 serve_test.py burst --n 40 --conc 8 [--lang ja]       many requests at once (used around SIGTERM)
  common: --url http://127.0.0.1:9000  --key K (bearer token sent with every request)
"""
import argparse, http.client, io, json, os, socket, sys, threading, time, urllib.parse, uuid
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREP_PY = "/opt/asr-prep/venv/bin/python"
REF = {"ja": f"{HERE}/cer_debug/g28_ja.jsonl", "en": f"{HERE}/cer_debug/g28_en.jsonl"}
CLIPS = {"ja": f"{HERE}/fleurs_ja", "en": f"{HERE}/fleurs_en"}


def multipart(fields, files):
    """fields: [(name, value)], files: [(name, filename, bytes)] -> (content type, body)"""
    b = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields:
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, fn, data in files:
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                  f'Content-Type: application/octet-stream\r\n\r\n'.encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{b}--\r\n".encode())
    return f"multipart/form-data; boundary={b}", out.getvalue()


def check_url(url):
    """this client speaks plain HTTP only: anything but an http:// URL with a host is refused (never sent as plain
    HTTP to the port of an https:// URL)"""
    u = urllib.parse.urlparse(url)
    if u.scheme != "http" or not u.hostname:
        raise ValueError(f"only http://host[:port] URLs are supported, not {url[:80]!r} (this client has no TLS)")
    return u


class Client:
    def __init__(self, url, key=None):
        u = check_url(url)
        self.host, self.port, self.key = u.hostname, u.port or 80, key
        self.conn = None

    def req(self, method, path, body=None, ctype=None, headers=None, key=Ellipsis):
        h = dict(headers or {})
        k = self.key if key is Ellipsis else key
        if k is not None:
            h["Authorization"] = f"Bearer {k}"
        if ctype:
            h["Content-Type"] = ctype
        for attempt in range(2):
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=300)
            try:
                t = time.perf_counter()
                self.conn.request(method, path, body=body, headers=h)
                r = self.conn.getresponse()
                data = r.read()
                ms = (time.perf_counter() - t) * 1e3
                if r.getheader("Connection", "").lower() == "close":
                    self.conn.close(); self.conn = None
                return r.status, data, ms, r.getheader("Content-Type")
            except (ConnectionError, http.client.HTTPException, OSError):
                self.conn.close(); self.conn = None
                if attempt:
                    raise

    def transcribe(self, data, lang=None, fmt="verbose_json", extra=(), fn="a.wav", key=Ellipsis):
        f = [("model", "whisper-1"), ("response_format", fmt)] + ([("language", lang)] if lang else []) + list(extra)
        ct, body = multipart(f, [("file", fn, data)] if data is not None else [])
        return self.req("POST", "/v1/audio/transcriptions", body, ct, key=key)

    def health(self):
        s, d, _, _ = self.req("GET", "/health")
        return s, json.loads(d)


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def load_refs():
    return {l: {r["file"]: r["ids"] for r in map(json.loads, open(p))} for l, p in REF.items()}


def items(limit=None):
    ms = {l: json.load(open(f"{CLIPS[l]}/meta.json"))[:limit] for l in ("ja", "en")}
    out = [x for pair in zip(*[[(l, m["file"]) for m in ms[l]] for l in ("ja", "en")]) for x in pair]
    n = min(len(v) for v in ms.values())
    out += [(l, m["file"]) for l in ("ja", "en") for m in ms[l][n:]]
    return out


def ident(a):
    refs = load_refs()
    todo = items(a.limit)
    data = {(l, f): open(f"{CLIPS[l]}/{f}", "rb").read() for l, f in todo}
    print("health before:", Client(a.url, a.key).health()[1], flush=True)
    rows, lock, nxt = [], threading.Lock(), [0]

    def run():
        c = Client(a.url, a.key)
        while True:
            with lock:
                if nxt[0] >= len(todo):
                    return
                i = nxt[0]; nxt[0] += 1
            l, f = todo[i]
            t_send = time.time()
            s, d, ms, _ = c.transcribe(data[(l, f)], l)
            r = dict(i=i, lang=l, file=f, status=s, client_ms=ms, t_send=t_send)
            if s == 200:
                j = json.loads(d)
                r.update(ids=j["ids"], hyp=j["text"], srv=j["server"], dur=j["duration"])
            else:
                r["body"] = d[:300].decode("utf-8", "replace")
            with lock:
                rows.append(r)
    t0 = time.perf_counter()
    th = [threading.Thread(target=run) for _ in range(a.conc)]
    [t.start() for t in th]
    [t.join() for t in th]
    el = time.perf_counter() - t0
    rows.sort(key=lambda r: r["i"])
    print("health after:", Client(a.url, a.key).health()[1], flush=True)
    if a.out:
        with open(a.out, "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in rows if r["status"] != 200]
    print(f"IDENT {len(rows)} requests in {el:.1f} s with {a.conc} client(s) ({len(rows) / el:.1f} req/s); non-200: {len(bad)} "
          + (str([(r['file'], r['status'], r['body'][:100]) for r in bad[:5]]) if bad else ""))
    for l in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == l and r["status"] == 200]
        same = sum(r["ids"] == refs[l].get(r["file"]) for r in rs)
        diff = [r["file"] for r in rs if r["ids"] != refs[l].get(r["file"])]
        print(f"IDENT {l}: ids identical on {same}/{len([r for r in rows if r['lang'] == l])} (reference {os.path.basename(REF[l])})"
              + (f" differ: {diff[:10]}" if diff else ""))
        if not rs:
            continue
        vs = [r["srv"].get("vad", {}).get("speech", "absent") if r["srv"].get("vad", {}).get("consulted", True) else "skip" for r in rs]
        print(f"VAD {l}: not consulted {vs.count('skip')}, speech {vs.count(True)}, no speech (empty answer) {vs.count(False)}, no verdict {vs.count(None)}, "
              f"field absent {vs.count('absent')}" + (f"; empty: {[r['file'] for r in rs if r['srv'].get('vad', {}).get('speech') is False][:10]}"
                                                      if False in vs else ""))
        cm = [r["client_ms"] for r in rs]
        g = lambda k: [r["srv"][k] for r in rs]
        print(f"LAT {l} client ms: median {pct(cm, 50):.2f} p95 {pct(cm, 95):.2f} p99 {pct(cm, 99):.2f} max {max(cm):.2f} | "
              f"server wall_ms: median {pct(g('wall_ms'), 50):.2f} p95 {pct(g('wall_ms'), 95):.2f} p99 {pct(g('wall_ms'), 99):.2f}")
        ov = [r["client_ms"] - r["srv"]["wall_ms"] for r in rs]
        out = [r["client_ms"] - r["srv"]["handler_ms"] for r in rs]
        rest = [r["srv"]["handler_ms"] - r["srv"]["recv_ms"] - r["srv"]["decode_ms"] - r["srv"]["queue_ms"] - r["srv"]["worker_ms"] for r in rs]
        wo = [r["srv"]["worker_ms"] - r["srv"]["wall_ms"] for r in rs]
        print(f"LAT {l} medians ms: client - wall {pct(ov, 50):.3f} (p95 {pct(ov, 95):.3f}) = outside handler {pct(out, 50):.3f} + multipart read {pct(g('recv_ms'), 50):.3f}"
              f" + audio decode {pct(g('decode_ms'), 50):.3f} + queue {pct(g('queue_ms'), 50):.3f} (p95 {pct(g('queue_ms'), 95):.3f}) + worker beyond transcribe {pct(wo, 50):.3f}"
              f" + response build / wake-up {pct(rest, 50):.3f} | pipeline medians feat {pct(g('feat_ms'), 50):.2f} enc {pct(g('enc_ms'), 50):.2f}"
              f" prefix {pct(g('prefix_ms'), 50):.2f} loop {pct(g('loop_ms'), 50):.2f} tokens {pct(g('tokens'), 50):.0f}")
        # first request of each front-end bucket vs the rest of that bucket (warm-up check)
        by = {}
        for r in rs:
            by.setdefault(r["srv"]["fe_frames"], []).append(r)
        parts = []
        for m in sorted(by):
            v = by[m]
            f0 = v[0]["srv"]
            rest_w = [r["srv"]["wall_ms"] for r in v[1:]]
            rest_e = [r["srv"]["enc_ms"] + r["srv"]["prefix_ms"] for r in v[1:]]
            parts.append(f"{m}: n={len(v)} first wall {f0['wall_ms']:.1f} (enc+prefix {f0['enc_ms'] + f0['prefix_ms']:.2f}) vs rest median "
                         f"{pct(rest_w, 50):.1f} ({pct(rest_e, 50):.2f}) max {max(rest_w) if rest_w else float('nan'):.1f}")
        print(f"FIRST {l} per bucket: " + " | ".join(parts))
        gu = [r for r in rs if r["srv"].get("guard") or r["srv"].get("fallback") or r["srv"].get("rewinds")]
        print(f"PATHS {l}: guard fired {sum(1 for r in rs if r['srv'].get('guard'))}, fallback {sum(1 for r in rs if r['srv'].get('fallback'))}, "
              f"rewinds {sum(r['srv'].get('rewinds', 0) for r in rs)} ({[r['file'] for r in gu][:5]})")
    return 0 if not bad and all(r["ids"] == load_refs()[r["lang"]].get(r["file"]) for r in rows if r["status"] == 200) else 1


def wav_bytes(x, sr, fmt="WAV", subtype=None):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, x, sr, format=fmt, subtype=subtype)
    return b.getvalue()


def srt_ok(d, vtt):
    """well-formed SRT / WebVTT: cues of (number,) time line, text, blank line; times increasing within a cue."""
    import re
    t = d.decode("utf-8", "replace")
    lines = t.split("\n")
    if vtt:
        if lines[:2] != ["WEBVTT", ""]:
            return False
        lines = lines[2:]
    sep = "." if vtt else ","
    pat = re.compile(rf"^(\d\d):(\d\d):(\d\d){re.escape(sep)}(\d\d\d) --> (\d\d):(\d\d):(\d\d){re.escape(sep)}(\d\d\d)$")
    k, n = 0, 0
    while k < len(lines) and lines[k] != "":
        if not vtt:
            if lines[k] != str(n + 1):
                return False
            k += 1
        m = pat.match(lines[k]) if k < len(lines) else None
        if not m:
            return False
        g = list(map(int, m.groups()))
        if (g[0] * 3600 + g[1] * 60 + g[2]) * 1000 + g[3] > (g[4] * 3600 + g[5] * 60 + g[6]) * 1000 + g[7]:
            return False
        k += 1
        if k >= len(lines) or not lines[k].strip():
            return False
        k += 1
        if k >= len(lines) or lines[k] != "":
            return False
        k += 1
        n += 1
    return n > 0 and all(l == "" for l in lines[k:])


def encode_av(x, sr, container, codec):
    """float32 mono -> bytes in a container libsndfile cannot read (PyAV in the prep environment, by subprocess)."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.wav"), os.path.join(td, "out.m4a")
        open(src, "wb").write(wav_bytes(x, sr, subtype="PCM_16"))
        subprocess.run([PREP_PY, "-I", os.path.join(HERE, "tools", "av_encode.py"), src, dst, container, codec], check=True)
        return open(dst, "rb").read()


def robust(a):
    import soundfile as sf, soxr
    refs = load_refs()
    c = Client(a.url, a.key)
    good_f = "f0000.wav"
    good = open(f"{CLIPS['ja']}/{good_f}", "rb").read()
    x, sr = sf.read(f"{CLIPS['ja']}/{good_f}", dtype="float32")
    res = []

    def check_good(tag):
        s, d, ms, _ = c.transcribe(good, "ja")
        ok = s == 200 and json.loads(d)["ids"] == refs["ja"][good_f]
        return f"next good request {s} {'ids identical' if ok else 'IDS DIFFER'}", ok

    def case(name, want, s, d, ms):
        try:
            j = json.loads(d)
            msg = j["error"]["message"] if "error" in j else (j.get("text", "")[:40])
        except Exception:  # noqa
            msg = d[:60].decode("utf-8", "replace")
        g, ok = check_good(name)
        passed = (s in want if isinstance(want, tuple) else s == want) and ok
        res.append(passed)
        print(f"ROBUST {'PASS' if passed else 'FAIL'} {name}: status {s} (want {want}) {ms:.1f} ms | {msg[:110]!r} | {g}", flush=True)

    long31 = np.concatenate([x] * 4)[:31 * 16000]
    case("non-audio bytes", 415, *c.transcribe(os.urandom(5000), "ja")[:2], 0)
    case("text file", 415, *c.transcribe(b"hello world, this is not audio\n" * 30, "ja", fn="a.txt")[:2], 0)
    case("empty file", 400, *c.transcribe(b"", "ja")[:2], 0)
    case("missing file", 400, *c.transcribe(None, "ja")[:2], 0)
    case("language fr", 400, *c.transcribe(good, "fr")[:2], 0)
    s, d, ms, ct = c.transcribe(good, "ja", fmt="srt")
    case(f"response_format srt, utterance path ({ct}; {srt_ok(d, False)})", 200, s, b"{}" if srt_ok(d, False) else b"bad", ms)
    s, d, ms, ct = c.transcribe(good, "ja", fmt="vtt")
    case(f"response_format vtt, utterance path ({ct}; {srt_ok(d, True)})", 200, s, b"{}" if srt_ok(d, True) else b"bad", ms)
    case("response_format xml", 400, *c.transcribe(good, "ja", fmt="xml")[:2], 0)
    case("mode bogus", 400, *c.transcribe(good, "ja", extra=[("mode", "bogus")])[:2], 0)
    case("condition_on_previous_text=true", 400, *c.transcribe(good, "ja", extra=[("condition_on_previous_text", "true")])[:2], 0)
    case("vad_threshold 1.5", 400, *c.transcribe(good, "ja", extra=[("vad_threshold", "1.5")])[:2], 0)
    s, d, ms, _ = c.transcribe(good, "ja", extra=[("timestamp_granularities[]", "segment"), ("batch_size", "8"), ("beam_size", "5")])
    case("timestamp_granularities segment + batch_size / beam_size (accepted, ignored)", 200, s, d, ms)
    case("timestamp_granularities", 400, *c.transcribe(good, "ja", extra=[("timestamp_granularities[]", "word")])[:2], 0)
    case("prompt", 400, *c.transcribe(good, "ja", extra=[("prompt", "hello")])[:2], 0)
    case("temperature 0.5", 400, *c.transcribe(good, "ja", extra=[("temperature", "0.5")])[:2], 0)
    s, d, ms, ct = c.transcribe(good, "ja", extra=[("temperature", "0")], fmt="json")
    case(f"temperature 0, json ({ct})", 200, s, d, ms)
    s, d, ms, ct = c.transcribe(good, "ja", fmt="text")
    print(f"ROBUST text format: status {s} content-type {ct} body {d[:60].decode('utf-8', 'replace')!r}...")
    case("text format", 200, s, b"{}", ms)
    s, d, ms, ct = c.transcribe(good, None)
    lg = json.loads(d).get("language") if s == 200 else None
    case(f"no language -> server default ({lg})", 200 if lg == "english" else "language english", s, d, ms)
    case("31 s audio, mode=utterance", 413, *c.transcribe(wav_bytes(long31, 16000), "ja", extra=[("mode", "utterance")])[:3])
    s, d, ms, _ = c.transcribe(wav_bytes(long31, 16000), "ja")
    j = json.loads(d) if s == 200 else {}
    case(f"31 s audio, mode=auto -> long path ({j.get('server', {}).get('path')}, {len(j.get('segments', []))} segments, "
         f"{j.get('server', {}).get('windows')} windows)", 200, s, b"{}" if j.get("server", {}).get("path") == "long" else b"bad", ms)
    for fmt in ("srt", "vtt"):
        s, d, ms, ct = c.transcribe(wav_bytes(long31, 16000), "ja", fmt=fmt)
        ok = srt_ok(d, fmt == "vtt")
        print(f"ROBUST long path {fmt} ({ct}): {d[:120]!r}", flush=True)
        case(f"31 s audio as {fmt}: well-formed {ok}", 200, s, b"{}" if ok else b"bad", ms)
    # long-path recovery (gap_fill; server default --gap-fill on)
    case("gap_fill bogus", 400, *c.transcribe(wav_bytes(long31, 16000), "ja", extra=[("gap_fill", "bogus")])[:3])
    for gf, want in ((None, ["fill", "level", "phrase", "pre", "sparse"]), ("false", []), ("true", ["fill", "level", "phrase", "pre", "sparse"]),
                     ("level,fill", ["fill", "level"])):
        s, d, ms, _ = c.transcribe(wav_bytes(long31, 16000), "ja", extra=[("gap_fill", gf)] if gf else [])
        rc = json.loads(d).get("server", {}).get("recover", {}) if s == 200 else {}
        case(f"31 s audio, gap_fill={gf} -> recover parts {rc.get('parts')} not applied {rc.get('not_applied')} "
             f"extra windows {rc.get('extra_windows')}", 200, s, b"{}" if rc.get("parts") == want else b"bad", ms)
    s, d, ms, _ = c.transcribe(good, "ja", extra=[("mode", "long")])
    j = json.loads(d) if s == 200 else {}
    case(f"short clip, mode=long ({j.get('server', {}).get('path')}, segments {[(x['start'], x['end']) for x in j.get('segments', [])]})",
         200, s, b"{}" if j.get("server", {}).get("path") == "long" else b"bad", ms)
    s, d, ms, _ = c.transcribe(wav_bytes(np.zeros(60 * 16000, np.float32), 16000, subtype="PCM_16"), "ja")
    j = json.loads(d) if s == 200 else {}
    case(f"silence 60 s -> long path, empty text ({j.get('text')!r}, regions {j.get('server', {}).get('vad', {}).get('regions')})",
         200, s, b"{}" if s == 200 and j.get("text") == "" else b"bad", ms)
    s, d, ms, _ = c.transcribe(wav_bytes(np.zeros(60 * 16000, np.float32), 16000, subtype="PCM_16"), "ja", extra=[("vad_filter", "false")])
    j = json.loads(d) if s == 200 else {}
    print(f"ROBUST silence 60 s, vad_filter=false: status {s}, text {j.get('text', '')[:80]!r} (no VAD: the model may write text)", flush=True)
    over = int(a.max_audio_s) + 2
    big_wav = wav_bytes(np.zeros(over * 8000, np.int16), 8000, subtype="PCM_16")
    case(f"audio of {over} s (over --max-audio-s)", 413, *c.transcribe(big_wav, "ja")[:3])
    del big_wav
    for name, cont, codec, rate in (("M4A (AAC) 3 s", "ipod", "aac", 16000), ("M4A (AAC) 40 s", "ipod", "aac", 16000)):
        n = 3 if "3 s" in name else 40
        xx = np.concatenate([x] * (n // max(1, len(x) // 16000) + 1))[:n * 16000]
        data = encode_av(xx, 16000, cont, codec)
        s, d, ms, _ = c.transcribe(data, "ja")
        j = json.loads(d) if s == 200 else {}
        case(f"{name} (libsndfile cannot read it: prep helper) -> path {j.get('server', {}).get('path', 'utterance')} "
             f"duration {j.get('duration')}", 200, s, d, ms)
    s, d, ms, _ = c.transcribe(encode_av(x, 16000, "ipod", "aac"), "ja", extra=[("mode", "utterance")])
    case("M4A short, mode=utterance", 200, s, d, ms)
    s, d, ms, _ = c.transcribe(wav_bytes(long31[:30 * 16000], 16000), "ja")
    case(f"30.0 s audio (fe_frames {json.loads(d)['server']['fe_frames'] if s == 200 else '-'})", 200, s, d, ms)
    case("0.05 s audio", 400, *c.transcribe(wav_bytes(x[:800], 16000), "ja")[:3])
    case("0.2 s audio", 200, *c.transcribe(wav_bytes(x[:3200], 16000), "ja")[:3])
    case("silence 5 s", 200, *c.transcribe(wav_bytes(np.zeros(80000, np.float32), 16000), "ja")[:3])
    xn = x.copy(); xn[100] = np.nan
    case("NaN sample (float wav)", 400, *c.transcribe(wav_bytes(xn, 16000, subtype="FLOAT"), "ja")[:3])
    # formats: lossless ones must give the reference ids
    ref_ids = refs["ja"][good_f]
    for name, data in [("WAV float32", wav_bytes(x, 16000, subtype="FLOAT")), ("FLAC 16 kHz", wav_bytes(x, 16000, "FLAC")),
                       ("OGG Vorbis", wav_bytes(x, 16000, "OGG", "VORBIS")), ("OGG Opus 48k", wav_bytes(soxr.resample(x, 16000, 48000), 48000, "OGG", "OPUS")),
                       ("MP3 16 kHz", wav_bytes(x, 16000, "MP3", "MPEG_LAYER_III")), ("MP3 44.1k", wav_bytes(soxr.resample(x, 16000, 44100), 44100, "MP3", "MPEG_LAYER_III")),
                       ("AIFF", wav_bytes(x, 16000, "AIFF", "PCM_16")),
                       ("stereo 44.1 kHz", wav_bytes(np.stack([soxr.resample(x, 16000, 44100)] * 2, 1), 44100, subtype="PCM_16")),
                       ("stereo 16 kHz L=R", wav_bytes(np.stack([x, x], 1), 16000, subtype="FLOAT")),
                       ("8 kHz", wav_bytes(soxr.resample(x, 16000, 8000), 8000, subtype="PCM_16"))]:
        s, d, ms, _ = c.transcribe(data, "ja")
        if s == 200:
            j = json.loads(d)
            same = j["ids"] == ref_ids
            print(f"ROBUST format {name}: {len(data)} B -> status 200, rate {j['server']['input_rate']} ch {j['server']['input_channels']}, "
                  f"duration {j['duration']}, ids {'IDENTICAL to the reference' if same else 'differ'}; text {j['text'][:60]!r}", flush=True)
        else:
            print(f"ROBUST format {name}: status {s} {d[:150]!r}", flush=True)
    # 404 / 405
    s, d, ms, _ = c.req("GET", "/v1/audio/transcriptions")
    case("GET on the endpoint", 405, s, d, ms)
    s, d, ms, _ = c.req("GET", "/nope")
    case("unknown path", 404, s, d, ms)
    s, d, ms, _ = c.req("POST", "/v1/audio/transcriptions", b"abc", "application/json")
    case("not multipart", 400, s, d, ms)
    # oversized upload: by Content-Length, and chunked (no length)
    big = bytes((int(a.upload_limit_mb) + 1) * 1024 * 1024)
    t = time.perf_counter()
    try:
        s, d, ms, _ = c.transcribe(big, "ja")
    except Exception as e:  # noqa  (the server may answer and close while we still send)
        s, d, ms = f"client error {type(e).__name__}", b"{}", (time.perf_counter() - t) * 1e3
    case(f"{len(big) >> 20} MB upload (Content-Length)", (413, "client error BrokenPipeError", "client error ConnectionResetError"), s, d, ms)
    ct, body = multipart([("language", "ja")], [("file", "big.wav", big)])
    del big
    cc = http.client.HTTPConnection(c.host, c.port, timeout=60)
    t = time.perf_counter()
    try:
        cc.request("POST", "/v1/audio/transcriptions", body=(body[i:i + (1 << 20)] for i in range(0, len(body), 1 << 20)),
                   headers={"Content-Type": ct, **({"Authorization": f"Bearer {a.key}"} if a.key else {})}, encode_chunked=True)
        r = cc.getresponse(); s, d = r.status, r.read()
    except Exception as e:  # noqa  (the server may close while we still send)
        s, d = f"client error {type(e).__name__}", b"{}"
    cc.close()
    case("upload over the limit (chunked)", (413, "client error BrokenPipeError", "client error ConnectionResetError"), s, d, (time.perf_counter() - t) * 1e3)
    # client that disconnects mid-upload
    for cut in (1000, 200000):
        sk = socket.create_connection((c.host, c.port))
        ct, body = multipart([("language", "ja")], [("file", "x.wav", good)])
        hdr = (f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: {ct}\r\nContent-Length: {len(body)}\r\n"
               + (f"Authorization: Bearer {a.key}\r\n" if a.key else "") + "\r\n").encode()
        sk.sendall(hdr + body[:cut])
        time.sleep(0.2)
        sk.close()
        time.sleep(0.3)
        g, ok = check_good("disconnect")
        res.append(ok)
        print(f"ROBUST {'PASS' if ok else 'FAIL'} client disconnects after {cut} of {len(body)} body bytes | {g}", flush=True)
    # half-open: headers only, then silence while another client is served
    sk = socket.create_connection((c.host, c.port))
    sk.sendall(f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=zz\r\nContent-Length: 999999\r\n\r\n".encode())
    g, ok = check_good("stalled client")
    sk.close()
    res.append(ok)
    print(f"ROBUST {'PASS' if ok else 'FAIL'} stalled upload on another connection | {g}", flush=True)
    print("health:", c.health()[1])
    print(f"ROBUST {sum(res)}/{len(res)} passed")
    return 0 if all(res) else 1


def auth(a):
    refs = load_refs()
    good = open(f"{CLIPS['en']}/f0000.wav", "rb").read()
    c = Client(a.url, None)
    out = []
    for name, k, want in [("no token", None, 401), ("wrong token", a.key + "x", 401), ("prefix of the token", a.key[:-1], 401),
                          ("empty token", "", 401), ("right token", a.key, 200)]:
        s, d, ms, _ = c.transcribe(good, "en", key=k)
        ok = s == want and (s != 200 or json.loads(d)["ids"] == refs["en"]["f0000.wav"])
        out.append(ok)
        print(f"AUTH {'PASS' if ok else 'FAIL'} {name}: status {s} (want {want}) {d[:100]!r}", flush=True)
    for name, k, want in [("GET /v1/models, no token", None, 401), ("GET /v1/models, right token", a.key, 200)]:
        s, d, _, _ = c.req("GET", "/v1/models", key=k)
        ok = s == want
        out.append(ok)
        print(f"AUTH {'PASS' if ok else 'FAIL'} {name}: status {s} (want {want}) {d[:100]!r}", flush=True)
    s, d, _, _ = c.req("GET", "/health", key=None)
    print(f"AUTH /health without token: {s}")
    print(f"AUTH {sum(out)}/{len(out)} passed")
    return 0 if all(out) else 1


SEG_KEYS = ["id", "seek", "start", "end", "text", "tokens", "temperature", "compression_ratio", "window"]


def api(a):
    """the API additions of 2026-12-15 (models, default language, segment keys, empty answer without speech)"""
    import soundfile as sf
    refs = load_refs()
    c = Client(a.url, a.key)
    res = []

    def check(name, ok, info=""):
        res.append(bool(ok))
        print(f"API {'PASS' if ok else 'FAIL'} {name}{': ' + info if info else ''}", flush=True)

    def js(d):
        try:
            return json.loads(d)
        except ValueError:
            return {}
    # A. models
    s, d, _, _ = c.req("GET", "/v1/models")
    j = js(d)
    check("GET /v1/models", s == 200 and j.get("object") == "list" and [m.get("id") for m in j.get("data", [])] == ["whisper-large-v3-turbo"]
          and all(m.get("object") == "model" and isinstance(m.get("created"), int) and m.get("owned_by") == "local" for m in j["data"]),
          f"{s} {d[:150]!r}")
    s, d, _, _ = c.req("GET", "/v1/models/whisper-large-v3-turbo")
    j = js(d)
    check("GET /v1/models/whisper-large-v3-turbo", s == 200 and j.get("id") == "whisper-large-v3-turbo" and j.get("object") == "model",
          f"{s} {d[:150]!r}")
    s, d, _, _ = c.req("GET", "/v1/models/whisper-1")
    j = js(d)
    check("GET /v1/models/whisper-1 -> 404 in the error format", s == 404 and set(j.get("error", {})) == {"message", "type", "param", "code"},
          f"{s} {d[:150]!r}")
    # C. default language, no detection
    s, h = c.health()
    check("/health default_language en, language_detection false", h.get("default_language") == "en" and h.get("language_detection") is False,
          f"{h.get('default_language')} {h.get('language_detection')}")
    en = open(f"{CLIPS['en']}/f0000.wav", "rb").read()
    s, d, _, _ = c.transcribe(en, None)
    j = js(d)
    check("no language field -> english, ids = English reference", s == 200 and j.get("language") == "english" and j.get("ids") == refs["en"]["f0000.wav"],
          f"{s} {j.get('language')}")
    for name, extra in (("language=auto", [("language", "auto")]), ("prompt", [("prompt", "x")])):
        s, d, _, _ = c.transcribe(en, None if name == "prompt" else None, extra=extra)
        check(f"{name} -> 400", s == 400, f"{s} {d[:100]!r}")
    # B. segment keys on both paths
    ja = open(f"{CLIPS['ja']}/f0000.wav", "rb").read()
    s, d, _, _ = c.transcribe(ja, "ja")
    j = js(d)
    sg = j.get("segments", [{}])
    check("utterance path segment keys", s == 200 and len(sg) == 1 and list(sg[0]) == SEG_KEYS and sg[0]["window"] == 0 and sg[0]["seek"] == 0
          and j["ids"] == refs["ja"]["f0000.wav"] and j["server"]["vad"]["speech"] is not False, f"{list(sg[0]) if sg else None} vad {j.get('server', {}).get('vad')}")
    x, _ = sf.read(f"{CLIPS['ja']}/f0000.wav", dtype="float32")
    long31 = np.concatenate([x] * 4)[:31 * 16000]
    s, d, _, _ = c.transcribe(wav_bytes(long31, 16000), "ja")
    j = js(d)
    sg = j.get("segments", [])
    wd = j.get("server", {}).get("windows_detail", [])
    ok = s == 200 and j["server"].get("path") == "long" and sg and all(list(g) == SEG_KEYS for g in sg)
    ok = ok and all(g["seek"] == int(round(wd[g["window"]][0] * 16000)) // 160 and g["temperature"] == 0.0
                    and isinstance(g["compression_ratio"], float) for g in sg)
    ok = ok and all(g["compression_ratio"] == h["compression_ratio"] for g in sg for h in sg if g["window"] == h["window"])
    check("long path segment keys (seek = window start in 10-ms frames, temperature 0.0, compression_ratio per window)", ok,
          f"{len(sg)} segments, first {({k: v for k, v in sg[0].items() if k not in ('text', 'tokens')}) if sg else None}")
    # D. the server's --utterance-vad mode decides what is expected (run this mode against a server in each mode):
    # phrase: the VAD is consulted only for a stock-phrase answer (silence -> the stock phrase -> consulted -> empty;
    # -20 dBFS noise -> 2 characters, not a stock phrase -> the card's answer, helper untouched; -60 dBFS noise gives the
    # stock phrase in ja); all: every request,
    # no speech -> empty; off: never. vad_filter=false: no VAD in any mode.
    mode = c.health()[1].get("utterance_vad", {}).get("mode")
    check(f"/health utterance_vad.mode ({mode})", mode in ("phrase", "all", "off"), str(mode))
    sil = wav_bytes(np.zeros(5 * 16000, np.float32), 16000)
    rng = np.random.default_rng(1)
    noise = wav_bytes((rng.standard_normal(5 * 16000) * 10 ** (-20 / 20)).astype(np.float32), 16000, subtype="PCM_16")
    h0 = c.health()[1].get("utterance_vad", {})
    n_empty = n_cons = n_skip = 0
    for name, data, lg, stock in (("silence 5 s ja", sil, "ja", True), ("silence 5 s en", sil, "en", True),
                                  ("white noise -20 dBFS 5 s ja", noise, "ja", False)):
        s, d, _, _ = c.transcribe(data, lg, extra=[("vad_filter", "false")])
        j = js(d)
        v = j.get("server", {}).get("vad", {})
        card = j.get("text")
        check(f"{name}, vad_filter=false -> the card's answer, VAD not consulted", s == 200 and len(j.get("ids", [])) >= 1
              and len(j.get("segments", [])) == 1 and v.get("filter") is False and v.get("consulted") is False
              and v.get("speech") is None and v.get("mode") == mode, f"{s} {len(card or '')} chars, vad {v}")
        cons = mode == "all" or (mode == "phrase" and stock)
        s, d, _, _ = c.transcribe(data, lg)
        j = js(d)
        v = j.get("server", {}).get("vad", {})
        if cons:
            n_cons += 1; n_empty += 1
            check(f"{name}, verbose_json ({mode}) -> consulted, empty", s == 200 and j.get("text") == "" and j.get("ids") == []
                  and j.get("segments") == [] and v.get("consulted") is True and v.get("speech") is False and v.get("regions") == 0
                  and v.get("mode") == mode and j.get("duration") == 5.0, f"{s} text {len(j.get('text') or '')} chars vad {v}")
        else:
            n_skip += mode == "phrase"
            check(f"{name}, verbose_json ({mode}) -> not consulted, the card's answer", s == 200 and j.get("text") == card
                  and len(j.get("segments", [])) == 1 and v.get("consulted") is False and v.get("speech") is None
                  and v.get("mode") == mode and set(v) == {"mode", "filter", "consulted", "speech"}, f"{s} vad {v}")
        if cons:
            for fmt, want in (("json", None), ("text", b"\n"), ("srt", b""), ("vtt", None)):
                s, d, _, ct = c.transcribe(data, lg, fmt=fmt)
                n_cons += 1; n_empty += 1
                ok = s == 200 and (js(d) == {"text": ""} if fmt == "json" else d == want if fmt == "text" else d.strip() == b""
                                   if fmt == "srt" else d.decode().split("\n")[0] == "WEBVTT" and "-->" not in d.decode())
                check(f"{name}, {fmt} -> empty", ok, f"{d[:60]!r} {ct}")
        s, d, _, _ = c.transcribe(data, lg, extra=[("mode", "long")])
        j = js(d)
        check(f"{name}, mode=long -> empty", s == 200 and j.get("text") == "" and j.get("segments") == [], f"{s} {len(j.get('text') or '')} chars")
    # speech: vad_filter true / false give the reference ids; consulted only in all
    for l in ("ja", "en"):
        for f in ("f0000.wav", "f0001.wav", "f0002.wav"):
            dd = open(f"{CLIPS[l]}/{f}", "rb").read()
            r = [js(c.transcribe(dd, l, extra=ex)[1]) for ex in ([], [("vad_filter", "false")])]
            v = r[0].get("server", {}).get("vad", {})
            n_cons += mode == "all"; n_skip += mode == "phrase"
            check(f"{l} {f}: vad_filter true / false -> ids = reference ({mode}: consulted {mode == 'all'})",
                  all(x.get("ids") == refs[l][f] for x in r) and v.get("consulted") is (mode == "all")
                  and v.get("speech") is (True if mode == "all" else None), f"vad {v}")
    h1 = c.health()[1].get("utterance_vad", {})
    dlt = {k: h1.get(k, 0) - h0.get(k, 0) for k in ("consulted", "empty", "kept", "not_consulted", "not_requested")}
    want = dict(consulted=n_cons, empty=n_empty, kept=n_cons - n_empty, not_consulted=n_skip, not_requested=3 + 6)
    check("/health utterance_vad counts", dlt == want and h1.get("failed_open") == h0.get("failed_open"), f"{dlt} want {want}")
    print(f"API {sum(res)}/{len(res)} passed")
    return 0 if all(res) else 1


def burst(a):
    l = a.lang
    files = sorted(m["file"] for m in json.load(open(f"{CLIPS[l]}/meta.json")))[:a.n]
    data = [open(f"{CLIPS[l]}/{f}", "rb").read() for f in files]
    st, lock, nxt = [], threading.Lock(), [0]

    def run():
        c = Client(a.url, a.key)
        while True:
            with lock:
                if nxt[0] >= len(data):
                    return
                i = nxt[0]; nxt[0] += 1
            t = time.time()
            try:
                s, d, ms, _ = c.transcribe(data[i], l, fmt="json")
            except Exception as e:  # noqa
                s, ms = f"conn:{type(e).__name__}", 0
            with lock:
                st.append((t, s, ms))
    th = [threading.Thread(target=run) for _ in range(a.conc)]
    [t.start() for t in th]
    [t.join() for t in th]
    import collections
    print(f"BURST {len(st)} requests: {dict(collections.Counter(str(s) for _, s, _ in st))}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("ident", "robust", "auth", "burst", "api"))
    ap.add_argument("--url", default="http://127.0.0.1:9000")
    ap.add_argument("--key", default=os.environ.get("ASR_TEST_KEY"))
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--upload-limit-mb", type=float, default=2048, help="robust: the server's --max-upload-mb")
    ap.add_argument("--max-audio-s", type=float, default=14400, help="robust: the server's --max-audio-s")
    a = ap.parse_args()
    try:
        check_url(a.url)
    except ValueError as e:
        ap.error(f"--url: {e}")
    sys.exit({"ident": ident, "robust": robust, "auth": auth, "burst": burst, "api": api}[a.mode](a))
