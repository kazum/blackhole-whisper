"""pace_upload.py URL FILE OUT.json [options] [field=value ...]   multipart upload to serve.py at a fixed rate (stdlib only).

Sends POST /v1/audio/transcriptions over a plain socket with the body paced as a network link would deliver it, to see
how the server overlaps processing with the upload (docs/SERVER.md, "Upload processed while it arrives"). Plain HTTP
only: a URL that is not http://host[:port] is refused (no TLS; a key is never sent in clear text to an https:// URL).
  --rate R             MB/s of request body: 117 = about 1 GbE, 11.7 = about 100 Mbit/s; 0 = unpaced (default)
  --fmt F              response_format (default verbose_json; "" sends none)
  --key K              bearer token (default: environment ASR_API_KEY)
  --sndbuf B           socket send buffer in bytes (default 262144; a small buffer keeps the pacing honest on loopback)
  --chunked            Transfer-Encoding: chunked instead of Content-Length
  --stall-at B --stall-s S     pause S seconds once B body bytes are sent
  --disconnect-at B    close the connection once B body bytes are sent (no response is read)
Form fields go in the order given; "@file" marks the place of the file part, which otherwise goes last (as the
OpenAI SDKs send it). Fields that arrive after the file can make the server redo a job it started early.
Example (inside the container):
  python3 /work/tools/pace_upload.py http://127.0.0.1:9000 /work/out/lt_en15m.wav /work/out/r.json --rate 11.7 language=en
OUT receives the response (JSON as returned, other formats as {"_raw": text}) plus "_client": {status, wall_s (request
start to response end), sent_s (body sent), resp_after_sent_s, bytes, sent, error, content_type}. One line "PACE ..."
is printed with status and times (never the text)."""
import json, mmap, os, socket, sys, time, uuid
from urllib.parse import urlparse

PATH = "/v1/audio/transcriptions"


def parts(fields, path):
    b = uuid.uuid4().hex
    f = open(path, "rb")
    size = os.fstat(f.fileno()).st_size
    data = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) if size else b""
    out = []
    if "@file" not in fields:
        fields = fields + ["@file"]
    for x in fields:
        if x == "@file":
            out.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
                       f'Content-Type: application/octet-stream\r\n\r\n'.encode())
            out.append(data)
            out.append(b"\r\n")
        else:
            k, v = x.split("=", 1)
            out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.append(f"--{b}--\r\n".encode())
    return f"multipart/form-data; boundary={b}", out


def read_response(s, t_wait=3600):
    s.settimeout(t_wait)
    buf = b""
    while b"\r\n\r\n" not in buf:
        k = s.recv(65536)
        if not k:
            raise ConnectionError("closed before the response headers")
        buf += k
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    hd = {l.split(":", 1)[0].strip().lower(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}
    if "content-length" in hd:
        n = int(hd["content-length"])
        while len(rest) < n:
            k = s.recv(65536)
            if not k:
                break
            rest += k
        return status, hd, rest[:n]
    if hd.get("transfer-encoding") == "chunked":
        body = b""
        while True:
            while b"\r\n" not in rest:
                rest += s.recv(65536)
            ln, rest = rest.split(b"\r\n", 1)
            n = int(ln, 16)
            while len(rest) < n + 2:
                rest += s.recv(65536)
            body, rest = body + rest[:n], rest[n + 2:]
            if n == 0:
                return status, hd, body
    while True:
        k = s.recv(65536)
        if not k:
            return status, hd, rest
        rest += k


def main():
    a = sys.argv[1:]
    if len(a) < 3 or a[0] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if a and a[0] in ("-h", "--help") else 2)
    url, path, out = a[0], a[1], a[2]
    u = urlparse(url)
    if u.scheme != "http" or not u.hostname:
        sys.exit(f"pace_upload.py: only plain http://host[:port] URLs are supported (no TLS), not {url!r}")
    opt = dict(rate=0.0, chunked=False, stall_at=None, stall_s=0.0, disconnect_at=None, fmt="verbose_json",
               sndbuf=262144, key=os.environ.get("ASR_API_KEY"))
    fields, i = [], 3
    while i < len(a):
        x = a[i]
        if x == "--rate":
            opt["rate"], i = float(a[i + 1]), i + 1
        elif x == "--chunked":
            opt["chunked"] = True
        elif x == "--stall-at":
            opt["stall_at"], i = int(a[i + 1]), i + 1
        elif x == "--stall-s":
            opt["stall_s"], i = float(a[i + 1]), i + 1
        elif x == "--disconnect-at":
            opt["disconnect_at"], i = int(a[i + 1]), i + 1
        elif x == "--fmt":
            opt["fmt"], i = a[i + 1], i + 1
        elif x == "--key":
            opt["key"], i = a[i + 1], i + 1
        elif x == "--sndbuf":
            opt["sndbuf"], i = int(a[i + 1]), i + 1
        elif x == "@file" or "=" in x:
            fields.append(x)
        else:
            sys.exit(f"pace_upload.py: unknown argument {x!r} (fields are name=value)")
        i += 1
    if opt["fmt"] and not any(f.startswith("response_format=") for f in fields):
        fields.insert(0, f"response_format={opt['fmt']}")
    ct, pieces = parts(fields, path)
    total = sum(len(p) for p in pieces)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, opt["sndbuf"])
    s.connect((u.hostname, u.port or 80))
    hdr = f"POST {PATH} HTTP/1.1\r\nHost: {u.hostname}\r\nContent-Type: {ct}\r\n"
    if opt["key"]:
        hdr += f"Authorization: Bearer {opt['key']}\r\n"
    hdr += "Transfer-Encoding: chunked\r\n" if opt["chunked"] else f"Content-Length: {total}\r\n"
    rate = opt["rate"] * 1e6
    t0 = time.perf_counter()
    s.sendall((hdr + "\r\n").encode())
    sent, err, step = 0, None, 64 << 10

    def send(b):
        if opt["chunked"]:
            s.sendall(f"{len(b):x}\r\n".encode() + bytes(b) + b"\r\n")
        else:
            s.sendall(b)
    try:
        for p in pieces:
            off = 0
            while off < len(p):
                if opt["disconnect_at"] is not None and sent >= opt["disconnect_at"]:
                    s.close()
                    print(f"PACE {os.path.basename(path)} disconnected after {sent} of {total} body bytes "
                          f"({time.perf_counter() - t0:.3f} s)", flush=True)
                    json.dump(dict(_client=dict(status=None, disconnected_at=sent, bytes=total)), open(out, "w"))
                    return
                if opt["stall_at"] is not None and sent >= opt["stall_at"]:
                    time.sleep(opt["stall_s"])
                    opt["stall_at"] = None
                k = step
                for lim in (opt["disconnect_at"], opt["stall_at"]):
                    if lim is not None and sent < lim:
                        k = min(k, lim - sent)
                b = p[off:off + k]
                send(b)
                off += len(b)
                sent += len(b)
                if rate:
                    ahead = sent / rate - (time.perf_counter() - t0)
                    if ahead > 0:
                        time.sleep(ahead)
        if opt["chunked"]:
            s.sendall(b"0\r\n\r\n")
    except OSError as e:                                    # the server answered early (413 / 400) and closed
        err = type(e).__name__
    t_sent = time.perf_counter() - t0
    try:
        status, hd, body = read_response(s)
    except OSError as e:
        status, hd, body = None, {}, b""
        err = (err or "") + " read " + type(e).__name__
    wall = time.perf_counter() - t0
    s.close()
    try:
        j = json.loads(body)
        if not isinstance(j, dict):
            j = {"_json": j}
    except ValueError:
        j = {"_raw": body.decode("utf-8", "replace")}
    j["_client"] = dict(status=status, wall_s=round(wall, 4), sent_s=round(t_sent, 4),
                        resp_after_sent_s=round(wall - t_sent, 4), bytes=total, sent=sent, error=err,
                        content_type=hd.get("content-type"))
    with open(out, "w") as f:
        json.dump(j, f, ensure_ascii=False)
    sv = j.get("server", {}) if isinstance(j.get("server"), dict) else {}
    st = sv.get("stream", {}) or {}
    vd = sv.get("vad", {}) or {}
    print(f"PACE {os.path.basename(path)} {' '.join(x for x in fields if not x.startswith('response_format'))} "
          f"rate {opt['rate']}: status {status} wall {wall:.3f} sent {t_sent:.3f} | upload_end {st.get('upload_end_at_s')} "
          f"first_window {sv.get('first_window_at_s')} vad_done {vd.get('done_at_s')} card {sv.get('card_window_s')} "
          f"starved {sv.get('starved_s')} streamed {st.get('streamed')} restarted {st.get('restarted')} | err {err} "
          f"{'' if status == 200 else body[:160]}", flush=True)


if __name__ == "__main__":
    main()
