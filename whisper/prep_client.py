"""Server side of the audio-prep helper (prep_helper.py): starts it, sends jobs, dispatches its events (stdlib only).

  c = PrepClient(python, script, args, log=print, on_exit=None)
  c.start(timeout=60)                         # blocks until the helper says "ready"
  c.submit(job_id, data_bytes, params, handler)   # handler(event_dict, fd_or_None), called in the reader thread
  c.submit_fd(job_id, fd, nbytes, params, handler, grow=False)   # the upload already in a memfd (sent, not copied);
                                              # grow=True: still arriving, c.feed(job_id, nbytes[, end=True]) as it grows
  c.vad(job_id, fd, n, params, handler)       # utterance VAD on n float32 samples in a memfd: one {"ev": "vad"} event
  c.cancel(job_id);  c.close()
A "pcm" event comes with a file descriptor (memfd of float32 samples); the handler owns it. When the helper exits,
every open job's handler gets {"ev": "error", "status": 500, ...} and on_exit(returncode) is called.
"""
import json, os, socket, subprocess, threading, time

TAG = "tt_asr_prep_helper"          # literal: serve.sh ends stale helpers by this tag (pkill -f)
FINAL = ("short", "done", "error", "spec_fail", "vad")


class PrepError(Exception):
    pass


class PrepClient:
    def __init__(self, python, script, args=(), log=print, on_exit=None):
        self.python, self.script, self.args = python, script, list(args)
        self.log, self.on_exit = log, on_exit
        self.proc = self.sock = None
        self.lock = threading.Lock()
        self.handlers = {}
        self.alive = False
        self.info = {}
        self.starts = 0

    def start(self, timeout=60.0):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        cmd = [self.python, "-I", self.script, "--sock-fd", str(b.fileno()), "--tag", TAG] + self.args
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(b.fileno(),),
                                     env={**{k: v for k, v in os.environ.items() if k != "ASR_API_KEY"}, "OMP_NUM_THREADS": "1"})
        b.close()
        self.sock = a
        self.starts += 1
        res = {}

        def first():
            res["line"] = self.proc.stdout.readline()
        t = threading.Thread(target=first, daemon=True)
        t.start()
        t.join(timeout)
        line = res.get("line")
        if not line:
            self.proc.kill()
            self.proc.wait()
            raise PrepError(f"the prep helper did not start ({self.python} {self.script})")
        self.info = json.loads(line)
        self.alive = True
        threading.Thread(target=self._reader, args=(self.proc, self.sock), daemon=True, name="prep-reader").start()
        return self.info

    def submit(self, job_id, data, params, handler):
        fd = os.memfd_create("asr-upload", os.MFD_CLOEXEC)
        try:
            mv, off = memoryview(data), 0
            while off < len(mv):
                off += os.write(fd, mv[off:off + (64 << 20)])
            self.submit_fd(job_id, fd, len(data), params, handler)
        finally:
            os.close(fd)

    def submit_fd(self, job_id, fd, nbytes, params, handler, grow=False):
        """fd stays the caller's (the helper gets its own copy)"""
        line = (json.dumps(dict(params, op="job", id=job_id, nbytes=nbytes, **({"grow": True} if grow else {})))
                + "\n").encode()
        self._send(job_id, fd, line, handler)

    def vad(self, job_id, fd, n, params, handler):
        """utterance VAD (prep_helper "vad" op) on n float32 samples in the memfd fd (stays the caller's)"""
        self._send(job_id, fd, (json.dumps(dict(params, op="vad", id=job_id, n=n)) + "\n").encode(), handler)

    def _send(self, job_id, fd, line, handler):
        with self.lock:
            if not self.alive:
                raise PrepError("the prep helper is not running")
            self.handlers[job_id] = handler
            try:
                socket.send_fds(self.sock, [b"job"], [fd])
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except OSError as e:
                self.handlers.pop(job_id, None)
                raise PrepError(f"the prep helper is not reachable: {e}")

    def feed(self, job_id, nbytes, end=False):
        """a grow job's valid upload bytes so far (end: the final size); ignored once the job has ended"""
        with self.lock:
            if self.alive and job_id in self.handlers:
                try:
                    self.proc.stdin.write((json.dumps(dict(op="end" if end else "data", id=job_id, nbytes=nbytes))
                                           + "\n").encode())
                    self.proc.stdin.flush()
                except OSError:
                    pass

    def cancel(self, job_id):
        with self.lock:
            self.handlers.pop(job_id, None)
            if self.alive:
                try:
                    self.proc.stdin.write((json.dumps(dict(op="cancel", id=job_id)) + "\n").encode())
                    self.proc.stdin.flush()
                except OSError:
                    pass

    def _reader(self, proc, sock):
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            fd = None
            if ev.get("ev") == "pcm":
                _, fds, _, _ = socket.recv_fds(sock, 64, 1)
                fd = fds[0] if fds else None
            with self.lock:
                h = self.handlers.get(ev.get("id"))
                if h is not None and ev.get("ev") in FINAL:
                    self.handlers.pop(ev.get("id"), None)
            if h is None:
                if fd is not None:
                    os.close(fd)
                continue
            try:
                h(ev, fd)
            except Exception as e:  # noqa
                self.log(f"ERR prep event handler: {type(e).__name__}: {e}")
                if ev.get("ev") in FINAL and ev.get("ev") != "error":
                    # the handler is no longer registered: no later event would reach it, so the request is answered
                    # with an error now
                    try:
                        h(dict(ev="error", id=ev.get("id"), status=500,
                               message=f"server error on the helper's {ev.get('ev')!r} event ({type(e).__name__})"), None)
                    except Exception as e2:  # noqa
                        self.log(f"ERR prep event handler (error event): {type(e2).__name__}: {e2}")
        rc = proc.wait()
        with self.lock:
            self.alive = False
            hs = list(self.handlers.items())
            self.handlers.clear()
        for jid, h in hs:
            try:
                h(dict(ev="error", id=jid, status=500, message=f"the prep helper exited (status {rc})"), None)
            except Exception:  # noqa
                pass
        sock.close()
        if self.on_exit is not None:
            self.on_exit(rc)

    def close(self, wait=5.0):
        with self.lock:
            p = self.proc
            if p is None:
                return
            try:
                p.stdin.write(b'{"op": "quit"}\n')
                p.stdin.flush()
                p.stdin.close()
            except OSError:
                pass
        t = time.monotonic()
        while p.poll() is None and time.monotonic() - t < wait:
            time.sleep(0.05)
        if p.poll() is None:
            p.kill()
            p.wait()
