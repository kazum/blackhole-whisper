"""Long audio: the device-independent part of the server's long path (no ttnn, no torch).

Method "B" (timestamp re-seek inside VAD speech regions; docs/SERVER.md): openai-whisper transcribe()'s
seek rule over 30 s windows inside each speech region (clip end = region end, as faster-whisper's clip_timestamps),
each window decoded once in timestamp mode. Without VAD (method "A") the whole file is one region.

The card is behind ONE callable, the seam for moving the timestamp rules onto the card:
    ts_window(audio_float32_16k) -> (ids, stop)
ids = token ids of the timestamp-mode pass including timestamp tokens and end of text; stop = None (end of text),
"limit" (token limit), "loop" (the greedy pass's loop rule) or "empty" (nothing allowed). In the server it is
SramWhisper.encode() followed by SramWhisper.decode_timestamps().

Seeker is a step-wise state machine so that a scheduler can run one window at a time and regions can arrive while
it runs:  add_region(lo, hi) ... close();  next_window() -> (seek, end) | None;  feed(ids, stop, metrics);  done().
run() drives it with a ts_window callable in one go (tests, offline scripts).

Segments: times from the timestamp tokens (0.02 s steps) plus the window offset; text = decode(ids below end of
text). Rendering: text, verbose segments, SRT, WebVTT.

SeekerX (docs/SERVER.md, "gap_fill"): the same seek rule plus the recovery options (level normalisation per VAD
speech span, pre-padding of regions, stock-phrase windows dropped, sparse segments redone, uncovered VAD speech decoded
alone). Seeker itself is unchanged: a request without the options runs exactly method B.
"""
import collections, zlib

import numpy as np

SR = 16000
WIN = 30 * SR                   # samples per window (3000 mel frames)
TS_STEP = 320                   # samples per timestamp step (0.02 s)
MIN_WIN = int(0.1 * SR)         # a window shorter than this is not decoded (counted as tail_skipped)


def compression_ratio(text):
    """openai-whisper's compression_ratio (the formula of sram_whisper.compression_ratio, which the utterance path's
    "cr" uses; copied here because this module imports no pipeline code): utf-8 bytes / zlib-compressed bytes."""
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0


class Seeker:
    """openai-whisper's seek rule inside regions.

    ts0 = id of <|0.00|>, eos = id of <|endoftext|>, decode(list of text ids) -> str (the tokenizer's decode with
    special tokens skipped), tag = "B" (VAD regions) or "A" (one region over the whole file)."""

    def __init__(self, ts0, eos, decode, tag="B"):
        self.ts0, self.eos, self._decode, self.tag = ts0, eos, decode, tag
        self.regions = collections.deque()
        self.closed = False             # no more regions will come
        self.cur = None                 # [seek, hi] of the region being worked on (samples)
        self.pending = None             # (seek, end) handed out by next_window(), waiting for feed()
        self.segments, self.windows = [], []
        self.counts = collections.Counter()
        self.n_regions = 0

    # ---- regions -------------------------------------------------------------------------------------------------
    def add_region(self, lo, hi):
        """lo, hi in samples (hi exclusive, already clipped to the audio length)."""
        self.regions.append((int(lo), int(hi)))
        self.n_regions += 1

    def close(self):
        self.closed = True

    def _usable(self, c):
        return c is not None and c[0] < c[1] and c[1] - c[0] >= MIN_WIN

    def ready(self):
        """True when next_window() would hand out a window now (no state change)."""
        if self.pending is not None:
            return False
        if self._usable(self.cur):
            return True
        return any(hi - lo >= MIN_WIN for lo, hi in self.regions)

    def next_window(self):
        """(seek, end) in samples of the next window to decode, or None when none is available yet / any more."""
        assert self.pending is None, "feed() the previous window first"
        while True:
            if self.cur is None:
                if not self.regions:
                    return None
                self.cur = list(self.regions.popleft())
            seek, hi = self.cur
            if seek >= hi:                                       # (while seek < hi)
                self.cur = None
                continue
            end = min(seek + WIN, hi)
            if end - seek < MIN_WIN:
                self.counts["tail_skipped"] += 1
                self.cur = None
                continue
            self.pending = (seek, end)
            return seek, end

    def done(self):
        """All regions arrived and every window is decoded."""
        if not self.closed or self.pending is not None or self.ready():
            return False
        if self.cur is not None or self.regions:
            assert self.next_window() is None                    # only too-short tails left: counted there
        return True

    def text(self, ids):
        return self._decode([t for t in ids if t < self.eos])

    # ---- one decoded window --------------------------------------------------------------------------------------
    def feed(self, ids, stop, metrics=None):
        """Result of ts_window() for the window from next_window(): segments, counts and the next seek position."""
        seek, end = self.pending
        self.pending = None
        TS0, eos = self.ts0, self.eos
        toks = [t for t in ids if t != eos]
        ists = [t >= TS0 for t in toks]
        single_end = ists[-2:] == [False, True]                  # (openai-whisper: single_timestamp_ending)
        cons = [i + 1 for i in range(len(toks) - 1) if ists[i] and ists[i + 1]]
        tsec = lambda t: (seek + (t - TS0) * TS_STEP) / SR
        new, nxt, rule = [], None, None
        if stop is not None:
            self.counts["stop_" + stop] += 1
        if cons:
            slices = cons + ([len(toks)] if single_end and stop is None else [])
            last = 0
            for cur in slices:
                st = toks[last:cur]
                new.append(dict(start=tsec(st[0]), end=tsec(st[-1]), ids=st))
                last = cur
            if single_end and stop is None:
                nxt, rule = end, "single_end"
            else:
                nxt, rule = seek + (toks[last - 1] - TS0) * TS_STEP, "last_closed"
        else:
            tss = [t for t, b in zip(toks, ists) if b]
            if stop in ("loop", "empty"):
                nxt, rule = seek + SR, "no_closed_" + stop           # nothing usable: 1 s forward, no text
            else:                                                 # (stop None or limit) one segment, whole window
                dur = (end - seek) / SR
                if tss and tss[-1] != TS0:
                    dur = (tss[-1] - TS0) * TS_STEP / SR
                new.append(dict(start=seek / SR, end=seek / SR + dur, ids=toks))
                nxt, rule = end, "no_pairs" if stop is None else "no_closed_limit"
        if stop is not None and nxt < seek + SR and nxt < end:   # (limit / loop / empty: at least 1 s forward)
            nxt, rule = min(seek + SR, end), rule + "+1s"
        if nxt <= seek:                                           # never stand still (e.g. a last closed <|0.00|>)
            self.counts["no_progress"] += 1
            nxt, rule = min(seek + SR, end), rule + "+noprog"
        for s in new:
            s["text"] = self.text(s["ids"])
            s["win"] = len(self.windows)
            if s["end"] > s["start"] or s["text"].strip():
                self.segments.append(s)
        self.counts["rule_" + rule.split("+")[0]] += 1
        self.windows.append(dict(tag=self.tag, start=seek / SR, end=end / SR, next=nxt / SR, stop=stop, rule=rule,
                                 tokens=len(ids), n_ts=sum(ists), cr=compression_ratio(self.text(ids)), **(metrics or {})))
        self.cur[0] = nxt

    # ---- one go --------------------------------------------------------------------------------------------------
    def run(self, ts_window, audio):
        """Decode every window with ts_window (after the regions were added and close() was called)."""
        while True:
            w = self.next_window()
            if w is None:
                break
            ids, stop = ts_window(audio[w[0]:w[1]])
            self.feed(ids, stop)
        return self


# ---- recovery options (docs/SERVER.md, "gap_fill") -----------------------------------------------------------------
RECOVER_PARTS = ("level", "pre", "phrase", "fill", "sparse")
RECOVER = dict(level=dict(target=0.05, gmin=1.0, gmax=30.0),     # one gain per VAD speech span (raw-speech RMS)
               pre=0.5,                                           # s of extra audio before each region
               phrase=True,                                       # a window whose text is only a stock phrase loses it
               fill=dict(cover=0.5, join=1.0, pad=0.4),           # VAD speech the segments do not cover: decoded alone
               sparse=dict(dens={"ja": 2.0, "en": 5.0}, min_sp=4.0, join=1.0, pad=0.4))  # thin segments: redone


def recover_opts(parts):
    """parts: iterable of RECOVER_PARTS names -> options dict for SeekerX (empty -> None = plain Seeker)."""
    parts = list(parts)
    bad = [p for p in parts if p not in RECOVER_PARTS]
    if bad:
        raise ValueError(f"unknown recovery part {bad[0]!r} ({', '.join(RECOVER_PARTS)})")
    return {p: RECOVER[p] for p in parts} or None


def _nchars(text):
    import re, unicodedata
    return len(re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text)))


def _ov(a, b, ivs):
    return sum(max(0, min(b, y) - max(a, x)) for x, y in ivs)


class _Run:
    """one seek loop over [lo, hi): the main loop of a region, or a piece decoded alone (sparse / fill)"""
    __slots__ = ("seek", "hi", "kind", "segs", "key")

    def __init__(self, lo, hi, kind, key=None):
        self.seek, self.hi, self.kind, self.segs, self.key = int(lo), int(hi), kind, [], key


class SeekerX(Seeker):
    """Seeker with the recovery options (docs/SERVER.md, "gap_fill"). Same interface; the worker also
    calls condition(seek, end, audio) on each window's samples before ts_window (the level part). Per region:
      1. main: the seek rule over [lo - pre, hi) (pre clipped to the previous region's end and the file start);
      2. phrase: segments of a window whose whole text is a stock phrase are dropped;
      3. sparse: a segment over >= min_sp s of VAD raw speech with fewer than dens[lang] characters per speech second
         is decoded again piece by piece (its raw speeches grouped by gap < join s, padded by pad s inside the segment);
         the pieces replace it when they have more characters and are not a stock phrase;
      4. fill: raw speeches that the segments cover less than `cover` are grouped (gap < join s, no segment between),
         padded by pad s without reaching into a segment or out of the region, and decoded alone; non-empty output that
         is not a stock phrase is added;
      then the region's segments (sorted by start, end) are appended to .segments.
    Every piece goes through ts_window like a window (counted in .windows with tag "S" / "F").
    add_region(lo, hi, speech): speech = [[raw_lo, raw_hi, pad_lo, pad_hi], ...] (samples) of the VAD spans inside the
    region (prep_helper's "speech" field); without it the region gets gain 1 and no sparse / fill step.
    lang: "ja" | "en" (sparse density); is_stock(text) -> bool (the guard's STOCK_PHRASES test); pcm(a, b) -> float32
    samples of the file (the level part reads the raw speech to measure its RMS)."""

    def __init__(self, ts0, eos, decode, tag="B", opts=None, lang="ja", is_stock=None, pcm=None):
        super().__init__(ts0, eos, decode, tag)
        self.opts, self.lang = dict(opts or {}), lang
        self.is_stock = is_stock or (lambda t: False)
        self.pcm = pcm
        self.run = None                       # current _Run
        self.queue = collections.deque()      # pieces waiting (sparse or fill of the current region)
        self.reg = None                       # current region: dict(lo, hi, speech, segs, stage, sparse)
        self.prev_hi = 0
        self.xp, self.fp = [], []             # gain knots (level), in file order
        self.n_gain = 0                       # regions whose gains are in the knots

    # ---- regions ---------------------------------------------------------------------------------------------
    def add_region(self, lo, hi, speech=None):
        lo, hi = int(lo), int(hi)
        pre = int(self.opts.get("pre", 0) * SR)
        a = max(0, lo - pre, self.prev_hi)
        self.prev_hi = hi
        self.regions.append((a, hi, [list(map(int, x)) for x in (speech or [])]))
        self.n_regions += 1

    def ready(self):
        if self.pending is not None:
            return False
        return self._advance()

    def next_window(self):
        assert self.pending is None, "feed() the previous window first"
        if not self._advance():
            return None
        r = self.run
        end = min(r.seek + WIN, r.hi)
        self.pending = (r.seek, end)
        return r.seek, end

    def done(self):
        return self.closed and self.pending is None and not self._advance() and self.reg is None and not self.regions

    # ---- level ------------------------------------------------------------------------------------------------
    def _gains(self, speech):
        lv = self.opts.get("level")
        if not lv or not speech:
            return
        for ra, rb, s, e in speech:
            seg = self.pcm(ra, rb) if rb > ra else np.zeros(0, np.float32)
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12)) if len(seg) else lv["target"]
            g = min(max(lv["target"] / rms, lv["gmin"]), lv["gmax"])
            if self.xp and s <= self.xp[-1]:
                s = self.xp[-1] + 1
            e = max(e, s + 1)
            self.xp += [s, e]
            self.fp += [g, g]

    def condition(self, seek, end, audio):
        """the samples the card gets for window [seek, end): the raw samples times the gain envelope (level)"""
        if not self.opts.get("level") or not self.xp:
            return audio
        return (audio * self.envelope(seek, end)).astype(np.float32)

    def envelope(self, seek, end):
        """np.interp(arange(seek, end), xp, fp) as float32, computed piecewise: constant pieces are filled, only the
        ramps between spans are interpolated (np.interp of equal neighbours is that value exactly: same bits)"""
        import bisect
        xp, fp = self.xp, self.fp
        env = np.empty(end - seek, np.float32)
        p = seek
        j = bisect.bisect_right(xp, p) - 1               # knot interval [xp[j], xp[j + 1]) holding p
        while p < end:
            if j < 0:                                     # before the first knot
                q = min(end, xp[0])
                env[p - seek:q - seek] = np.float32(fp[0])
            elif j >= len(xp) - 1:                        # at / after the last knot
                q = end
                env[p - seek:q - seek] = np.float32(fp[-1])
            else:
                q = min(end, xp[j + 1])
                if fp[j] == fp[j + 1]:
                    env[p - seek:q - seek] = np.float32(fp[j])
                else:
                    env[p - seek:q - seek] = np.interp(np.arange(p, q, dtype=np.float64), xp, fp).astype(np.float32)
            p = q
            j += 1
        return env

    # ---- state machine ------------------------------------------------------------------------------------------
    def _advance(self):
        """resolve finished runs / stages; True when self.run has a window to hand out"""
        while True:
            r = self.run
            if r is not None:
                if r.seek < r.hi and r.hi - r.seek >= MIN_WIN:
                    return True
                if r.seek < r.hi:
                    self.counts["tail_skipped"] += 1
                self.run = None
                self._run_done(r)
                continue
            if self.queue:
                self.run = self.queue.popleft()
                continue
            if self.reg is not None:
                if self._stage():                    # queued more pieces, or finished the region
                    continue
            if self.regions:
                lo, hi, speech = self.regions.popleft()
                self._gains(speech)
                self.reg = dict(lo=lo, hi=hi, speech=speech, segs=[], stage="main", sparse={})
                self.run = _Run(lo, hi, "main")
                continue
            return False

    def _run_done(self, r):
        g = self.reg
        if r.kind == "main":
            g["segs"] = list(r.segs)
            g["stage"] = "phrase"
        elif r.kind == "sparse":
            g["sparse"][r.key].append(r.segs)
        elif r.kind == "fill":
            new = r.segs
            txt = "".join(s["text"] for s in new)
            if not txt.strip():
                self.counts["fill_empty"] += 1
            elif self.is_stock(txt):
                self.counts["fill_phrase_dropped"] += 1
            else:
                self.counts["fill_used"] += 1
                g["fill_out"] += new

    def _stage(self):
        """advance the current region's post-processing; True if something changed (pieces queued or region closed)"""
        g = self.reg
        st = g["stage"]
        raw = [(a, b) for a, b, _, _ in g["speech"]]
        if st == "phrase":
            if self.opts.get("phrase"):
                byw = collections.defaultdict(str)
                for s in g["segs"]:
                    byw[s["win"]] += s["text"]
                bad = {k for k, t in byw.items() if self.is_stock(t)}
                self.counts["phrase_windows"] += len(bad)
                g["segs"] = [s for s in g["segs"] if s["win"] not in bad]
            g["stage"] = "sparse"
            sp = self.opts.get("sparse")
            if sp and raw:
                dens = sp["dens"][self.lang]
                for i, s in enumerate(g["segs"]):
                    a, b = int(s["start"] * SR), int(s["end"] * SR)
                    inside = [[max(x, a), min(y, b)] for x, y in raw if x < b and y > a]
                    speech = sum(y - x for x, y in inside) / SR
                    if speech < sp["min_sp"] or _nchars(s["text"]) >= dens * speech:
                        continue
                    self.counts["sparse_segments"] += 1
                    units = []
                    for x, y in inside:
                        if units and x - units[-1][1] < sp["join"] * SR:
                            units[-1][1] = y
                        else:
                            units.append([x, y])
                    g["sparse"][i] = []
                    pad = int(sp["pad"] * SR)
                    for x, y in units:                   # (inside the region, which lies inside the audio: a segment's
                        # end may name a time past the region's end, and a raw speech span may end within pad of the
                        # file's end)
                        self.queue.append(_Run(max(a, x - pad, g["lo"]), min(b, y + pad, g["hi"]), "sparse", key=i))
            return True
        if st == "sparse":
            out = []
            for i, s in enumerate(g["segs"]):
                if i not in g["sparse"]:
                    out.append(s)
                    continue
                new = [t for run in g["sparse"][i] for t in run]
                txt = "".join(t["text"] for t in new)
                if _nchars(txt) > _nchars(s["text"]) and not self.is_stock(txt):
                    self.counts["sparse_replaced"] += 1
                    out += [t for t in new if t["text"].strip()]
                else:
                    out.append(s)
            g["segs"] = out
            g["stage"] = "fill"
            g["fill_out"] = []
            fs = self.opts.get("fill")
            if fs and raw:
                self._queue_fill(g, raw, fs)
            return True
        if st == "fill":
            segs = sorted(g["segs"] + g["fill_out"], key=lambda s: (s["start"], s["end"]))
            self.segments += segs
            self.reg = None
            return True
        return False

    def _queue_fill(self, g, raw, fs):
        lo_r, hi_r = g["lo"], g["hi"]
        cov = [(int(s["start"] * SR), int(s["end"] * SR)) for s in g["segs"] if s["text"].strip()]
        unc = [[a, b] for a, b in raw if lo_r < b and hi_r > a and _ov(a, b, cov) < fs["cover"] * (b - a)]
        units = []
        for a, b in unc:
            if units and a - units[-1][1] < fs["join"] * SR and _ov(units[-1][1], a, cov) == 0:
                units[-1][1] = b
            else:
                units.append([a, b])
        self.counts["fill_units"] += len(units)
        pad = int(fs["pad"] * SR)
        for a, b in units:
            left = max([lo_r] + [e for s, e in cov if e <= a + SR // 10])
            right = min([hi_r] + [s for s, e in cov if s >= b - SR // 10])
            lo = max(a - pad, min(left, a), lo_r)
            hi = min(b + pad, max(right, b), hi_r)
            self.queue.append(_Run(lo, hi, "fill"))

    # ---- one decoded window -------------------------------------------------------------------------------------
    def feed(self, ids, stop, metrics=None):
        """as Seeker.feed, for the current run; segments go to the run (the region assembles them)"""
        r = self.run
        seek, end = self.pending
        self.pending = None
        TS0, eos = self.ts0, self.eos
        toks = [t for t in ids if t != eos]
        ists = [t >= TS0 for t in toks]
        single_end = ists[-2:] == [False, True]
        cons = [i + 1 for i in range(len(toks) - 1) if ists[i] and ists[i + 1]]
        tsec = lambda t: (seek + (t - TS0) * TS_STEP) / SR
        new, nxt, rule = [], None, None
        if stop is not None:
            self.counts["stop_" + stop] += 1
        if cons:
            slices = cons + ([len(toks)] if single_end and stop is None else [])
            last = 0
            for cur in slices:
                st = toks[last:cur]
                new.append(dict(start=tsec(st[0]), end=tsec(st[-1]), ids=st))
                last = cur
            if single_end and stop is None:
                nxt, rule = end, "single_end"
            else:
                nxt, rule = seek + (toks[last - 1] - TS0) * TS_STEP, "last_closed"
        else:
            tss = [t for t, b in zip(toks, ists) if b]
            if stop in ("loop", "empty"):
                nxt, rule = seek + SR, "no_closed_" + stop
            else:
                dur = (end - seek) / SR
                if tss and tss[-1] != TS0:
                    dur = (tss[-1] - TS0) * TS_STEP / SR
                new.append(dict(start=seek / SR, end=seek / SR + dur, ids=toks))
                nxt, rule = end, "no_pairs" if stop is None else "no_closed_limit"
        if stop is not None and nxt < seek + SR and nxt < end:
            nxt, rule = min(seek + SR, end), rule + "+1s"
        if nxt <= seek:
            self.counts["no_progress"] += 1
            nxt, rule = min(seek + SR, end), rule + "+noprog"
        for s in new:
            s["text"] = self.text(s["ids"])
            s["win"] = len(self.windows)
            if s["end"] > s["start"] or s["text"].strip():
                r.segs.append(s)
        self.counts["rule_" + rule.split("+")[0]] += 1
        tag = {"main": self.tag, "sparse": "S", "fill": "F"}[r.kind]
        self.windows.append(dict(tag=tag, start=seek / SR, end=end / SR, next=nxt / SR, stop=stop, rule=rule,
                                 tokens=len(ids), n_ts=sum(ists), cr=compression_ratio(self.text(ids)), **(metrics or {})))
        r.seek = nxt

    def run_all(self, ts_window, audio):
        """tests / offline scripts: decode every window (after the regions were added and close() was called)"""
        while True:
            w = self.next_window()
            if w is None:
                break
            ids, stop = ts_window(self.condition(w[0], w[1], audio[w[0]:w[1]]))
            self.feed(ids, stop)
        return self


# ---- tidy: the response's segments without time overlap (docs: serve.py, request field "tidy") -----------------------
TIDY_MIN = {"ja": 2, "en": 1}           # smallest duplicate that is dropped: ja characters / en words (normalised)


def tidy_units(text, lang):
    """the normalisation of the long-file scoring (docs/SERVER.md, Measurements): ja = characters after NFKC with every
    non-word character and _ removed; en = lower-case words after NFKC, split on every non-word character and _"""
    import re, unicodedata
    s = unicodedata.normalize("NFKC", text)
    if lang == "ja":
        return list(re.sub(r"[\W_]", "", s))
    return [w for w in re.split(r"[\W_]+", s.lower()) if w]


def tidy(segments, windows, lang, ndigits=3):
    """(new segment list, counts) for a long-path response; segments and windows as Seeker / SeekerX keep them
    (segment: start, end, ids, text, win; window: start, end, tag). Works on copies: the input lists and dicts are
    not changed, ids and text of a kept segment are never edited. Times are rounded to ndigits first (the response's
    resolution), so that the same rule applied to a saved response gives the same result.
      1. clamp: start and end limited to the segment's own window [start, end]; end >= start.
      2. duplicates: neighbours in the given order from different windows, at least one of them a recovery piece
         (tag S or F), overlapping in time after step 1: the recovery segment (the later one if both are) is dropped
         when its whole normalised text (tidy_units) is a suffix of the earlier segment's (it is the later one) or a
         prefix of the later segment's (it is the earlier one), at least TIDY_MIN[lang] units long.
      3. overlap: segments in (start, end) order; for neighbours a, b with b.start < a.end: a.end < b.end ->
         b.start = a.end; else (b ends inside a) a.end = b.start when b.start > a.start. The rest (b inside a and
         not starting after it: the same start and end, or b.start <= a.start after a's start was trimmed): a and b
         meet at the midpoint m of [a.start, b.end] (a.end = b.start = m: both keep a length and stay inside their
         windows); if even that is empty (b.end <= a.start), b becomes a point at a.end. Output: (start, end) order.
    counts: clamped (segments changed by step 1), dropped (step 2), trimmed (segments changed by step 3); split /
    point: how often step 3's last two cases occurred (included in trimmed)."""
    rd = lambda t: round(float(t), ndigits)
    rec = lambda s: windows[s["win"]].get("tag") in ("S", "F")
    cnt = dict(clamped=0, dropped=0, trimmed=0, split=0, point=0)
    segs = []
    for s in segments:                                       # 1. clamp
        w = windows[s["win"]]
        lo, hi = rd(w["start"]), rd(w["end"])
        a, b = rd(s["start"]), rd(s["end"])
        a2 = min(max(a, lo), hi)
        b2 = min(max(b, a2), hi)
        cnt["clamped"] += (a2, b2) != (a, b)
        segs.append(dict(s, start=a2, end=b2))
    ov = lambda a, b: b["start"] < a["end"] and a["start"] < b["end"]
    m = TIDY_MIN[lang]
    out = []
    for s in segs:                                           # 2. duplicates
        keep = True
        while out:
            a = out[-1]
            if a["win"] == s["win"] or not (rec(a) or rec(s)) or not ov(a, s):
                break
            if rec(s):                                       # the later one (also when both are recovery pieces)
                x, y = tidy_units(s["text"], lang), tidy_units(a["text"], lang)
                if m <= len(x) <= len(y) and y[len(y) - len(x):] == x:
                    keep = False
                    cnt["dropped"] += 1
                break
            x, y = tidy_units(a["text"], lang), tidy_units(s["text"], lang)
            if m <= len(x) <= len(y) and y[:len(x)] == x:
                out.pop()
                cnt["dropped"] += 1
                continue
            break
        if keep:
            out.append(s)
    out.sort(key=lambda s: (s["start"], s["end"]))           # 3. no overlap (stable: ties keep their order)
    changed = set()
    for i in range(1, len(out)):
        a, b = out[i - 1], out[i]
        if b["start"] >= a["end"]:
            continue
        if a["end"] < b["end"]:
            b["start"] = a["end"]
            changed.add(i)
        elif b["start"] > a["start"]:
            a["end"] = b["start"]
            changed.add(i - 1)
        elif b["end"] > a["start"]:                          # b inside a, not starting after it: split
            a["end"] = b["start"] = rd((a["start"] + b["end"]) / 2)
            changed.update((i - 1, i))
            cnt["split"] += 1
        else:                                                # b wholly before a's (trimmed) start: a point
            b["start"] = b["end"] = a["end"]
            changed.add(i)
            cnt["point"] += 1
    cnt["trimmed"] = len(changed)
    return out, cnt


# ---- output ----------------------------------------------------------------------------------------------------------
def full_text(segments):
    return "".join(s["text"] for s in segments).strip()


def api_segments(segments, windows=None, ndigits=3):
    """verbose_json segments, with the keys of the utterance path's segment plus "window", in this order: id, seek
    (start of the segment's window in 10-ms frames), start, end, text, tokens (ids incl. timestamp tokens),
    temperature (0.0: every window is one greedy timestamp-mode pass, decode_timestamps has no sampled pass),
    compression_ratio (of the window's whole text, the utterance path's formula; shared by the segments of a window,
    as openai-whisper does), window (index into the windows). avg_logprob / no_speech_prob are not given: the card
    returns token ids only. windows=None (older callers): the earlier keys id, start, end, text, tokens, window."""
    if windows is None:
        return [dict(id=i, start=round(s["start"], ndigits), end=round(s["end"], ndigits), text=s["text"],
                     tokens=s["ids"], window=s["win"]) for i, s in enumerate(segments)]
    out = []
    for i, s in enumerate(segments):
        w = windows[s["win"]]
        out.append(dict(id=i, seek=int(round(w["start"] * SR)) // 160, start=round(s["start"], ndigits),
                        end=round(s["end"], ndigits), text=s["text"], tokens=s["ids"], temperature=0.0,
                        compression_ratio=round(w["cr"], ndigits), window=s["win"]))
    return out


def _ts(t, sep):
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cue_text(t, vtt):
    """a cue's text that cannot end the cue or be read as a timing line or a tag: line breaks kept but no empty line
    (an empty line ends a cue), "-->" written as "->" (SRT) / "--&gt;" (WebVTT), and in WebVTT "<" as "&lt;" (a tag
    otherwise). "&" is left as it is (a WebVTT parser keeps an "&" that is not a character reference)."""
    t = "\n".join(x for x in t.replace("\r\n", "\n").replace("\r", "\n").split("\n") if x.strip())
    if vtt:
        return t.replace("<", "&lt;").replace("-->", "--&gt;")
    return t.replace("-->", "->")


def subtitles(segments, vtt):
    """SRT (vtt=False) or WebVTT text; segments with empty text are left out (cue numbers stay consecutive); cue text
    through cue_text()."""
    lines = ["WEBVTT", ""] if vtt else []
    k = 0
    for s in segments:
        t = cue_text(s["text"].strip(), vtt)
        if not t:
            continue
        k += 1
        if not vtt:
            lines.append(str(k))
        sep = "." if vtt else ","
        lines += [f"{_ts(s['start'], sep)} --> {_ts(max(s['end'], s['start']), sep)}", t, ""]
    return "\n".join(lines) + ("\n" if lines and lines[-1] != "" else "")
