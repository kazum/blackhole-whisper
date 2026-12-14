"""Whisper's timestamp rules on the card: reference, state transition and a bit-true integer model of the kernels.

No ttnn import (torch only inside ref_choice). Used by ts_offline.py (offline validation), by sram_whisper.py
(TS_RULES=card / shadow: the host's copy of the state, the fallback for undecided tokens) and by ts_test.py.
Design and validation: docs/TIMESTAMP_RULES.md.

Table space. The vocabulary table's columns are in ascending token id (keep list order), so every class of token is a
range of table indices (Cfg): text [0, eos), specials [eos, ts0) without <|notimestamps|> (nots), timestamps
[ts0, tse = ts0 + 1501) in time order; columns from tse on are padding (copies of column 0, never allowed).

Reference (decode_timestamps(), transformers' WhisperTimeStampLogitsProcessor) per token, with `out` = the table
indices chosen so far in this pass:
  (0) pads and <|notimestamps|> masked;
  (1) pairs: if out[-1] is a timestamp: if out[-2] is one too (or len(out) < 2) all timestamps are masked, else text;
  (2) monotonic: timestamps below the latest one L are masked, and below L + 1 unless (1) masked the text;
  (3) first token: only timestamps ts0 .. ts0 + max_init;
  (4) if logsumexp(log_softmax[allowed timestamps]) > max(log_softmax[allowed others]): only timestamps;
  argmax (first index on ties).
Equivalent choice (decided cases): rule (4) fires -> best allowed timestamp, else best allowed non-timestamp.
(If (4) does not fire with margin, T < X strictly, so the argmax over everything is the non-timestamp; if no
timestamp is allowed (4) cannot fire; if no non-timestamp is allowed it fires whenever a timestamp is.)

State (8 uint32 words, one DRAM page; written by the collector at the end of a step, read by every core at the start
of the next; the prompt trace copies state_init()):
  0 lo, 1 hi       allowed timestamp columns [lo, hi] (empty if lo > hi)
  2 flags          bit 0 text allowed, bit 1 specials allowed (never <|notimestamps|>)
  3 n              tokens chosen so far (saturates at 0xFFFF)
  4 last_is_ts     out[-1] is a timestamp
  5 pen_is_ts      out[-2] is a timestamp (raw; the rule's "pen" is n < 2 or this)
  6 L              latest timestamp column, NONE (0x7FFFFFFF) if none yet
  7 0              (spare)

Integer model (the kernels, vp_io.cpp VP_TSR; every quantity below is an exact function of the float32 bits):
  fix(bits)        float32 -> Q.20 signed, truncated toward zero; ok only for |x| < 1024 (biased exponent < 137)
  exp_neg(d)       d: Q.20 in [0, DLIM_Q) -> exp(-d) in Q.31 (<= 2^31): u = d log2(e) (Q.26), 2^-frac from a
                   129-entry table with linear interpolation, then >> integer part
  per core         best allowed non-timestamp (key, column), best allowed timestamp (key, column) = local max M,
                   S_c = (sum over allowed timestamps of exp_neg(fix(M) - fix(l)), terms with d >= DLIM_Q dropped,
                   64-bit) >> 10 (Q.21), range flag (an allowed timestamp with |l| >= 1024 or not finite)
  record           [nt key, ts key, nt column | (ts column - ts0) << 16 | range << 30 (| tag << 31), S_c]
  collector        X / T = global best non-timestamp / timestamp (ties: lower column), S = sum over the cores in
                   [tc0, tc1) of (S_c * exp_neg(fix(T) - fix(T_c))) >> 31 (Q.21, < 2^32), delta = fix(X) - fix(T);
                   lhs / rhs: delta <= 0: S vs exp_neg(-delta) >> 10; 0 < delta < DCUT_Q: (S exp_neg(delta)) >> 31 vs
                   2^21; delta >= DCUT_Q: no fire. undecided iff |lhs - rhs| <= rhs >> BAND; fire iff lhs > rhs + band.
"""
import math
import numpy as np

N_TS = 1501
NONE = 0x7FFFFFFF                        # (positive as int32: the host writes the state through an int32 tensor)
KEY_NONE = -(1 << 31)
M32 = 0xFFFFFFFF
# ---- constants shared with kernels/vp_io.cpp (ts_offline.py checks that the kernel source has the same values)
FQ = 20                                  # fraction bits of fix()
E_LIM = 137                              # fix() ok for biased exponents < E_LIM: |x| < 2^(E_LIM - 127) = 1024
DLIM_Q = 22 << FQ                        # exp terms with d >= 22 are dropped (e^-22 = 2.8e-10; k = floor(u) <= 31)
DCUT_Q = 8 << FQ                         # delta = X - T >= 8: S <= 1501 < e^8 (1 - 2^-8): no fire, no compare
LOG2E_Q31 = 3098164009                   # round(log2(e) * 2^31)
TAB_BITS = 7                             # 2^-f table: 128 intervals of f in [0, 1)
SUM_SHIFT = 10                           # per-core sum Q.31 -> S_c Q.21
BAND = 10                                # undecided band: |lhs - rhs| <= rhs * 2^-BAND
EXP2T = [int(math.floor(2.0 ** 31 * 2.0 ** (-j / 2 ** TAB_BITS) + 0.5)) for j in range(2 ** TAB_BITS + 1)]
# ring record flags (word 0 bits 16 ..): the collector's verdict for the host
F_UNDEC, F_FIRED, F_RANGE, F_EMPTY = 1, 2, 4, 8


class Cfg:
    """Table indices of one language's table: eos = <|endoftext|>, nots = <|notimestamps|>, ts0 = <|0.00|>."""

    def __init__(self, eos, nots, ts0, max_init=50, n_ts=N_TS):
        self.eos, self.nots, self.ts0, self.max_init = int(eos), int(nots), int(ts0), int(max_init)
        self.tse = self.ts0 + n_ts
        assert self.eos < self.nots < self.ts0 and self.nots + 1 == self.ts0, (eos, nots, ts0)
        assert self.tse < 1 << 16 and n_ts <= 1 << 11

    @classmethod
    def from_cols(cls, cols, n_valid, eos_id, nots_id, max_init):
        """cols: token id of every table column (incl. pads after n_valid). Checks the class ranges."""
        c = [int(t) for t in cols[:n_valid]]
        assert all(a < b for a, b in zip(c, c[1:])), "table columns not in ascending token id"
        eos, nots = c.index(eos_id), c.index(nots_id)
        ts0 = c.index(nots_id + 1)
        assert c[ts0:] == list(range(nots_id + 1, nots_id + 1 + N_TS)), "timestamps are not the last 1501 columns"
        assert all(t < eos_id for t in c[:eos]) and all(eos_id <= t < nots_id + 1 for t in c[eos:ts0])
        return cls(eos, nots, ts0, max_init)


# ---- state ----------------------------------------------------------------------------------------------------------
def state_init(cfg):
    return [cfg.ts0, min(cfg.ts0 + cfg.max_init, cfg.tse - 1), 0, 0, 0, 0, NONE, 0]


def _allowed_words(cfg, n, last, pen_raw, L):
    pen = n < 2 or bool(pen_raw)
    if n == 0:
        return [cfg.ts0, min(cfg.ts0 + cfg.max_init, cfg.tse - 1), 0]
    if last and pen:
        lo, hi = 1, 0                                            # no timestamp
    else:
        lo = cfg.ts0 if L == NONE else (L if last and not pen else L + 1)
        hi = cfg.tse - 1
    text = 0 if (last and not pen) else 1
    return [lo, hi, text | 2]


def transition(cfg, st, i):
    """State after choosing table column i (the collector's and the host's function; vp_io.cpp ts_next())."""
    n, last, L = st[3], st[4], st[6]
    is_ts = 1 if cfg.ts0 <= i < cfg.tse else 0
    n1 = n + 1 if n < 0xFFFF else n
    L1 = i if is_ts else L
    return _allowed_words(cfg, n1, is_ts, last, L1) + [n1, is_ts, last, L1, 0]


def state_of(cfg, hist):
    """State before choosing out[len(hist)] given the table indices chosen so far."""
    st = state_init(cfg)
    for i in hist:
        st = transition(cfg, st, i)
    return st


def allowed(cfg, st):
    """(ts range [tlo, thi) clipped to the timestamp columns, text allowed, specials allowed) as the cores use it."""
    lo, hi, fl = st[0], st[1], st[2]
    tlo, thi = (0, 0) if lo > hi else (max(lo, cfg.ts0), min(hi + 1, cfg.tse))
    if thi < tlo:
        thi = tlo
    return tlo, thi, bool(fl & 1), bool(fl & 2)


# ---- reference (float) --------------------------------------------------------------------------------------------
def ref_choice(lg, cfg, hist, pad_from=None):
    """decode_timestamps()'s per-token rule, line by line, in table-index space. lg: torch float32 [n] (whole table
    incl. pads), hist: table indices chosen so far. Returns (index or None for 'empty', fired)."""
    import torch
    n = lg.shape[0]
    idx = torch.arange(n)
    pad = idx >= (cfg.tse if pad_from is None else pad_from)
    is_ts = (idx >= cfg.ts0) & ~pad
    below_eos = (idx < cfg.eos) | pad                            # (pads are copies of a text column)
    nots = idx == cfg.nots
    late_first = is_ts & (idx > cfg.ts0 + cfg.max_init)
    lg = lg.clone().float()
    lg[pad] = float("-inf")
    lg[nots] = float("-inf")
    out = list(hist)
    tsq = lambda i: cfg.ts0 <= i < cfg.tse
    last = len(out) >= 1 and tsq(out[-1])
    pen = len(out) < 2 or tsq(out[-2])
    if last:
        lg[is_ts if pen else below_eos] = float("-inf")
    ts = [t for t in out if tsq(t)]
    if ts:
        lg[is_ts & (idx < (ts[-1] if last and not pen else ts[-1] + 1))] = float("-inf")
    if not out:
        lg[~is_ts | late_first] = float("-inf")
    if not bool(torch.isfinite(lg).any()):
        return None, False
    lp = torch.log_softmax(lg, -1)
    fired = bool(lp[is_ts].logsumexp(-1) > lp[~is_ts].max())
    if fired:
        lg[~is_ts] = float("-inf")
    return int(lg.argmax()), fired


def margin64(ts_allowed, X):
    """Exact (float64) margin of rule (4): logsumexp(allowed timestamp logits) - best allowed other logit."""
    v = np.asarray(ts_allowed, dtype=np.float64)
    if len(v) == 0:
        return -math.inf
    if X is None:
        return math.inf
    m = v.max()
    return float(m + np.log(np.exp(v - m).sum()) - X)


# ---- integer primitives -------------------------------------------------------------------------------------------
def f2b(x):
    """float32 value -> IEEE bits (uint32 int)."""
    return int(np.asarray(x, dtype=np.float32).view(np.uint32))


def b2f(b):
    return float(np.asarray(b & M32, dtype=np.uint32).view(np.float32))


def key_of(b):
    """vp_io.cpp key_of: bits -> int32 ordering like the float (-0 = +0)."""
    return -(b & 0x7FFFFFFF) if b & 0x80000000 else b


def bits_of_key(k):
    return k if k >= 0 else (0x80000000 | (-k))


def fix(b):
    """vp_io.cpp ts_fix: (Q.20 value truncated toward zero, ok)."""
    e = (b >> 23) & 0xFF
    m7 = (((b << 9) & M32) >> 2) | 0x40000000
    sh = (E_LIM - e) & M32
    v = m7 >> (sh if sh < 31 else 31)
    x = -v if b >> 31 else v
    return x, e < E_LIM


def exp_neg(d):
    """vp_io.cpp ts_exp: d (Q.20, 0 <= d < DLIM_Q) -> exp(-d) Q.31."""
    assert 0 <= d < DLIM_Q
    u = ((d << 7) * LOG2E_Q31) >> 32                    # Q.26
    k = u >> 26
    f = u & ((1 << 26) - 1)
    j = f >> (26 - TAB_BITS)
    r = f & ((1 << (26 - TAB_BITS)) - 1)
    a, b = EXP2T[j], EXP2T[j + 1]
    t = a - (((a - b) * (r << (32 - (26 - TAB_BITS)))) >> 32)
    return t >> k


def fix_np(b):
    b = np.asarray(b, dtype=np.uint64) & M32
    e = (b >> np.uint64(23)) & np.uint64(0xFF)
    m7 = (((b << np.uint64(9)) & np.uint64(M32)) >> np.uint64(2)) | np.uint64(0x40000000)
    sh = (np.uint64(E_LIM) - e) & np.uint64(M32)
    sh = np.minimum(sh, np.uint64(31))
    v = (m7 >> sh).astype(np.int64)
    return np.where((b >> np.uint64(31)) != 0, -v, v), e < E_LIM


_T = np.array(EXP2T, dtype=np.uint64)


def exp_neg_np(d):
    d = np.asarray(d, dtype=np.uint64)
    u = ((d << np.uint64(7)) * np.uint64(LOG2E_Q31)) >> np.uint64(32)
    k = u >> np.uint64(26)
    f = u & np.uint64((1 << 26) - 1)
    j = (f >> np.uint64(26 - TAB_BITS)).astype(np.int64)
    r = f & np.uint64((1 << (26 - TAB_BITS)) - 1)
    a, b = _T[j], _T[j + 1]
    t = a - (((a - b) * (r << np.uint64(32 - (26 - TAB_BITS)))) >> np.uint64(32))
    return t >> k


# ---- kernels --------------------------------------------------------------------------------------------------------
def core_record(cfg, st, cols, bits):
    """One core of the vocabulary program in timestamp mode. cols: ascending table indices this core scans (resident
    part, then streamed part: ascending), bits: uint32 logits of those columns (numpy). Returns the 4 record words
    (without the VP_REC=2 tag)."""
    cols = np.asarray(cols, dtype=np.int64)
    bits = np.asarray(bits, dtype=np.uint64) & M32
    keys = np.where(bits & 0x80000000, -(bits & 0x7FFFFFFF).astype(np.int64), bits.astype(np.int64))
    tlo, thi, text, spec = allowed(cfg, st)
    ntm = np.zeros(len(cols), dtype=bool)
    if text:
        ntm |= cols < cfg.eos
    if spec:
        ntm |= (cols >= cfg.eos) & (cols < cfg.ts0) & (cols != cfg.nots)
    tsm = (cols >= tlo) & (cols < thi)
    nb, nbi, tb, tbi = KEY_NONE, 0, KEY_NONE, 0
    if ntm.any():
        k = keys[ntm]
        j = int(np.argmax(k))                                    # first maximum = lowest column (ascending)
        nb, nbi = int(k[j]), int(cols[ntm][j])
    sc, rfl = 0, 0
    if tsm.any():
        k = keys[tsm]
        j = int(np.argmax(k))
        tb, tbi = int(k[j]), int(cols[tsm][j])
        mx, ok = fix(bits_of_key(tb))
        if not ok:
            rfl = 1
        else:
            x, okx = fix_np(bits[tsm])
            if not okx.all():
                rfl = 1
            d = mx - x[okx]
            assert (d >= 0).all()
            d = d[d < DLIM_Q]
            acc = int(exp_neg_np(d).sum(dtype=np.uint64))
            sc = acc >> SUM_SHIFT
            assert sc <= M32
    w2 = (nbi & 0xFFFF) | (((tbi - cfg.ts0) & 0x7FF) << 16 if tb != KEY_NONE else 0) | (rfl << 30)
    return [nb & M32, tb & M32, w2, sc]


def s32(w):
    return w - (1 << 32) if w & 0x80000000 else w


def collector(cfg, st, recs, tc=None, band=BAND):
    """The collector: recs = record words of every core (index order; its own included), tc = (tc0, tc1) cores that
    can hold timestamp columns (default all). Returns (choice, flags, next state, diagnostics)."""
    nb, nbi, tb, tbi, rf = KEY_NONE, 0, KEY_NONE, 0, 0
    for w in recs:
        k, kt, w2 = s32(w[0]), s32(w[1]), w[2]
        i, it = w2 & 0xFFFF, cfg.ts0 + ((w2 >> 16) & 0x7FF)
        if k > nb or (k == nb and i < nbi):
            nb, nbi = k, i
        if kt > tb or (kt == tb and it < tbi):
            tb, tbi = kt, it
        rf |= (w2 >> 30) & 1
    tc0, tc1 = tc if tc is not None else (0, len(recs))
    S, tf = 0, 0
    if tb != KEY_NONE:
        tf, ok = fix(bits_of_key(tb))
        if not ok:
            rf = 1
        else:
            for w in recs[tc0:tc1]:
                kt = s32(w[1])
                if kt == KEY_NONE:
                    continue
                xc, okc = fix(bits_of_key(kt))
                if not okc:
                    rf = 1
                    continue
                d = tf - xc
                if d < DLIM_Q:
                    S += (w[3] * exp_neg(d)) >> 31
            assert S <= M32
    flags, fire, dg = 0, 0, dict(S=S)
    if rf:
        flags |= F_UNDEC | F_RANGE
    if tb == KEY_NONE and nb == KEY_NONE:
        flags |= F_UNDEC | F_EMPTY
        ch = 0
    else:
        if tb == KEY_NONE:
            fire = 0
        elif nb == KEY_NONE:
            fire = 1
        else:
            xf, okx = fix(bits_of_key(nb))
            if not okx:
                flags |= F_UNDEC | F_RANGE
            delta = xf - tf
            if not -(1 << 31) <= delta < 1 << 31:            # (cannot happen with both in range; int32 in the kernel)
                delta = s32(delta & M32)
            lhs = rhs = None
            if delta <= 0:
                lhs = S
                rhs = exp_neg(-delta) >> SUM_SHIFT if -delta < DLIM_Q else 0
            elif delta < DCUT_Q:
                lhs = (S * exp_neg(delta)) >> 31
                rhs = 1 << 21
            if lhs is None:
                fire = 0
            else:
                b = rhs >> band
                if lhs > rhs + b:
                    fire = 1
                elif lhs + b < rhs:
                    fire = 0
                else:
                    flags |= F_UNDEC
                    fire = 1 if lhs > rhs else 0
            dg.update(lhs=lhs, rhs=rhs, delta=delta)
        ch = tbi if fire else nbi
        if fire:
            flags |= F_FIRED
    return ch, flags, transition(cfg, st, ch), dg


def card_margin(dg):
    """ln(lhs / rhs) of the collector's comparison (None if it did not compare)."""
    if dg.get("lhs") is None:
        return None
    if dg["rhs"] == 0:
        return math.inf
    if dg["lhs"] == 0:
        return -math.inf
    return math.log(dg["lhs"] / dg["rhs"])


# ---- table layout (vocab_prog.py, computed without a device) --------------------------------------------------------
def vp_layout(n_valid, ta, tr, tail=2, cap=31, ncol=10, gx=10, gy=10, att_y0=8, a_fast=5, a=None):
    """Column ranges per core of VocabProg.table() + program(): [spare column cores x ncol] + [grid cores, row major
    (y outer)], each a list of (c0, c1) in scan order (resident, then streamed). ta / tr as VocabProg.role() returns
    them (ja: 2 / 3, en: 5 / 3 with the default VP_ROLE=2 and DL_BIAS5), cap = spare-column capacity (31 with the
    default arena: (1,392,640 - 4,096) // 43,520). Checked against the device's VocabProg.col_ranges() by ts_test.py shadow."""
    nt = -(-n_valid // 32)
    ngrid = gx * gy
    natt = gx * (gy - att_y0)
    b_t = tr * (ngrid - natt) + ta * natt
    if a is None:
        rest = max(nt - b_t, 0)
        a = min(cap, -(-rest // ncol))
        if rest - a_fast * ncol <= ngrid:
            a = min(a, a_fast)
    a = max(1, min(a, cap))
    a_t = a * ncol
    s_t = max(0, nt - a_t - b_t)
    cores = [[(i * a * 32, (i + 1) * a * 32)] for i in range(ncol)]
    grid = [(x, y) for y in range(gy) for x in range(gx)]
    t0 = a_t
    res = []
    for x, y in grid:
        nr = ta if y >= att_y0 else tr
        res.append((t0, nr))
        t0 += nr
    ns = [0] * ngrid
    if s_t:
        base, extra = divmod(s_t, ngrid)
        for i in range(min(ngrid, s_t)):
            ns[i] = base + (i < extra)
    colt = a_t + b_t
    for g, (t0, nr) in enumerate(res):
        r = [(t0 * 32, (t0 + nr) * 32)] if nr else []
        if ns[g]:
            r.append((colt * 32, (colt + ns[g]) * 32))
            colt += ns[g]
        cores.append(r)
    return dict(a=a, a_t=a_t, b_t=b_t, s_t=s_t, cores=cores)


def ts_hull(cores, cfg):
    """(tc0, tc1): the cores whose columns meet [ts0, tse)."""
    hit = [i for i, rs in enumerate(cores) if any(c0 < cfg.tse and c1 > cfg.ts0 for c0, c1 in rs)]
    return (min(hit), max(hit) + 1) if hit else (0, 0)


LAYOUT = dict(ja=dict(n_valid=9240, ta=2, tr=3), en=dict(n_valid=44283, ta=5, tr=3))


def core_cols(cores, n_valid):
    """Per core: numpy array of its valid table columns in scan order."""
    out = []
    for rs in cores:
        c = [np.arange(c0, min(c1, n_valid)) for c0, c1 in rs if c0 < n_valid]
        out.append(np.concatenate(c) if c else np.zeros(0, dtype=np.int64))
    return out


def card_step(cfg, st, lg_bits, cores_cols, tc, band=BAND):
    """The whole program on a full table of logits (uint32 bits [n]): every core's record, then the collector."""
    recs = [core_record(cfg, st, cc, lg_bits[cc]) for cc in cores_cols]
    return collector(cfg, st, recs, tc, band)
