"""Offline validation of the timestamp rules' integer model (ts_rules.py, docs/TIMESTAMP_RULES.md); no device.
  python3 ts_offline.py [consts] [prims] [synth] [n_synth=3000] [real=<file.npz>[,<file.npz>...]]
      [splits=real,tile,rand,one] [limit=<tokens>]          (no part given: consts prims synth)
Parts:
  consts  the kernel source (kernels/vp_io.cpp, VP_TSR) has the model's constants and table
  prims   fix() / exp_neg() against exact arithmetic (exp_neg exhaustively over its whole input range), scalar = numpy
  synth   adversarial cases on a synthetic table (margins at a few ulp of the threshold, equal timestamps, a single
          allowed timestamp, extreme magnitudes, out-of-range values, empty sets, the first token), every core of the
          program modelled (non-timestamp columns included), against ref_choice() (torch float32, the host's rule)
          and the exact decision
  real    logits recorded on the device by `ts_test.py record --npz <file>` (host-driven passes): replays the state,
          checks it against the recorded one, runs the model with the program's column split of the table
          (vp_layout, for the default Japanese / English tables) and three other splits, and compares, for every token,
          the model's decision with the exact float64 decision and the host's choice; undecided tokens for bands
          2^-8 .. 2^-14; the model's error |ln(lhs / rhs) - margin64|
Every decided token whose choice differs from the reference is printed as BUG; the expected count is 0. About a
minute with 8 threads (prims: 23 M exp_neg inputs)."""
import math, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ts_rules as R

BANDS = (8, 9, 10, 11, 12, 13, 14)
bugs = []


def bug(msg):
    bugs.append(msg)
    if len(bugs) <= 30:
        print("BUG", msg, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def consts():
    src = open(os.path.join(HERE, "kernels", "vp_io.cpp")).read()
    want = dict(TS_FQ=R.FQ, TS_ELIM=R.E_LIM, TS_DLIM=R.DLIM_Q, TS_DCUT=R.DCUT_Q, TS_LOG2E=R.LOG2E_Q31,
                TS_TABB=R.TAB_BITS, TS_SUMSH=R.SUM_SHIFT, TS_BAND=R.BAND)
    for k, v in want.items():
        m = re.search(rf"constexpr uint32_t {k} = ([^;]+);", src)
        assert m, k
        got = eval(m.group(1).replace("u", "").replace("<<", "<<"))
        assert got == v, (k, got, v)
    m = re.search(r"TS_EXP2T\[\d+\] = \{([^}]*)\}", src)
    tab = [int(x.strip().rstrip("u")) for x in m.group(1).split(",") if x.strip()]
    assert tab == R.EXP2T, "table differs"
    print(f"CONSTS kernel source = model: {', '.join(f'{k}={v}' for k, v in want.items())}, table of {len(tab)} entries", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def prims():
    t0 = time.time()
    # exp_neg over every input [0, DLIM_Q)
    worst_rel, worst_abs, worst_rel_d, over = 0.0, 0.0, 0, 0
    step = 1 << 22
    prev_last = None
    mono_bad = 0
    for s in range(0, R.DLIM_Q, step):
        d = np.arange(s, min(s + step, R.DLIM_Q), dtype=np.uint64)
        v = R.exp_neg_np(d).astype(np.float64)
        ex = np.exp(-d.astype(np.float64) / 2.0 ** R.FQ) * 2.0 ** 31
        err = v - ex
        a = np.abs(err).max()
        worst_abs = max(worst_abs, a)
        big = ex >= 2.0 ** 21                                     # values >= 2^-10: relative error
        rel = np.abs(err[big]) / ex[big]
        if len(rel) and rel.max() > worst_rel:
            worst_rel = float(rel.max())
            worst_rel_d = int(d[big][np.argmax(rel)])
        over += int((err > 0).sum())
        dv = np.diff(v)
        mono_bad += int((dv > 0).sum()) + (0 if prev_last is None or v[0] <= prev_last else 1)
        prev_last = v[-1]
    print(f"EXP exp_neg over all {R.DLIM_Q} inputs: max |error| {worst_abs:.3f} units of 2^-31 (absolute), max relative error "
          f"{worst_rel:.3e} = 2^{math.log2(worst_rel):.2f} (values >= 2^-10, at d = {worst_rel_d / 2 ** R.FQ:.6f}); "
          f"above exact at {over} inputs; non-increasing: {'yes' if mono_bad == 0 else f'NO ({mono_bad})'}; {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(1)
    d = rng.integers(0, R.DLIM_Q, 20000)
    assert all(R.exp_neg(int(x)) == int(y) for x, y in zip(d, R.exp_neg_np(d))), "scalar != numpy exp_neg"
    # fix: random bits of every exponent below E_LIM, the edges, both signs
    b = np.concatenate([rng.integers(0, 1 << 32, 400000, dtype=np.uint64),
                        np.array([0, 0x80000000, 0x3F800000, 0xBF800000, 0x447FFFFF, 0xC47FFFFF, 0x44800000, 0xC4800000,
                                  0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x35800000, 0x35FFFFFF], dtype=np.uint64)])
    x, ok = R.fix_np(b)
    f = b.astype(np.uint32).view(np.float32).astype(np.float64)
    fin = np.isfinite(f) & ok
    ex = np.trunc(f[fin] * 2.0 ** R.FQ)
    assert (x[fin] == ex).all(), "fix != trunc(x * 2^20)"
    assert (ok == (((b >> np.uint64(23)) & np.uint64(0xFF)) < R.E_LIM)).all()
    assert not ok[np.abs(np.where(np.isfinite(f), f, 1e9)) >= 1024].any()
    assert all(R.fix(int(v)) == (int(xx), bool(o)) for v, xx, o in zip(b[:20000], x[:20000], ok[:20000])), "scalar != numpy fix"
    srt = np.argsort(f[fin], kind="stable")
    assert (np.diff(x[fin][srt]) >= 0).all(), "fix not monotonic"
    print(f"FIX fix() = trunc(x * 2^20) on {int(fin.sum())} finite in-range values, monotonic, ok <=> |x| < 1024; scalar = numpy", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def split_cores(kind, cfg, n_valid, rng):
    """Per core: its ts columns (only those matter for the model's sum; the non-timestamp best is exact)."""
    if kind == "real":
        lay = R.vp_layout(**R.LAYOUT[LANG])          # (only reached for the default tables, see real())
        cc = R.core_cols(lay["cores"], n_valid)
    elif kind == "tile":
        cc = [np.arange(c, min(c + 32, n_valid)) for c in range(0, n_valid, 32)]
    elif kind == "one":
        cc = [np.arange(cfg.ts0, cfg.tse)]
    else:                                                        # random contiguous pieces of 1 .. 400 columns
        cuts, c = [cfg.ts0], cfg.ts0
        while c < cfg.tse:
            c = min(cfg.tse, c + int(rng.integers(1, 400)))
            cuts.append(c)
        cc = [np.arange(a, b) for a, b in zip(cuts, cuts[1:])]
    out = [c[(c >= cfg.ts0) & (c < cfg.tse)] for c in cc]
    return [c for c in out if len(c)]


LANG = "ja"


def real(path, limit=None, kinds=("real", "tile", "rand", "one")):
    global LANG
    name = os.path.basename(path)
    if not os.path.exists(path):
        print(f"REAL {name}: {path} missing", flush=True)
        return
    z = dict(np.load(path))                                     # (an NpzFile reads the array again at every access)
    cfg = R.Cfg(int(z["eos_idx"]), int(z["nots_idx"]), int(z["ts0_idx"]), int(z["max_init_ts"]))
    n_table = int(z["n_table"])
    pads = np.asarray(z["pad_cols"])
    if pads.dtype == bool:                                       # (a mask over the table)
        pads = np.nonzero(pads)[0]
    n_valid = int(pads.min()) if len(pads) else n_table
    assert cfg.tse == n_valid, (cfg.tse, n_valid)
    LANG = "en" if n_valid > 20000 else "ja"
    if R.LAYOUT[LANG]["n_valid"] != n_valid:                    # not one of the default tables: no program layout
        kinds = tuple(k for k in kinds if k != "real")
        LANG = None
    lay = R.vp_layout(**R.LAYOUT["en" if n_valid > 20000 else "ja"])
    tc_real = R.ts_hull(lay["cores"], cfg)
    ts_bits = z["ts"].view(np.uint32)
    T = len(z["chosen"]) if limit is None else min(limit, len(z["chosen"]))
    rng = np.random.default_rng(7)
    # 1. replay the state per pass and check it against the recorded one
    st, sts, hist_bad, win = None, [], 0, None
    for t in range(T):
        if z["window"][t] != win or z["n_out"][t] == 0:
            assert z["n_out"][t] == 0, (t, z["n_out"][t])
            st, win, last_ts = R.state_init(cfg), z["window"][t], -1
        n, last, pen = int(z["n_out"][t]), bool(z["last_is_ts"][t]), bool(z["pen_is_ts"][t])
        L = int(z["last_ts"][t])
        if (st[3], bool(st[4]), bool(st[5]), (-1 if st[6] == R.NONE else st[6])) != (n, last, pen, L):
            hist_bad += 1
        sts.append(st)
        c = int(z["chosen"][t])
        if c >= 0:
            st = R.transition(cfg, st, c)
    print(f"REAL {name}: {T} tokens, {len(set(z['window'].tolist()))} windows, table {LANG} (n_valid {n_valid}, ts {cfg.ts0}..{cfg.tse - 1}); "
          f"replayed state = recorded state on {T - hist_bad}/{T}"
          + (f"; program split: {len(lay['cores'])} cores, timestamp columns on cores {tc_real[0]}..{tc_real[1] - 1} (max "
             f"{max(len(c) for c in split_cores('real', cfg, n_valid, rng))} per core)" if LANG else "; not a default table: no program split"),
          flush=True)
    if hist_bad:
        bug(f"{name}: replayed state differs from the recorded state at {hist_bad} tokens")
    # 2. per split: records, collector, comparison
    for kind in kinds:
        t0 = time.time()
        und = {b: 0 for b in BANDS}
        n_dec = {b: 0 for b in BANDS}
        diff_saved = {b: 0 for b in BANDS}
        diff_exact = {b: 0 for b in BANDS}
        guess_wrong = {b: 0 for b in BANDS}
        err_max, m64_bad, n_cmp, rng_fl, empty = 0.0, 0, 0, 0, 0
        err_near, n_near = 0.0, 0                                # comparisons with |margin| < 2^-4 (where it matters)
        fixed_split = split_cores(kind, cfg, n_valid, rng) if kind != "rand" else None
        for t in range(T):
            st = sts[t]
            tlo, thi, text, spec = R.allowed(cfg, st)
            cand = []
            if text:
                cand.append((R.key_of(R.f2b(z["text_max"][t])), int(z["text_arg"][t])))
            if spec:
                cand.append((R.key_of(R.f2b(z["eos_max"][t])), int(z["eos_arg"][t])))
            nb, nbi = R.KEY_NONE, 0
            for k, i in cand:
                if k > nb or (k == nb and i < nbi):
                    nb, nbi = k, i
            recs = [[nb & R.M32, R.KEY_NONE & R.M32, nbi & 0xFFFF, 0]]
            split = fixed_split if fixed_split is not None else split_cores("rand", cfg, n_valid, rng)
            for cc in split:
                recs.append(R.core_record(cfg, st, cc, ts_bits[t, cc - cfg.ts0]))
            ch, fl, _, dg = R.collector(cfg, st, recs, (1, len(recs)), band=BANDS[0])
            # exact float64 margin and choice
            al = np.arange(tlo, thi)
            X = R.b2f(R.bits_of_key(nb)) if nb != R.KEY_NONE else None
            m64 = R.margin64(z["ts"][t, al - cfg.ts0], X)
            if math.isfinite(z["d64"][t]) or math.isfinite(m64):
                if not (abs(m64 - float(z["d64"][t])) < 1e-9 or m64 == float(z["d64"][t])):
                    m64_bad += 1
            tbest = int(al[np.argmax(R.key_of_np(ts_bits[t, al - cfg.ts0]))]) if len(al) else None
            ch64 = tbest if m64 > 0 else (nbi if nb != R.KEY_NONE else None)
            saved = int(z["chosen"][t])
            if fl & R.F_RANGE:
                rng_fl += 1
            if fl & R.F_EMPTY:
                empty += 1
            cm = R.card_margin(dg)
            if cm is not None and math.isfinite(cm) and math.isfinite(m64):
                err_max = max(err_max, abs(cm - m64))
                n_cmp += 1
                if abs(m64) < 2.0 ** -4:
                    err_near = max(err_near, abs(cm - m64))
                    n_near += 1
            g_t, g_n = dg_t(recs, cfg), best_nt(recs)
            assert ch == (g_t if fl & R.F_FIRED else g_n) or fl & R.F_EMPTY
            for b in BANDS:
                # the collector's verdict with band 2^-b (the records and S do not depend on the band)
                u = bool(fl & (R.F_RANGE | R.F_EMPTY))
                lhs, rhs = dg.get("lhs"), dg.get("rhs")
                fire = 1 if (fl & R.F_FIRED) else 0
                if lhs is not None:
                    bb = rhs >> b
                    if lhs > rhs + bb:
                        fire = 1
                    elif lhs + bb < rhs:
                        fire = 0
                    else:
                        u, fire = True, int(lhs > rhs)
                chb = g_t if fire else g_n
                if u:
                    und[b] += 1
                    guess_wrong[b] += chb != saved
                    continue
                n_dec[b] += 1
                if chb != saved:
                    diff_saved[b] += 1
                    if b == R.BAND:
                        bug(f"{name} {kind} token {t}: model {chb} (fire {fire}) != recorded {saved}, m64 {m64:.3e}, dg {dg}")
                if chb != ch64:
                    diff_exact[b] += 1
        print(f"REAL {name} split={kind}: tokens {T}, exact margin recomputed = recorded d64 except {m64_bad}; "
              f"card error |ln(lhs/rhs) - m64|: max {err_max:.3e} over all {n_cmp} comparisons (far from the threshold rhs is "
              f"small and coarse: harmless), max {err_near:.3e} (2^{math.log2(err_near) if err_near else -99:.2f}) over the {n_near} "
              f"with |m64| < 2^-4; "
              f"range flags {rng_fl}, empty {empty}; {time.time() - t0:.0f} s", flush=True)
        for b in BANDS:
            print(f"   band 2^-{b}: undecided {und[b]} (guess != host {guess_wrong[b]}), decided {n_dec[b]}: != recorded host choice "
                  f"{diff_saved[b]}, != exact float64 choice {diff_exact[b]}", flush=True)


def dg_t(recs, cfg):
    """Best allowed timestamp column of the records (the collector's tbi)."""
    tb, tbi = R.KEY_NONE, 0
    for w in recs:
        kt, it = R.s32(w[1]), cfg.ts0 + ((w[2] >> 16) & 0x7FF)
        if kt > tb or (kt == tb and it < tbi):
            tb, tbi = kt, it
    return tbi


def best_nt(recs):
    """Best allowed non-timestamp column of the records (the collector's nbi)."""
    nb, nbi = R.KEY_NONE, 0
    for w in recs:
        k, i = R.s32(w[0]), w[2] & 0xFFFF
        if k > nb or (k == nb and i < nbi):
            nb, nbi = k, i
    return nbi


# ---------------------------------------------------------------------------------------------------------------------
def synth(ncase):
    import torch
    torch.set_num_threads(8)
    rng = np.random.default_rng(11)
    cfg = R.Cfg(100, 110, 111, 50)
    n_valid, n = cfg.tse, cfg.tse + 20                           # 20 pad columns
    splits = {"tile": [np.arange(c, min(c + 32, n_valid)) for c in range(0, n_valid, 32)]}
    cuts = sorted(set([0, n_valid] + list(rng.integers(1, n_valid, 40))))
    splits["rand"] = [np.arange(a, b) for a, b in zip(cuts, cuts[1:])]
    lay_en = R.vp_layout(n_valid, ta=5, tr=3, a=1)              # (small table on the real core grid)
    splits["grid"] = R.core_cols(lay_en["cores"], n_valid)
    stats = dict(cases=0, decided=0, undecided=0, ref_fired=0, range=0, empty=0, ulp_cases=0, exact_diff=0, near=0,
                 err_near=0.0, undecided_far=0)
    kinds = {}
    f32 = lambda v: float(np.float32(v))

    def hist_state(kind):
        """(hist, state) of some kind."""
        if kind == "first":
            return []
        if kind == "after_text":
            L = int(rng.integers(cfg.ts0, cfg.tse - 5))
            return [L, 5, 7]
        if kind == "open":                                       # last = ts, pen = text: text masked, ts from L
            L = int(rng.integers(cfg.ts0, cfg.tse - 5))
            return [cfg.ts0, 5, L]
        if kind == "closed":                                     # last two ts: no ts allowed
            L = int(rng.integers(cfg.ts0 + 1, cfg.tse - 5))
            return [cfg.ts0, 5, L - 1, L]
        if kind == "single":                                     # only the last timestamp allowed
            return [cfg.ts0, 5, cfg.tse - 2, 6]
        if kind == "late":                                       # L = last timestamp: none allowed after text
            return [cfg.ts0, 5, cfg.tse - 1, 7]
        return [5]

    def run(lg, hist, kind, split="tile", st=None):
        st = R.state_of(cfg, hist) if st is None else st
        bits = lg.astype(np.float32).view(np.uint32).astype(np.uint64)
        cores = splits[split]
        tc = R.ts_hull([[(int(c[0]), int(c[-1]) + 1)] if len(c) else [] for c in cores], cfg)
        ch, fl, nst, dg = R.card_step(cfg, st, bits, cores, tc)
        assert nst == R.transition(cfg, st, ch)
        # exact margin (float64) on the allowed sets
        tlo, thi, text, spec = R.allowed(cfg, st)
        ntc = [i for i in range(cfg.ts0) if (text and i < cfg.eos) or (spec and cfg.eos <= i and i != cfg.nots)]
        with np.errstate(invalid="ignore", over="ignore"):
            X = float(np.max(lg[ntc].astype(np.float64))) if ntc else None
            m64 = R.margin64(lg[tlo:thi], X) if np.isfinite(lg[:n_valid]).all() else float("nan")
        cm = R.card_margin(dg)
        if cm is not None and math.isfinite(m64) and abs(m64) < 2.0 ** -4 and math.isfinite(cm):
            stats["near"] += 1
            stats["err_near"] = max(stats["err_near"], abs(cm - m64))
        ref, fired = R.ref_choice(torch.from_numpy(lg.astype(np.float32)), cfg, hist) if st == R.state_of(cfg, hist) else (None, None)
        stats["cases"] += 1
        kinds[kind] = kinds.get(kind, 0) + 1
        if fl & R.F_RANGE:
            stats["range"] += 1
        if fl & R.F_EMPTY:
            stats["empty"] += 1
        if fl & R.F_UNDEC:
            stats["undecided"] += 1
            if not fl & (R.F_RANGE | R.F_EMPTY) and math.isfinite(m64) and abs(m64) > 2.0 ** -8:
                stats["undecided_far"] += 1                      # (would mean the card's error is large)
            return
        stats["decided"] += 1
        stats["ref_fired"] += bool(fired)
        if ch != ref or bool(fl & R.F_FIRED) != bool(fired):
            bug(f"synth {kind} split={split}: model {ch} fired {bool(fl & R.F_FIRED)} != reference {ref} fired {fired}; dg {dg}")
        if math.isfinite(m64) and (m64 > 0) != bool(fl & R.F_FIRED) and X is not None and thi > tlo:
            stats["exact_diff"] += 1
            bug(f"synth {kind}: decided fire {bool(fl & R.F_FIRED)} but exact margin {m64:.3e}")

    def base_logits(scale=4.0, center=0.0):
        lg = (rng.standard_normal(n) * scale + center).astype(np.float32)
        lg[n_valid:] = lg[0]                                     # pads = copies of column 0
        return lg

    def put_margin(lg, hist, target, exact_ulps=None):
        """Set the best allowed non-timestamp so that the exact margin is target (or exact_ulps ulp from 0)."""
        st = R.state_of(cfg, hist)
        tlo, thi, text, spec = R.allowed(cfg, st)
        if thi <= tlo or not (text or spec):
            return lg
        ts = lg[tlo:thi].astype(np.float64)
        lse = ts.max() + math.log(np.exp(ts - ts.max()).sum())
        j = int(rng.integers(0, cfg.eos)) if text else cfg.eos
        allowed_nt = [i for i in range(cfg.ts0) if (text and i < cfg.eos) or (spec and cfg.eos <= i and i != cfg.nots)]
        X = np.float32(lse - target)
        if exact_ulps is not None:
            X = np.float32(lse)
            X = np.nextafter(X, np.float32(np.inf if exact_ulps < 0 else -np.inf)) if exact_ulps else X
            for _ in range(abs(exact_ulps) - 1):
                X = np.nextafter(X, np.float32(np.inf if exact_ulps < 0 else -np.inf))
        lg[allowed_nt] = np.minimum(lg[allowed_nt], X - np.float32(1.0))
        lg[j] = X
        return lg

    t0 = time.time()
    hk = ("first", "after_text", "open", "closed", "single", "late", "text")
    # 1. random
    for _ in range(ncase // 3):
        k = hk[int(rng.integers(len(hk)))]
        run(base_logits(float(rng.choice([0.5, 3, 10]))), hist_state(k), "random:" + k, split=str(rng.choice(list(splits))))
    # 2. at the threshold: margins 0, +-1..4 ulp, +-2^-k
    for _ in range(ncase // 3):
        k = hk[int(rng.integers(len(hk)))]
        h = hist_state(k)
        lg = base_logits(float(rng.choice([0.5, 3])))
        if rng.random() < 0.5:
            lg = put_margin(lg, h, 0.0, exact_ulps=int(rng.integers(-4, 5)))
            stats["ulp_cases"] += 1
            run(lg, h, "ulp:" + k, split=str(rng.choice(list(splits))))
        else:
            tg = float(rng.choice([-1, 1])) * 2.0 ** -float(rng.integers(7, 25))
            run(put_margin(lg, h, tg), h, "margin:" + k, split=str(rng.choice(list(splits))))
    # 3. all-equal timestamps (S = number allowed exactly), margin near 0
    for _ in range(ncase // 12):
        k = str(rng.choice(["after_text", "open", "single", "first"]))
        h = hist_state(k)
        lg = base_logits(2.0)
        lg[cfg.ts0:cfg.tse] = np.float32(rng.normal() * 5)
        lg = put_margin(lg, h, 0.0, exact_ulps=int(rng.integers(-2, 3)))
        run(lg, h, "equal_ts:" + k)
    # 4. extreme magnitudes (in range), out of range, not finite
    for _ in range(ncase // 12):
        k = hk[int(rng.integers(len(hk)))]
        h = hist_state(k)
        c = float(rng.choice([-1000.0, 1000.0, -1023.9, 1023.9, 500.0]))
        lg = base_logits(float(rng.choice([0.001, 1.0, 30.0])), c)
        lg = np.clip(lg, -1023.99, 1023.99).astype(np.float32)
        if rng.random() < 0.5:
            lg = np.clip(put_margin(lg, h, 0.0, exact_ulps=int(rng.integers(-3, 4))), -1023.99, 1023.99).astype(np.float32)
        run(lg, h, "extreme:" + k)
    for v in (1024.0, -1024.0, 3e4, -3e4, np.inf, np.nan):
        for k in ("after_text", "open", "first"):
            h = hist_state(k)
            lg = base_logits(3.0)
            st = R.state_of(cfg, h)
            tlo, thi, text, spec = R.allowed(cfg, st)
            if thi > tlo:
                lg[int(rng.integers(tlo, thi))] = np.float32(v)
                run(lg, h, f"range_ts:{v}")
            if (text or spec) and v != -np.inf:
                lg2 = base_logits(3.0)
                lg2[cfg.eos if spec else 3] = np.float32(v)
                if not (isinstance(v, float) and v < 0):
                    run(lg2, h, f"range_nt:{v}")
    # 5. empty sets (state words only: no history leads there with specials in the table) and the first token
    st = R.state_of(cfg, [cfg.ts0, 5, 200, 201])
    st_e = list(st)
    st_e[2] = 0                                                  # no text, no specials, no timestamps
    bits = base_logits().view(np.uint32).astype(np.uint64)
    ch, fl, _, _ = R.card_step(cfg, st_e, bits, splits["tile"], (0, len(splits["tile"])))
    assert fl & R.F_EMPTY and fl & R.F_UNDEC, fl
    stats["empty_checked"] = 1
    print(f"SYNTH {stats}; kinds {dict(sorted(kinds.items()))}; {time.time() - t0:.0f} s", flush=True)


def _key_of_np(b):
    b = np.asarray(b, dtype=np.int64) & R.M32
    return np.where(b & 0x80000000, -(b & 0x7FFFFFFF), b)


R.key_of_np = _key_of_np


if __name__ == "__main__":
    args = sys.argv[1:] or ["consts", "prims", "synth"]
    ns = int(next((a.split("=")[1] for a in args if a.startswith("n_synth=")), "3000"))
    if "consts" in args:
        consts()
    if "prims" in args:
        prims()
    lim = next((int(a.split("=")[1]) for a in args if a.startswith("limit=")), None)
    kinds = next((tuple(a.split("=")[1].split(",")) for a in args if a.startswith("splits=")), ("real", "tile", "rand", "one"))
    for a in args:                                               # real=<file.npz>[,<file.npz>...]
        if a.startswith("real="):
            for p in a.split("=", 1)[1].split(","):
                real(p, lim, kinds)
    if "synth" in args:
        synth(ns)
    print(f"DONE bugs {len(bugs)}", flush=True)
