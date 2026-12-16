"""Device tests of the timestamp rules on the card (TS_RULES=card, docs/TIMESTAMP_RULES.md). In the container:

  cd /tt && python3 /work/ts_test.py <mode> [options]

Modes (each builds the pipeline as sram_whisper.py / serve.py do: Japanese and English in one process):
  shadow   host-driven timestamp pass with the rules program: at every token the card's choice, flags and next state
           against the host's rule, the state transition and the bit-true model (ts_rules.card_step) on the same
           logits; the program's column layout against ts_rules.vp_layout. Ids against the plain host-driven pass.
  ident    card-driven pass (TS_RULES=card) against the host-driven pass (TS_RULES=host) on the same encoder output:
           ids and stop per clip, undecided tokens (decided by the host), ms per token of both.
  inter    timestamp passes and default-path utterances alternating, both languages (ja ts, en utterance, en ts, ja
           utterance, ...), no host wait between them: timestamp passes against host-driven ids collected first,
           utterances against --ref ids (or only reported when no reference is given).
  long     long audio: openai-whisper's seek rule over 30-s windows (longform.Seeker) inside --regions (a JSON list of
           [start_s, end_s]; default: the whole file), each window encode() + decode_timestamps(). --check: every
           window also host-driven on the same encoder output (ids must be equal). --out: windows and segment ids as
           JSON; --ref: compare with such a file (start, end, next seek, stop, rule, tokens, segment ids per window).
  record   host-driven passes on clips (or --wav windows) saving, per token, the logits and state that
           ts_offline.py real=<file> replays against the integer model (--npz <file>).
Clips: --clips-ja / --clips-en (directories with meta.json, default /work/fleurs_ja and /work/fleurs_en), --first,
--n (per language). --langs ja,en. Every mode prints a SUMMARY / LONG line; BAD lines name differences.
--expect ja=650,en=647 (shadow / ident / inter): the number of clips each language must have run; without it, at
least one per language. A run that checked nothing (no clip, no window, no token in the shadow statistics) fails.
Exit status 0 only with "TS_TEST <mode> PASS".
Examples:
  python3 /work/ts_test.py shadow --n 650                   (all FLEURS test clips, both languages; about 5 minutes)
  python3 /work/ts_test.py ident --n 650
  python3 /work/ts_test.py inter --n 80 --ref-ja /work/cer_debug/g28_ja.jsonl --ref-en /work/cer_debug/g28_en.jsonl
  python3 /work/ts_test.py long --wav talk.wav --check --out talk_windows.json
  python3 /work/ts_test.py record --n 200 --langs ja --npz /work/out/ts_logits_ja.npz
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("shadow", "ident", "inter", "long", "record"))
ap.add_argument("--langs", default="ja,en")
ap.add_argument("--clips-ja", default="/work/fleurs_ja")
ap.add_argument("--clips-en", default="/work/fleurs_en")
ap.add_argument("--keep-ja", default=os.path.join(HERE, "vocab", "keep_ja_100.json"))
ap.add_argument("--keep-en", default=os.path.join(HERE, "vocab", "keep_en_script.json"))
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--n", type=int, default=100000, help="clips per language")
ap.add_argument("--ref-ja", help="inter: reference ids of the default path (jsonl with file, ids)")
ap.add_argument("--ref-en")
ap.add_argument("--wav", help="long / record: a 16-kHz mono WAV file")
ap.add_argument("--lang", default="ja", help="long / record --wav: its language")
ap.add_argument("--regions", help="long: JSON file with a list of [start_s, end_s] (speech regions); default: whole file")
ap.add_argument("--check", action="store_true", help="long: every window also host-driven, ids compared")
ap.add_argument("--out", help="long: write windows / segment ids as JSON")
ap.add_argument("--ref", help="long: compare with a JSON written by --out (or of the same structure)")
ap.add_argument("--npz", help="record: output file")
ap.add_argument("--jsonl", help="shadow / ident: one line per clip")
ap.add_argument("--expect", help="shadow / ident / inter: clips each language must have run, e.g. ja=650,en=647")
a = ap.parse_args()
# the module reads TS_RULES at import
os.environ["TS_RULES"] = "shadow" if a.mode == "shadow" else "card"

import numpy as np
import soundfile as sf
import ttnn
import sram_whisper as SW
import ts_rules as TR

SR = 16000
if a.n < 1:
    sys.exit("ts_test.py: --n must be at least 1 (no clip would be run)")
LANGS = a.langs.split(",")
EXPECT = {k: int(v) for k, v in (x.split("=") for x in a.expect.split(","))} if a.expect else {}
CLIPS = dict(ja=a.clips_ja, en=a.clips_en)
KEEP = dict(ja=a.keep_ja, en=a.keep_en)


def build(dev):
    """The pipeline as serve.py / sram_whisper.py's defaults build it (both languages, guard, fast features, encoder
    trace)."""
    import enc_variants
    enc_variants.install("fast12")
    langs = ["ja", "en"]
    counts = {l: np.load(c) for l in langs for c in [os.path.join(os.path.dirname(KEEP[l]), f"counts_{l}.npy")] if os.path.exists(c)}
    w = SW.SramWhisper(dev, langs[0], json.load(open(KEEP[langs[0]])), {}, suppress="hf", lookahead=2,
                       fallback=True, retry_stop=True, loop_escape=True, logits_dram=True,
                       more={l: json.load(open(KEEP[l])) for l in langs[1:]}, hot_counts=counts, prompt_trace=True)
    w.drain, w.guard = False, "phrase"
    from feat_fast import FastLogMel
    w.feat_fast = FastLogMel(w.proc.feature_extractor, threads=0)
    from enc_pipe import EncPipe
    w.enc_pipe = EncPipe(w)
    assert w.ts_mode == SW.TS_RULES, f"timestamp mode {w.ts_mode} (needs TOK_RD=poll, lookahead 2, the prompt trace)"
    return w


def clips(l):
    meta = json.load(open(os.path.join(CLIPS[l], "meta.json")))[a.first:a.first + a.n]
    return [(m["file"], os.path.join(CLIPS[l], m["file"])) for m in meta]


def read(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR and x.ndim == 1, f"{path}: 16-kHz mono expected"
    return x


def warm(w, langs):
    """Default and timestamp-mode traces of every language captured (untimed)."""
    for l in langs:
        x = read(clips(l)[0][1]) if a.mode != "long" and a.wav is None else read(a.wav)[:20 * SR]
        for _ in range(2):
            w.transcribe(x, "warmup", language=l)
        w.decode_timestamps()
        w._decode_ts_host()


def fit(xs, ys):
    """Least squares ys = s * xs + c: (s, c)."""
    if len(xs) < 3:
        return float("nan"), float("nan")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(sum((x - mx) ** 2 for x in xs), 1e-9)
    return s, my - s * mx


# ---- shadow / ident --------------------------------------------------------------------------------------------------
def pairs(w):
    """Per clip (languages alternating): the default pass, then the card-driven (ident) or shadow pass, then the
    host-driven pass on the same encoder output."""
    items = [(l, c) for i in range(a.n) for l in LANGS for cs in [clips(l)] if i < len(cs) for c in [cs[i]]]
    rows, out = [], open(a.jsonl, "w") if a.jsonl else None
    w.ts_stats = None
    for l, (fn, path) in items:
        x = read(path)
        w.transcribe(x, fn, language=l)
        _, ids_a, ms_a, stop_a = w.decode_timestamps()
        info = dict(w.ts_last or {})
        _, ids_h, ms_h, stop_h = w._decode_ts_host()
        r = dict(file=fn, lang=l, same=ids_a == ids_h and stop_a == stop_h, stop=stop_a, tokens=len(ids_a),
                 tokens_host=len(ids_h), ms=round(ms_a, 3), ms_host=round(ms_h, 3), undecided=info.get("undecided", 0))
        if not r["same"]:
            print(f"BAD {l} {fn}: {a.mode} pass ids / stop differ from the host-driven pass ({len(ids_a)} / {len(ids_h)} tokens, "
                  f"stop {stop_a} / {stop_h})", flush=True)
        rows.append(r)
        if out:
            out.write(json.dumps(r) + "\n")
    ok = True
    for l in LANGS:
        rs = [r for r in rows if r["lang"] == l]
        if not rs or (l in EXPECT and len(rs) != EXPECT[l]):
            print(f"BAD {l}: {len(rs)} clips run, expected {EXPECT.get(l, 'at least 1')}", flush=True)
            ok = False
        s, c = fit([r["tokens"] for r in rs], [r["ms"] for r in rs])
        sh, ch = fit([r["tokens_host"] for r in rs], [r["ms_host"] for r in rs])
        print(f"SUMMARY {a.mode} {l}: clips {len(rs)}, ids and stop identical to the host-driven pass on "
              f"{sum(r['same'] for r in rs)}/{len(rs)}, tokens {sum(r['tokens'] for r in rs)}, "
              + (f"undecided (host fallbacks) {sum(r['undecided'] for r in rs)}; " if a.mode == "ident" else "(undecided: per-token line) ")
              + f"pass time {s * 1e3:.1f} us per token + "
              f"{c:.2f} ms (host-driven {sh * 1e3:.1f} us per token + {ch:.2f} ms)", flush=True)
    if a.mode == "shadow":
        st = dict(w.ts_stats or {})
        bad = st.pop("first_bad", [])
        print(f"SUMMARY shadow per token: {json.dumps(st)}", flush=True)
        for b in bad:
            print(f"BAD {json.dumps(b)}", flush=True)
        if not st.get("tokens"):
            print("BAD shadow: no token was checked (empty statistics)", flush=True)
            ok = False
        if any(st.get(k, 0) for k in ("choice_mismatch", "state_mismatch", "model_mismatch", "layout_mismatch")):
            ok = False
        return ok and bool(rows) and all(r["same"] for r in rows) and not bad
    return ok and bool(rows) and all(r["same"] for r in rows)


# ---- inter -----------------------------------------------------------------------------------------------------------
def inter(w):
    ref = {l: {r["file"]: r["ids"] for r in map(json.loads, open(p))} for l, p in (("ja", a.ref_ja), ("en", a.ref_en)) if p}
    cs = {l: clips(l) for l in ("ja", "en")}
    aud = {(l, fn): read(p) for l in cs for fn, p in cs[l]}
    host = {}
    for (l, fn), x in aud.items():                               # host-driven references
        w._select(l)
        w.encode(x)
        _, ids, _, stop = w._decode_ts_host()
        host[(l, fn)] = (ids, stop)
    seq = []
    for i in range(min(len(cs["ja"]), len(cs["en"]))):
        ja, en = cs["ja"][i][0], cs["en"][i][0]
        seq += [("ts", "ja", ja), ("utt", "en", en), ("ts", "en", en), ("utt", "ja", ja)]
    res = dict(ts=[0, 0], utt=[0, 0])
    steps, und0, t0 = 0, w.ts_undecided, time.perf_counter()
    for kind, l, fn in seq:
        x = aud[(l, fn)]
        if kind == "ts":
            w._select(l)
            w.encode(x)
            _, ids, _, stop = w.decode_timestamps()
            ok = (ids, stop) == host[(l, fn)]
        else:
            _, ids, _ = w.transcribe(x, fn, language=l)
            ok = ids == ref[l].get(fn) if l in ref else True
        steps += len(ids)
        res[kind][0] += ok
        res[kind][1] += 1
        if not ok:
            print(f"BAD inter {kind} {l} {fn}", flush=True)
    print(f"SUMMARY inter: {len(seq)} items, {steps} token steps, {time.perf_counter() - t0:.1f} s: timestamp passes identical "
          f"to host-driven {res['ts'][0]}/{res['ts'][1]}, default utterances = reference {res['utt'][0]}/{res['utt'][1]}"
          f"{'' if ref else ' (no reference given)'}; undecided {w.ts_undecided - und0}", flush=True)
    ok = res["ts"][1] > 0 and res["ts"][0] == res["ts"][1] and res["utt"][0] == res["utt"][1]
    for l in ("ja", "en"):
        if l in EXPECT and len(cs[l]) != EXPECT[l]:
            print(f"BAD inter {l}: {len(cs[l])} clips, expected {EXPECT[l]}", flush=True)
            ok = False
    return ok


# ---- long ------------------------------------------------------------------------------------------------------------
def regions(x):
    if not a.regions:
        return [(0, len(x))]
    return [(int(round(s * SR)), min(int(round(e * SR)), len(x))) for s, e in json.load(open(a.regions))]


def long(w):
    import longform as LF
    x = read(a.wav)
    TS0, eos = w.nots + 1, w.eos
    sk = LF.Seeker(TS0, eos, lambda ids: w.proc.decode(ids, skip_special_tokens=True), tag="B" if a.regions else "A")
    for lo, hi in regions(x):
        sk.add_region(lo, hi)
    sk.close()
    rows, bad, und0, t_start = [], [], w.ts_undecided, time.perf_counter()
    while True:
        win = sk.next_window()
        if win is None:
            break
        t0 = time.perf_counter()
        w._select(a.lang)
        w.encode(x[win[0]:win[1]])
        _, ids, ms, stop = w.decode_timestamps()
        wall = (time.perf_counter() - t0) * 1e3
        und = (w.ts_last or {}).get("undecided", 0)
        if a.check:
            _, ids_h, _, stop_h = w._decode_ts_host()
            if (ids, stop) != (ids_h, stop_h):
                bad.append(len(rows))
                print(f"BAD long window {len(rows)}: card-driven != host-driven ({len(ids)} / {len(ids_h)} tokens)", flush=True)
        nseg = len(sk.segments)
        sk.feed(ids, stop)
        rows.append(dict(sk.windows[-1], ts_ms=round(ms, 3), wall_ms=round(wall, 3), undecided=und,
                         seg_ids=[s["ids"] for s in sk.segments[nseg:]]))
    total = time.perf_counter() - t_start
    tok = sum(r["tokens"] for r in rows)
    s, c = fit([r["tokens"] for r in rows], [r["ts_ms"] for r in rows])
    sw, cw = fit([r["tokens"] for r in rows], [r["wall_ms"] for r in rows])
    stops = {}
    for r in rows:
        stops[str(r["stop"])] = stops.get(str(r["stop"]), 0) + 1
    print(f"LONG {os.path.basename(a.wav)}: windows {len(rows)}, tokens {tok}, stops {stops}, undecided (host fallbacks) "
          f"{w.ts_undecided - und0}{f', card = host on {len(rows) - len(bad)}/{len(rows)}' if a.check else ''}; total {total:.2f} s; "
          f"timestamp pass {s * 1e3:.1f} us per token + {c:.2f} ms per window, window wall {sw * 1e3:.1f} us per token + {cw:.2f} ms",
          flush=True)
    if a.out:
        json.dump(dict(file=os.path.basename(a.wav), windows=[{k: v for k, v in r.items() if k != "seg_ids"} for r in rows],
                       seg_ids=[r["seg_ids"] for r in rows]), open(a.out, "w"))
    ok = not bad and len(rows) > 0
    if a.ref:
        R = json.load(open(a.ref))
        rw = R["windows"]
        if "seg_ids" in R:
            rseg = R["seg_ids"]
        else:                                                     # segments with a window index ("win") and ids
            rseg = [[] for _ in rw]
            for sg in R.get("segments", []):
                rseg[sg["win"]].append(sg["ids"])
        same = 0
        for k, r in enumerate(rows):
            if k >= len(rw):
                break
            q = rw[k]
            eq = all((abs(r[f] - q[f]) < 1e-6) if isinstance(q[f], float) else r[f] == q[f]
                     for f in ("start", "end", "next", "stop", "rule", "tokens", "n_ts")) and r["seg_ids"] == rseg[k]
            same += eq
            if not eq:
                print(f"BAD long window {k} differs from the reference", flush=True)
        print(f"REF {os.path.basename(a.ref)}: windows {len(rows)} here / {len(rw)} there, identical on {same}", flush=True)
        ok = ok and same == len(rows) == len(rw)
    return ok


# ---- record ----------------------------------------------------------------------------------------------------------
def record(w):
    """Host-driven passes; per token the timestamp logits, the best text / special logit and the state (as the card
    keeps it), the host's choice and the exact margin: the input of ts_offline.py real=<npz>."""
    recs, cur = [], dict(win=-1)
    orig = w._ts_host_choice

    def hook(lg, out):
        st_l = w.L[w.lang]
        cfg = st_l["ts_cfg"]
        raw = lg.clone().numpy().astype(np.float32)
        if not out:
            cur.update(win=cur["win"] + 1, st=TR.state_init(cfg), cfg=cfg, lang=w.lang)
        i = orig(lg, out)
        st = cur["st"]
        tlo, thi, text, spec = TR.allowed(cfg, st)
        sp = [j for j in range(cfg.eos, cfg.ts0) if j != cfg.nots]
        cand = ([float(raw[:cfg.eos].max())] if text else []) + ([float(raw[sp].max())] if spec else [])
        X = max(cand) if cand else None
        recs.append(dict(ts=raw[cfg.ts0:cfg.tse].copy(), text_max=raw[:cfg.eos].max(), text_arg=int(raw[:cfg.eos].argmax()),
                         eos_max=raw[sp].max(), eos_arg=int(sp[int(raw[sp].argmax())]), chosen=-1 if i is None else i,
                         n_out=st[3], last_is_ts=st[4], pen_is_ts=st[5], last_ts=-1 if st[6] == TR.NONE else st[6],
                         window=cur["win"], d64=TR.margin64(raw[tlo:thi], X)))
        if i is not None:
            cur["st"] = TR.transition(cfg, st, i)
        return i
    w._ts_host_choice = hook
    lang = a.lang if a.wav else LANGS[0]
    if a.wav:
        x = read(a.wav)
        for lo, hi in regions(x):
            for s in range(lo, hi, 30 * SR):
                w._select(lang)
                w.encode(x[s:min(s + 30 * SR, hi)])
                w._decode_ts_host()
    else:
        for fn, path in clips(lang):
            w.transcribe(read(path), fn, language=lang)
            w._decode_ts_host()
    w._ts_host_choice = orig
    if not recs:
        print("BAD record: no token recorded", flush=True)
        return False
    cfg = cur["cfg"]
    z = {k: np.array([r[k] for r in recs]) for k in recs[0]}
    np.savez(a.npz, **z, n_table=w.dec.n_table, eos_idx=cfg.eos, nots_idx=cfg.nots, ts0_idx=cfg.ts0, max_init_ts=cfg.max_init,
             pad_cols=np.nonzero(np.asarray(w.L[lang]["pad_cols"]))[0] if np.asarray(w.L[lang]["pad_cols"]).dtype == bool
             else np.asarray(w.L[lang]["pad_cols"]))
    print(f"RECORD {lang}: {len(recs)} tokens of {cur['win'] + 1} passes -> {a.npz}", flush=True)
    return True


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=SW.F.WHISPER_TRACE_REGION_SIZE)
    ok = False
    try:
        w = build(dev)
        warm(w, [a.lang] if a.mode in ("long", "record") and a.wav else LANGS)
        ok = dict(shadow=pairs, ident=pairs, inter=inter, long=long, record=record)[a.mode](w)
    except Exception as e:  # noqa
        import traceback
        print(f"ERR {type(e).__name__}: {str(e)[:900]}", flush=True)
        print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-8:], flush=True)
    ttnn.close_mesh_device(dev)
    print(f"TS_TEST {a.mode} {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
