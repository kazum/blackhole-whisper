"""Host-only numerical study (float PyTorch Whisper large-v3-turbo, CPU): low-bit quantization of
  (a) the decoder's weight matrices, (b) the cross-attention keys / values, (c) the vocabulary table,
with and without a random orthogonal rotation before the quantizer (TurboQuant idea), plus "TurboQuant proper"
(per-vector norm + dense rotation + Lloyd-Max scalar codebook for N(0, 1/d)) where it applies.

  docker exec -e HF_HUB_OFFLINE=1 ttw bash -c "cd /tt && python3 /work/tq_study.py --parts TABC [--n 60] [--nc 200]"

parts  T  bfp4 / bfp8 emulation vs ttnn's host conversion (bfloat4_b / bfloat8_b, tile layout; no device is opened)
       A  relative Frobenius error table (no model run)
       B  end-to-end KL(float || modified) x 1e-3 and flips / 1000 tokens, --n clips per language
       C  coarse scan + exact re-rank for the vocabulary table, --nc clips per language
Clips: /work/fleurs_<lang>/meta.json order (f0000.wav ...). Reference path: the float model's greedy transcript with the
argmax restricted to the kept vocabulary (keep_<lang>_100 minus generation_config.suppress_tokens, end of text always in;
begin_suppress_tokens masked at the first position), max 224 new tokens. Teacher forced on that path; the restriction
(and the first-position mask) is applied to both sides. Caches: /work/cer_debug/tq_prep_<lang>.pt (paths + final hidden
vectors), /work/cer_debug/tq_eo_<lang>.pt (encoder outputs of the first --n clips). Results: /work/cer_debug/tq_res_*.json
"""
import argparse, json, math, os, sys, time, zlib
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="ABC", help="T is not default: importing ttnn starts the UMD cluster driver")
ap.add_argument("--n", type=int, default=60, help="clips per language for part B")
ap.add_argument("--nc", type=int, default=200, help="clips per language for part C")
ap.add_argument("--na", type=int, default=4, help="clips for the K / V rows of part A")
ap.add_argument("--langs", default="ja,en")
ap.add_argument("--only", default="", help="part B: run only variants whose name contains one of these (comma list)")
a = ap.parse_args()
LANGS = a.langs.split(",")
torch.set_num_threads(16)
REPO = "openai/whisper-large-v3-turbo"
NAME = {"ja": "japanese", "en": "english"}
CD = "/work/cer_debug"
T_START = time.time()
RES = {}


def log(*s):
    print(*s, flush=True)


# ------------------------------------------------------------------------------------------------------ formats
def bfp(x, bits):
    """block float: 16 values along the last axis share the exponent e of their largest magnitude (frexp);
    step 2^(e - (bits - 1)); magnitudes rounded to nearest (half to even) and clamped to 2^(bits-1) - 1"""
    sh = x.shape
    pad = (-sh[-1]) % 16
    y = torch.nn.functional.pad(x, (0, pad)).reshape(*sh[:-1], -1, 16)
    e = torch.frexp(y.abs().amax(-1, keepdim=True))[1]
    step = torch.ldexp(torch.ones((), dtype=x.dtype), (e - (bits - 1)).to(x.dtype))
    M = 2 ** (bits - 1) - 1
    return (torch.round(y / step).clamp(-M, M) * step).reshape(*sh[:-1], -1)[..., :sh[-1]]


def sig(x, nbits):
    m, e = torch.frexp(x)
    return torch.ldexp(torch.round(m * 2 ** nbits) / 2 ** nbits, e.to(x.dtype))


QF = {"f": lambda x: x, "b8": lambda x: bfp(x, 8), "r5": lambda x: bfp(sig(x, 5), 8), "b4": lambda x: bfp(x, 4)}


def lloyd_max(b, iters=2000):
    """Lloyd-Max codebook (centroids, boundaries) for N(0, 1) at b bits, computed numerically"""
    phi = lambda t: math.exp(-t * t / 2) / math.sqrt(2 * math.pi)
    Phi = lambda t: 0.5 * (1 + math.erf(t / math.sqrt(2)))
    n = 2 ** b
    c = [math.sqrt(2) * _erfinv(2 * (i + 0.5) / n - 1) for i in range(n)]
    for _ in range(iters):
        bd = [-math.inf] + [(c[i] + c[i + 1]) / 2 for i in range(n - 1)] + [math.inf]
        new = []
        for i in range(n):
            lo, hi = bd[i], bd[i + 1]
            pl = phi(lo) if lo > -math.inf else 0.0
            ph = phi(hi) if hi < math.inf else 0.0
            new.append((pl - ph) / (Phi(hi) - Phi(lo)))
        if max(abs(u - v) for u, v in zip(new, c)) < 1e-13:
            c = new
            break
        c = new
    return torch.tensor(c, dtype=torch.float64), torch.tensor([(c[i] + c[i + 1]) / 2 for i in range(n - 1)], dtype=torch.float64)


def _erfinv(y):
    x = 0.0
    for _ in range(100):                                            # Newton on erf(x) - y
        x -= (math.erf(x) - y) / (2 / math.sqrt(math.pi) * math.exp(-x * x))
    return x


CB = {b: lloyd_max(b) for b in (2, 3, 4)}


def tq(x, R, b):
    """TurboQuant proper on the rows of x [..., d]: L2 norm kept, unit vector rotated by R (v -> R v), every coordinate
    quantized with the Lloyd-Max codebook of N(0, 1/d) at b bits (b = 0: no quantizer), un-rotated, rescaled"""
    d = x.shape[-1]
    xd = x.double()
    nrm = xd.norm(dim=-1, keepdim=True)
    u = xd / nrm.clamp_min(1e-300)
    ur = u @ R.T
    if b:
        c, bd = CB[b]
        c, bd = c / math.sqrt(d), bd / math.sqrt(d)
        ur = c[torch.bucketize(ur, bd)]
    return ((ur @ R) * nrm).to(x.dtype)


def rand_orth(n, key):
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    q, r = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))[None, :]


relerr = lambda q, x: float((q.double() - x.double()).norm() / x.double().norm())

# --------------------------------------------------------------------------------------------------- part T
if "T" in a.parts:
    import ttnn
    t0 = time.time()
    g = torch.Generator().manual_seed(1)
    tests = {"randn": torch.randn(64, 32, 32, generator=g),
             "randn x 1e-3..1e3": torch.randn(64, 32, 32, generator=g) * torch.logspace(-3, 3, 64)[:, None, None]}
    tie = torch.randint(-7, 8, (64, 32, 32), generator=g).float() * 0.125      # many exact half-steps (bfp4 step 0.25)
    tie[:, :, 0] = 1.0; tie[:, :, 16] = -1.0
    tests["ties (bfp4)"] = tie
    near = torch.rand(64, 32, 32, generator=g) * 2 - 1
    near[:, :, 0] = 0.97; near[:, :, 16] = -0.999                                # block max that rounds up past 7 / 127
    tests["max rounds over"] = near
    tie8 = torch.randint(-255, 256, (64, 32, 32), generator=g).float() / 256    # bfp8 half-steps with max 1.0 -> step 1/64
    tie8[:, :, 0] = 1.0; tie8[:, :, 16] = 1.0
    tests["ties (bfp8)"] = tie8
    out = {}
    for name, x in tests.items():
        for dt, bits in ((ttnn.bfloat4_b, 4), (ttnn.bfloat8_b, 8)):
            mism, tot, ex = 0, 0, None
            for tile in x:
                t = ttnn.to_torch(ttnn.from_torch(tile.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)).float()
                m = bfp(tile, bits)
                d = t != m
                mism += int(d.sum()); tot += d.numel()
                if d.any() and ex is None:
                    r, c = d.nonzero()[0].tolist()
                    blk = tile[r, c // 16 * 16: c // 16 * 16 + 16]
                    ex = f"x={tile[r, c].item():.7g} ttnn={t[r, c].item():.7g} emu={m[r, c].item():.7g} blockmax={blk.abs().max().item():.7g}"
            out[f"{name} bfp{bits}"] = mism
            log(f"T {name:22s} bfp{bits}: {mism}/{tot} values differ from ttnn" + (f"  e.g. {ex}" if ex else ""))
    RES["T"] = out
    log(f"T done {time.time() - t0:.0f} s")

if not set(a.parts) & set("ABC"):
    sys.exit(0)

# ------------------------------------------------------------------------------------------------------ model
import soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc, dec = hf.model.encoder, hf.model.decoder
gen = hf.generation_config
EOT = hf.config.eos_token_id
SUP = set(gen.suppress_tokens or [])
BSUP = set(gen.begin_suppress_tokens or [])
EMB = hf.proj_out.weight.detach().clone()                         # [vocab, 1280] (tied to embed_tokens: never modified)
NL, NH, HD = len(dec.layers), hf.config.decoder_attention_heads, hf.config.d_model // hf.config.decoder_attention_heads
COLS, FIRSTBAD, PREFIX = {}, {}, {}
for lang in ("ja", "en"):
    keep = json.load(open(f"/work/vocab/keep_{lang}_100.json"))
    COLS[lang] = sorted(set(t for t in keep if t not in SUP) | {EOT})
    FIRSTBAD[lang] = torch.tensor([t in BSUP for t in COLS[lang]])
    PREFIX[lang] = proc.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
log(f"INFO decoder layers {NL}, heads {NH}x{HD}; kept table en {len(COLS['en'])}, ja {len(COLS['ja'])} tokens")
META = {lang: json.load(open(f"/work/fleurs_{lang}/meta.json")) for lang in ("ja", "en")}
NEG = -1e9


def feats_of(lang, file):
    audio, _ = sf.read(f"/work/fleurs_{lang}/{file}", dtype="float32")
    return proc(audio, sampling_rate=16000, return_tensors="pt").input_features


def tf_hidden(eo, ids, npre):
    """teacher forced: final hidden vectors (after the final layer norm) at the positions that predict ids[npre:]"""
    return dec(input_ids=ids[None, :-1], encoder_hidden_states=eo[None], use_cache=False).last_hidden_state[0, npre - 1:]


def restricted_logits(h, table, lang):
    lg = h @ table.T
    lg[0, FIRSTBAD[lang]] = NEG
    return lg


def prep(lang, n, need_eo):
    """greedy paths + final hidden vectors of the first n clips (cached); encoder outputs of the first need_eo"""
    pf, ef = f"{CD}/tq_prep_{lang}.pt", f"{CD}/tq_eo_{lang}.pt"
    P = torch.load(pf) if os.path.exists(pf) else []
    E = torch.load(ef) if os.path.exists(ef) else []
    cols_t = torch.tensor(COLS[lang])
    W = EMB[cols_t]
    pre = PREFIX[lang]
    t0, changed, changed_e, mism = time.time(), False, False, 0
    with torch.no_grad():
        for j in range(max(n, need_eo)):
            need_p, need_e = len(P) <= j < n, len(E) <= j < need_eo
            if not (need_p or need_e):
                continue
            eo = enc(feats_of(lang, META[lang][j]["file"])).last_hidden_state[0]
            if need_e:
                assert j == len(E)
                E.append(eo.clone()); changed_e = True
            if not need_p:
                continue
            assert j == len(P)
            ids, pkv, out = torch.tensor([pre]), None, []
            for step in range(224):
                o = dec(input_ids=ids, encoder_hidden_states=eo[None], past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                lg = W @ o.last_hidden_state[0, -1]
                if step == 0:
                    lg = lg.masked_fill(FIRSTBAD[lang], NEG)
                t = COLS[lang][int(lg.argmax())]
                out.append(t)
                if t == EOT:
                    break
                ids = torch.tensor([[t]])
            if out[-1] != EOT:
                out.append(EOT)
            full = torch.tensor(pre + out)
            h = tf_hidden(eo, full, len(pre))
            tf_arg = cols_t[restricted_logits(h, W, lang).argmax(-1)]
            mism += int((tf_arg != full[len(pre):]).sum())
            P.append({"file": META[lang][j]["file"], "ids": full, "h": h.clone()})
            changed = True
            if j % 25 == 0:
                log(f"PREP {lang} {j + 1}/{n} {len(out)} tokens {time.time() - t0:.0f} s")
    if changed:
        torch.save(P, pf)
        log(f"PREP {lang}: {len(P)} clips cached ({time.time() - t0:.0f} s); teacher-forced argmax != greedy path at {mism} new positions")
    if changed_e:
        torch.save(E, ef)
    return P[:n], E[:need_eo]


# ------------------------------------------------------------------------------------------- weight variants
WNAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
          "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj", "encoder_attn.out_proj", "fc1", "fc2"]
ATTN = set(WNAMES[:8])
MODS = {(L, n): dec.layers[L].get_submodule(n) for L in range(NL) for n in WNAMES}
ORIG = {k: m.weight.data.clone() for k, m in MODS.items()}
_ROT = {}


def wrot(L, n):
    if (L, n) not in _ROT:
        o, i = ORIG[(L, n)].shape
        _ROT[(L, n)] = (rand_orth(o, f"U{L}{n}"), rand_orth(i, f"V{L}{n}"))
    return _ROT[(L, n)]


def qweight(L, n, fmt, side):
    """side: none / in (Q(W V^T) V) / out (U^T Q(U W)) / both. Q acts on the stored matrix [in, out] (blocks along out)"""
    W = ORIG[(L, n)]
    if side == "none":
        return QF[fmt](W.T).T.contiguous()
    U, V = wrot(L, n)
    X = W.double()
    if side in ("in", "both"):
        X = X @ V.T
    if side in ("out", "both"):
        X = U @ X
    X = QF[fmt](X.float().T).T.double()
    if side in ("out", "both"):
        X = U.T @ X
    if side in ("in", "both"):
        X = X @ V
    return X.float().contiguous()


def set_weights(fmt="f", side="none", names=None):
    for (L, n), m in MODS.items():
        m.weight.data = qweight(L, n, fmt, side) if (names is None or n in names) and not (fmt == "f" and side == "none") else ORIG[(L, n)]


# ------------------------------------------------------------------------------------------------ K / V variants
_KVR = {}


def kvrot(L, kind):
    if (L, kind) not in _KVR:
        _KVR[(L, kind)] = torch.stack([rand_orth(HD, f"{kind}{L}h{h}") for h in range(NH)])        # [NH, 64, 64]
    return _KVR[(L, kind)]


def qkv(x, L, kind, fmt, rot, tqb=None):
    """x [F, 1280] = k_proj / v_proj output. K stored [head, 64, F] (blocks along frames), V [head, F, 64] (along the
    64 dims). rot: one random orthogonal 64x64 per head (and layer, kind) on the head vectors. tqb: TurboQuant proper"""
    F = x.shape[0]
    v = x.reshape(F, NH, HD).permute(1, 0, 2)                                                    # [NH, F, 64]
    if tqb is not None:
        R = kvrot(L, kind)
        out = torch.stack([tq(v[h], R[h], tqb) for h in range(NH)])
    else:
        vd = v.double()
        if rot:
            R = kvrot(L, kind)
            vd = vd @ R.transpose(1, 2)                                                          # v -> R v
        vv = vd.float()
        if kind == "K":
            vv = QF[fmt](vv.transpose(1, 2)).transpose(1, 2)
        else:
            vv = QF[fmt](vv)
        vd = vv.double()
        if rot:
            vd = vd @ R
        out = vd.float()
    return out.permute(1, 0, 2).reshape(F, NH * HD)


_HOOKS = []


def set_kv(fmt="f", rot=False, tqb=None, kinds=("K", "V")):
    for h in _HOOKS:
        h.remove()
    _HOOKS.clear()
    if fmt == "f" and not rot and tqb is None:
        return
    for L in range(NL):
        for kind, mod in (("K", dec.layers[L].encoder_attn.k_proj), ("V", dec.layers[L].encoder_attn.v_proj)):
            if kind in kinds:
                _HOOKS.append(mod.register_forward_hook(
                    lambda m, i, o, L=L, kind=kind: qkv(o[0], L, kind, fmt, rot, tqb)[None]))


# -------------------------------------------------------------------------------------------- vocabulary table
RVOC = None


def vtable(lang, fmt="f", rot=False, tqb=None):
    """kept table [T, 1280] after quantization; stored [1280, T] (blocks = 16 consecutive kept tokens)"""
    global RVOC
    W = EMB[torch.tensor(COLS[lang])]
    if RVOC is None and (rot or tqb is not None):
        RVOC = rand_orth(W.shape[1], "vocab")
    if tqb is not None:
        return tq(W, RVOC, tqb)
    if not rot:
        return QF[fmt](W.T).T.contiguous()
    X = (W.double() @ RVOC.T).float()
    return (QF[fmt](X.T).T.double() @ RVOC).float().contiguous()


def md(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


# ------------------------------------------------------------------------------------------------------ part A
if "A" in a.parts:
    t0 = time.time()
    A = {}
    rows = []
    for n in WNAMES:
        r = [n]
        for fmt in ("b8", "r5", "b4"):
            for side in ("none", "in", "out", "both"):
                e = np.mean([relerr(qweight(L, n, fmt, side), ORIG[(L, n)]) for L in range(NL)])
                A[f"W {n} {fmt} {side}"] = e
                r.append(f"{e:.4f}")
        rows.append(r)
    hdr = ["weight (mean of 4 layers)"] + [f"{f} {s}" for f in ("bfp8", "r5", "bfp4") for s in ("none", "in", "out", "both")]
    tabW = md(hdr, rows)
    log("\nA1 decoder weights, ||Q(W)-W||/||W||\n" + tabW)
    rows = []
    for lang in ("en", "ja"):
        W = EMB[torch.tensor(COLS[lang])]
        r = [f"vocab {lang} ({len(COLS[lang])} rows)"]
        for fmt in ("b8", "r5", "b4"):
            for rot in (False, True):
                e = relerr(vtable(lang, fmt, rot), W); A[f"vocab {lang} {fmt} {'rot' if rot else 'none'}"] = e; r.append(f"{e:.4f}")
        for b in (4, 3, 2):
            e = relerr(vtable(lang, tqb=b), W); A[f"vocab {lang} tq{b}"] = e; r.append(f"{e:.4f}")
        rows.append(r)
    # cross K / V of the first na ja clips (float encoder + float projections), all 4 layers pooled
    P, E = prep("ja", 0, a.na)
    acc = {}
    with torch.no_grad():
        for eo in E:
            for L in range(NL):
                for kind, mod in (("K", dec.layers[L].encoder_attn.k_proj), ("V", dec.layers[L].encoder_attn.v_proj)):
                    x = mod(eo)
                    xs = float(x.double().norm() ** 2)
                    for key, q in ([(f"{f} {'rot' if r else 'none'}", (f, r, None)) for f in ("b8", "r5", "b4") for r in (False, True)]
                                   + [(f"tq{b}", ("f", False, b)) for b in (4, 3, 2)]):
                        d = float((qkv(x, L, kind, *q).double() - x.double()).norm() ** 2)
                        s = acc.setdefault((kind, key), [0.0, 0.0]); s[0] += d; s[1] += xs
    for kind in ("K", "V"):
        r = [f"cross {kind} ({a.na} ja clips x 4 layers)"]
        for key in [f"{f} {rr}" for f in ("b8", "r5", "b4") for rr in ("none", "rot")] + ["tq4", "tq3", "tq2"]:
            d, xs = acc[(kind, key)]
            e = math.sqrt(d / xs); A[f"{kind} {key}"] = e; r.append(f"{e:.4f}")
        rows.append(r)
    hdr = ["tensor"] + [f"{f} {r}" for f in ("bfp8", "r5", "bfp4") for r in ("none", "rot")] + ["TQ 4b", "TQ 3b", "TQ 2b"]
    tabV = md(hdr, rows)
    log("\nA2 vocabulary table and cross K / V, ||Q(X)-X||/||X|| (K/V: pooled over clips and layers)\n" + tabV)
    log("Lloyd-Max N(0,1) centroids (positive half): " + "; ".join(
        f"{b}b " + ",".join(f"{c:.4f}" for c in CB[b][0][2 ** (b - 1):].tolist()) for b in (2, 3, 4)))
    RES["A"] = A
    log(f"A done {time.time() - t0:.0f} s")

# ------------------------------------------------------------------------------------------------------ part B
if "B" in a.parts:
    t0 = time.time()
    data = {lang: prep(lang, a.n, a.n) for lang in LANGS}
    log(f"B prep {time.time() - t0:.0f} s")
    FC, AT = {"fc1", "fc2"}, ATTN
    V = [("float (nothing)", {})]
    V += [(f"W all f rot-{s} (sanity)", dict(w=("f", s, None))) for s in ("in", "out", "both")]
    V += [("KV f rot (sanity)", dict(kv=("f", True, None, "KV"))), ("KV TQ no-quant (sanity)", dict(kv=("f", False, 0, "KV"))),
          ("vocab f rot (sanity)", dict(voc=("f", True, None))), ("vocab TQ no-quant (sanity)", dict(voc=("f", False, 0)))]
    V += [("W all bfp8 none", dict(w=("b8", "none", None))), ("W all bfp8 both", dict(w=("b8", "both", None)))]
    for f, lab in (("r5", "r5"), ("b4", "bfp4")):
        V += [(f"W all {lab} {s}", dict(w=(f, s, None))) for s in ("none", "in", "out", "both")]
    V += [(f"W fc1+fc2 bfp4 {s}", dict(w=("b4", s, FC))) for s in ("none", "both")]
    V += [(f"W attn bfp4 {s}", dict(w=("b4", s, AT))) for s in ("none", "both")]
    for f, lab in (("b8", "bfp8"), ("r5", "r5"), ("b4", "bfp4")):
        V += [(f"KV {lab} {r}", dict(kv=(f, r == "rot", None, "KV"))) for r in ("none", "rot")]
    V += [(f"KV TQ {b}b", dict(kv=("f", False, b, "KV"))) for b in (4, 3, 2)]
    V += [("K only bfp4 rot", dict(kv=("b4", True, None, "K"))), ("V only bfp4 rot", dict(kv=("b4", True, None, "V")))]
    V += [("vocab bfp8 none", dict(voc=("b8", False, None))), ("vocab bfp8 rot", dict(voc=("b8", True, None))),
          ("vocab bfp4 none", dict(voc=("b4", False, None))), ("vocab bfp4 rot", dict(voc=("b4", True, None)))]
    V += [(f"vocab TQ {b}b", dict(voc=("f", False, b))) for b in (4, 3, 2)]
    if a.only:
        V = [v for v in V if v[0] == "float (nothing)" or any(s in v[0] for s in a.only.split(","))]
    REF = {}
    with torch.no_grad():
        set_weights(); set_kv()
        for lang in LANGS:
            Wf = EMB[torch.tensor(COLS[lang])]
            REF[lang] = [torch.log_softmax(restricted_logits(tf_hidden(eo, p["ids"], 4), Wf, lang).double(), -1)
                         for p, eo in zip(*data[lang])]
        log(f"B reference {time.time() - t0:.0f} s; tokens: " + ", ".join(f"{l} {sum(len(r) for r in REF[l])}" for l in LANGS))
        B, rowsB = {}, []
        for name, cfg in V:
            t1 = time.time()
            if "w" in cfg:
                set_weights(*cfg["w"])
            else:
                set_weights()
            if "kv" in cfg:
                f, r, b, kinds = cfg["kv"]; set_kv(f, r, b, tuple(kinds))
            else:
                set_kv()
            res = {}
            for lang in LANGS:
                tab = vtable(lang, *cfg["voc"]) if "voc" in cfg else EMB[torch.tensor(COLS[lang])]
                kl, fl, nt = 0.0, 0, 0
                for (p, eo), lp in zip(zip(*data[lang]), REF[lang]):
                    lq = torch.log_softmax(restricted_logits(tf_hidden(eo, p["ids"], 4), tab, lang).double(), -1)
                    lpd = lp
                    kl += float((lpd.exp() * (lpd - lq)).sum())
                    fl += int((lpd.argmax(-1) != lq.argmax(-1)).sum())
                    nt += len(lpd)
                res[lang] = (kl / nt * 1e3, fl / nt * 1e3, nt)
            B[name] = res
            rowsB.append([name] + [f"{res[l][0]:.4g}" if abs(res[l][0]) >= 1e-3 or res[l][0] == 0 else f"{res[l][0]:.2e}" for l in LANGS]
                         + [f"{res[l][1]:.2f}" for l in LANGS])
            log(f"B {name:32s} " + "  ".join(f"{l}: KL {res[l][0]:.4g}e-3 flips {res[l][1]:.2f}/1000 ({res[l][2]} tok)" for l in LANGS)
                + f"  [{time.time() - t1:.0f} s]")
        set_weights(); set_kv()
    tabB = md(["variant"] + [f"KL e-3 {l}" for l in LANGS] + [f"flips/1000 {l}" for l in LANGS], rowsB)
    log(f"\nB end to end ({a.n} clips per language; tokens " + ", ".join(f"{l} {B['float (nothing)'][l][2]}" for l in LANGS) + ")\n" + tabB)
    RES["B"] = B
    log(f"B done {time.time() - t0:.0f} s")

# ------------------------------------------------------------------------------------------------------ part C
if "C" in a.parts:
    t0 = time.time()
    MS = [0.25, 0.5, 1, 2, 3, 4, 6, 8]
    C = {}
    rowsE, rowsM, rowsS = [], [], []
    with torch.no_grad():
        for lang in LANGS:
            P, _ = prep(lang, a.nc, 0)
            H = torch.cat([p["h"] for p in P])
            first = torch.zeros(len(H), dtype=torch.bool)
            o = 0
            for p in P:
                first[o] = True; o += len(p["h"])
            Wf = EMB[torch.tensor(COLS[lang])]
            T = Wf.shape[0]
            rown = Wf.double().norm(dim=1)
            Wex = vtable(lang, "b8")
            log(f"C {lang}: {len(P)} clips, {len(H)} steps, {T} kept tokens ({len(H) * T:.3e} pairs)")
            for vname, args in (("bfp4 none", ("b4", False, None)), ("bfp4 rot", ("b4", True, None)),
                                ("TQ 4b", ("f", False, 4)), ("TQ 3b", ("f", False, 3)), ("TQ 2b", ("f", False, 2))):
                Wc = vtable(lang, *args)
                NB, CAP = 1 << 20, 64.0
                hist = torch.zeros(NB, dtype=torch.float64)
                ss, cnt, mx = 0.0, 0, 0.0
                tok_ss = torch.zeros(T, dtype=torch.float64)
                need, agree, sizes = [], 0, {m: [] for m in MS}
                Cmax_all, Ce_all, Call = [], [], []
                for s in range(0, len(H), 256):
                    h = H[s:s + 256]
                    ex, co = h @ Wex.T, h @ Wc.T
                    fm = first[s:s + 256]
                    err = (co - ex).double()
                    err[fm.nonzero()[:, 0][:, None], FIRSTBAD[lang].nonzero()[:, 0][None, :]] = 0.0     # masked pairs: not counted
                    ae = err.abs()
                    hist += torch.histc(ae.clamp(max=CAP - 1e-9).float(), bins=NB, min=0, max=CAP).double()
                    ss += float((err ** 2).sum()); mx = max(mx, float(ae.max()))
                    tok_ss += (err ** 2).sum(0)
                    cnt += err.numel() - int(fm.sum()) * int(FIRSTBAD[lang].sum())
                    ex[fm.nonzero()[:, 0][:, None], FIRSTBAD[lang].nonzero()[:, 0][None, :]] = NEG
                    co[fm.nonzero()[:, 0][:, None], FIRSTBAD[lang].nonzero()[:, 0][None, :]] = NEG
                    ea = ex.argmax(-1)
                    cm = co.max(-1).values
                    agree += int((co.argmax(-1) == ea).sum())
                    need.append(cm - co.gather(1, ea[:, None])[:, 0])
                    Call.append(co); Cmax_all.append(cm)
                    for m in MS:
                        sizes[m].append((co >= cm[:, None] - m).sum(-1))
                need = torch.cat(need).double()
                nfirst = int(first.sum()) * int(FIRSTBAD[lang].sum())
                hist[0] -= nfirst                                       # the zeroed masked pairs
                cum = torch.cumsum(hist, 0)
                q999 = float((torch.searchsorted(cum, 0.999 * cum[-1]) + 1).item() * CAP / NB)
                std = math.sqrt(ss / cnt)
                tok_rms = (tok_ss / len(H)).sqrt()
                qn = torch.quantile(rown, torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float64))
                bins = torch.bucketize(rown, qn)
                by_norm = [float(tok_rms[bins == k].pow(2).mean().sqrt()) for k in range(5)]
                corr = float(torch.corrcoef(torch.stack([rown, tok_rms]))[0, 1])
                mstar = float(need.max())
                szs = {}
                for mm in (mstar, 2 * mstar):
                    zz = torch.cat([(c >= cmx[:, None] - mm).sum(-1) for c, cmx in zip(Call, Cmax_all)]).double()
                    szs[mm] = zz
                del Call, Cmax_all
                key = f"{lang} {vname}"
                C[key] = dict(steps=len(H), pairs=cnt, std=std, q999=q999, max=mx, rms_by_norm_quintile=by_norm, corr_norm_rms=corr,
                              norm_quintile_edges=qn.tolist(), top1=agree / len(H), mstar=mstar,
                              margins={str(m): dict(inside=float((need <= m).double().mean()),
                                                    mean=float(torch.cat(sizes[m]).double().mean()),
                                                    p99=float(torch.quantile(torch.cat(sizes[m]).double(), 0.99)),
                                                    max=int(torch.cat(sizes[m]).max())) for m in MS},
                              at_mstar=[float(szs[mstar].mean()), float(torch.quantile(szs[mstar], 0.99)), int(szs[mstar].max())],
                              at_2mstar=[float(szs[2 * mstar].mean()), float(torch.quantile(szs[2 * mstar], 0.99)), int(szs[2 * mstar].max())])
                c = C[key]
                rowsE.append([lang, vname, f"{std:.4f}", f"{q999:.3f}", f"{mx:.3f}", " / ".join(f"{v:.3f}" for v in by_norm), f"{corr:+.2f}",
                              f"{c['top1'] * 100:.2f}%"])
                rowsM.append([lang, vname] + [f"{c['margins'][str(m)]['inside'] * 100:.2f}% ({c['margins'][str(m)]['mean']:.1f}/"
                                              f"{c['margins'][str(m)]['p99']:.0f}/{c['margins'][str(m)]['max']})" for m in MS])
                rowsS.append([lang, vname, f"{mstar:.3f}", "{:.1f} / {:.0f} / {}".format(*c["at_mstar"]), "{:.1f} / {:.0f} / {}".format(*c["at_2mstar"])])
                log(f"C {key}: std {std:.4f} q99.9 {q999:.3f} max {mx:.3f} top1 {agree / len(H) * 100:.2f}% m* {mstar:.3f} "
                    f"[{time.time() - t0:.0f} s]")
    tE = md(["lang", "coarse", "err std", "|err| p99.9", "|err| max", "RMS err by row-norm quintile (low..high)", "corr(norm, tok RMS)",
             "top-1 agree"], rowsE)
    tM = md(["lang", "coarse"] + [f"m={m}" for m in MS], rowsM)
    tS = md(["lang", "coarse", "m* (smallest always-inside)", "set at m*: mean/p99/max", "set at 2m*: mean/p99/max"], rowsS)
    log(f"\nC1 coarse - exact (exact = bfp8 table x h; {a.nc} clips per language)\n" + tE)
    log("\nC2 exact argmax inside {coarse >= coarse max - m}: % of steps (set size mean/p99/max)\n" + tM)
    log("\nC3\n" + tS)
    RES["C"] = C

out = f"{CD}/tq_res_{a.parts}_{int(time.time())}.json"
json.dump(RES, open(out, "w"), indent=1)
log(f"saved {out}; total {time.time() - T_START:.0f} s")
