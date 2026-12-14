"""Can an alarm computed from the hot logits alone predict that a cold column wins the table argmax?

  decode:   python3 /work/vocab_alarm.py --lang en --split train --n 300
            -> /work/cer_debug/vocab_alarm_<lang>_<split>.npz  (per-step records, one set per hot size N)
  evaluate: python3 /work/vocab_alarm.py --lang en --eval [--hot 1280 2560 5120 10240]
            (thresholds / logistic regression fitted on train, applied unchanged to dev)

Decoding: PyTorch float32, greedy, restricted to the table = keep_<lang>_100 minus generation_config.suppress_tokens
(end of text always in); begin_suppress_tokens masked at the first generated position; max 224 new tokens.
Hot set of size N = the N table tokens with the highest corpus count (end of text and begin-suppressed tokens forced in).
"""
import argparse, json, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--lang", default="en")
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--hot", type=int, nargs="+", default=None)
ap.add_argument("--eval", action="store_true")
ap.add_argument("--show", type=int, default=3, help="print greedy vs reference text for this many clips")
a = ap.parse_args()
HOT = a.hot or ([1280, 2560, 5120, 10240] if a.lang == "en" else [1280, 2560, 5120])
OUT = "/work/cer_debug/vocab_alarm_{}_{}.npz"
FEATS = ["top1", "margin", "p1", "ent", "lse"]


# ------------------------------------------------------------------------------------------------------------ decode
def decode():
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_num_threads(8)
    REPO = "openai/whisper-large-v3-turbo"
    proc = WhisperProcessor.from_pretrained(REPO)
    hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
    tok, gen = proc.tokenizer, hf.generation_config
    EOT = hf.config.eos_token_id
    sup = set(gen.suppress_tokens or [])
    bsup = sorted(set(gen.begin_suppress_tokens or []))
    keep = json.load(open(f"/work/vocab/keep_{a.lang}_100.json"))
    cols = sorted(set(t for t in keep if t not in sup) | {EOT})
    T = len(cols)
    cols_t = torch.tensor(cols)
    counts = np.load(f"/work/vocab/counts_{a.lang}.npy").astype(np.float64)
    sc = counts[cols].copy()
    sc[[j for j, t in enumerate(cols) if t == EOT or t in bsup]] = np.inf
    order = np.argsort(-sc, kind="stable")                       # table index ranked by priority
    hotmask = {N: torch.zeros(T, dtype=torch.bool) for N in HOT}
    for N in HOT:
        hotmask[N][torch.from_numpy(order[:N].copy())] = True
    first_bad = torch.tensor([t in bsup for t in cols])
    print(f"INFO {a.lang}: keep {len(keep)}, table {T} columns ({len(set(keep) & sup)} suppressed removed); "
          f"begin_suppress {bsup} in table: {[t in cols for t in bsup]}", flush=True)
    pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{a.lang}|>", "<|transcribe|>", "<|notimestamps|>"])
    W = hf.proj_out.weight.detach()[cols_t].contiguous()       # [T, 1280]

    meta = json.load(open(f"/work/fleurs_{a.lang}_{a.split}/meta.json"))
    sel = meta[::max(1, len(meta) // a.n)][:a.n]
    R = {k: [] for k in ["clip", "pos", "prev", "tok", "is_eot"]}
    F = {N: {k: [] for k in ["cold", "top1", "top2", "maxcold", "p1", "ent", "lse"]} for N in HOT}
    t0 = time.time()
    with torch.no_grad():
        for ci, m in enumerate(sel):
            audio, _ = sf.read(f"/work/fleurs_{a.lang}_{a.split}/{m['file']}", dtype="float32")
            f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
            enc = hf.model.encoder(f)
            ids, pkv, out_ids = torch.tensor([pre]), None, []
            for step in range(224):
                o = hf.model.decoder(input_ids=ids, encoder_hidden_states=enc.last_hidden_state,
                                     past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                h = o.last_hidden_state[0, -1]
                lg = W @ h                                        # [T] float32
                if step == 0:
                    lg = lg.masked_fill(first_bad, -float("inf"))
                j = int(lg.argmax())
                t = cols[j]
                R["clip"].append(ci); R["pos"].append(step); R["tok"].append(t); R["is_eot"].append(t == EOT)
                R["prev"].append(out_ids[-1] if out_ids else pre[-1])
                for N in HOT:
                    hm = hotmask[N]
                    hl, cl = lg[hm], lg[~hm]
                    t2 = torch.topk(hl, 2).values
                    ls = torch.logsumexp(hl, 0)
                    lp = hl - ls
                    p = lp.exp()
                    ent = -(p * torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))).sum()
                    d = F[N]
                    d["cold"].append(not bool(hm[j])); d["top1"].append(float(t2[0])); d["top2"].append(float(t2[1]))
                    d["maxcold"].append(float(cl.max())); d["p1"].append(float(torch.exp(t2[0] - ls)))
                    d["ent"].append(float(ent)); d["lse"].append(float(ls))
                out_ids.append(t)
                if t == EOT:
                    break
                ids = torch.tensor([[t]])
            if ci < a.show:
                print(f"  HYP {tok.decode(out_ids, skip_special_tokens=True).strip()}\n  REF {m['ref']}", flush=True)
            if ci % 20 == 0 or ci == len(sel) - 1:
                print(f"INFO clip {ci + 1}/{len(sel)} steps {len(R['tok'])} "
                      + " ".join(f"cold@{N}={np.mean(F[N]['cold']) * 100:.2f}%" for N in HOT)
                      + f" {time.time() - t0:.0f} s", flush=True)
    save = {k: np.asarray(v) for k, v in R.items()}
    for N in HOT:
        for k, v in F[N].items():
            save[f"{k}_{N}"] = np.asarray(v, dtype=bool if k == "cold" else np.float32)
    save["hot"] = np.asarray(HOT); save["n_clips"] = len(sel); save["n_table"] = T
    np.savez(OUT.format(a.lang, a.split), **save)
    print(f"INFO saved {OUT.format(a.lang, a.split)}: {len(sel)} clips, {len(R['tok'])} steps, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------- evaluate
def feats(z, N):
    return np.stack([z[f"top1_{N}"], z[f"top1_{N}"] - z[f"top2_{N}"], z[f"p1_{N}"], z[f"ent_{N}"], z[f"lse_{N}"]], 1).astype(np.float64)


def fit_lr(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    try:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=10.0, class_weight="balanced", max_iter=5000).fit(Xs, y)
        w, b = m.coef_[0], m.intercept_[0]
    except ImportError:                                           # plain gradient descent, balanced weights
        w, b = np.zeros(X.shape[1]), 0.0
        cw = np.where(y, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
        for _ in range(5000):
            p = 1 / (1 + np.exp(-(Xs @ w + b)))
            g = cw * (p - y)
            w -= 0.1 * Xs.T @ g / len(y); b -= 0.1 * g.mean()
    return lambda X: ((X - mu) / sd) @ w + b


def evaluate():
    tr, dv = (np.load(OUT.format(a.lang, s)) for s in ("train", "dev"))
    hot = [int(N) for N in tr["hot"] if int(N) in HOT]
    for name, z in (("train", tr), ("dev", dv)):
        print(f"{a.lang} {name}: {int(z['n_clips'])} clips, {len(z['tok'])} steps (table {int(z['n_table'])}); cold-winner rate "
              + ", ".join(f"N={N}: {z[f'cold_{N}'].mean() * 100:.3f}% ({z[f'cold_{N}'].sum()})" for N in hot))
    RECALLS = [0.99, 0.995, 0.999, 1.0]
    print("\nalarm rate (% of all steps) needed for recall R on train; dev = (alarm %, recall %) with the train threshold")
    print(f"{'rule':<10}{'N':>6}{'cold tr':>9}{'cold dv':>9} | " + "".join(f"{'R=' + str(r * 100) + '%':>10}" for r in RECALLS)
          + " | " + "".join(f"{'dev@' + str(r * 100):>18}" for r in RECALLS))
    for rule in ["top1<t", "margin<t", "p1<t", "ent>t", "logreg"]:
        for N in hot:
            Xt, Xd = feats(tr, N), feats(dv, N)
            yt, yd = tr[f"cold_{N}"], dv[f"cold_{N}"]
            if not yt.any():
                print(f"{rule:<10}{N:>6}{yt.mean() * 100:>8.2f}%{yd.mean() * 100:>8.2f}% | no cold winners on train: no threshold")
                continue
            if rule == "logreg":
                f = fit_lr(Xt, yt)
                st, sd_ = f(Xt), f(Xd)
            else:                                              # score: higher = more alarming
                c = {"top1<t": 0, "margin<t": 1, "p1<t": 2, "ent>t": 3}[rule]
                sgn = 1 if rule == "ent>t" else -1
                st, sd_ = sgn * Xt[:, c], sgn * Xd[:, c]
            pos = np.sort(st[yt])
            cells, dcells = [], []
            for r in RECALLS:
                k = int(np.floor((1 - r) * len(pos) + 1e-9))      # may miss k positives
                thr = pos[k] if len(pos) else np.inf
                al = st >= thr
                cells.append(f"{al.mean() * 100:>10.2f}")
                ad = sd_ >= thr
                dcells.append(f"{ad.mean() * 100:>8.2f} /{(ad[yd].mean() * 100 if yd.any() else float('nan')):>7.2f}%")
            print(f"{rule:<10}{N:>6}{yt.mean() * 100:>8.2f}%{yd.mean() * 100:>8.2f}% | " + "".join(cells) + " | " + "  ".join(dcells))
    # oracle reference: the share of cold winners whose cold max beats the hot top-1 by a small margin, etc.
    print("\ncold winners: hot top-1 logit / hot p1 quantiles (train), vs all steps")
    for N in hot:
        y = tr[f"cold_{N}"]
        for k in ("top1", "p1"):
            v = tr[f"{k}_{N}"]
            print(f"  N={N} {k}: cold q[0,10,50,90,100]={np.round(np.quantile(v[y], [0, .1, .5, .9, 1]), 3) if y.any() else '-'}"
                  f"  all q[1,10,50]={np.round(np.quantile(v, [.01, .1, .5]), 3)}")


if a.eval:
    evaluate()
else:
    decode()
