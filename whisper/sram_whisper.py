"""Whisper large-v3-turbo on Blackhole: tt-metal's encoder + the SRAM-resident decoder (sram_decoder.py), greedy.

  cd /tt && python3 /work/sram_whisper.py <language> <clip_dir> <out.jsonl> --keep vocab/keep_ja_100.json [--limit N]
  two languages in one process (per-request switch), clips of both sets alternating:
  ... ja /work/fleurs_ja <out.jsonl> --keep /work/vocab/keep_ja_100.json --lang2 en --keep2 /work/vocab/keep_en_script.json
      --clips2 /work/fleurs_en [--limit N]
  Keep lists (recommended since 2026-12-14): Japanese vocab/keep_ja_100.json; English vocab/keep_en_script.json (every
  ASCII and accented-Latin token, no frequency threshold: keep_en_100.json is 29 us per token faster but loses
  0.3 - 0.5 pt WER on audio whose transcripts are not Wikipedia-like, measured on held-out sets).

Languages: each has its own vocabulary table, its own SRAM image (the arena with its table; the 4 layers' bytes are
the same in every image) and its own per-token trace. The image is loaded by the reload after the encoder that runs
for every utterance anyway. A table too big for the vocabulary ring (English: 34k tokens) is split: the most frequent
tokens (vocab/counts_<language>.npy) in SRAM, the rest in DRAM through a stock matmul; logits = [hot | cold].

Per utterance: host mel features -> tt-metal encoder (traced) -> cross-attention K/V of the 4 layers written to the
decoder's caches -> token loop: one trace execution per token (embedding -> 4 layers -> final norm -> vocabulary
table -> argmax -> fed back on the device). The host only reads the sampled token to detect the end.

Repetition fallback (--fallback on, as openai-whisper / faster-whisper's temperature fallback, trigger = compression
ratio > 2.4 only): a greedy pass whose text compresses too well, or that an early-stop rule aborts while the tokens
arrive, is decoded again with temperature sampling (0.2, 0.4, ..., 1.0; one sample each) driven by the host: same
per-token trace, the host reads that step's logits (kept in DRAM by the trace), samples and overwrites the token.
First line of defence (--loop-escape on): when the loop rule fires in the greedy pass, rewind to the second copy of
the repeated p-gram, ban its first token at that position, continue the fast loop (at most 5 times per clip).
Stock-phrase guard (--guard phrase, the default since 2026-12-14; --guard off = the path without it, exactly): a greedy
output that is a stock phrase ("Thank you.", "ご視聴ありがとうございました"; STOCK_PHRASES) on >= 2 s of audio is decoded
again in timestamp mode and the text of that pass is returned, unless it hit the token limit, tripped the loop rule,
is empty or is itself a stock phrase (then the original is kept). No clip of the six FLEURS sets triggers it.
Timestamp mode (decode_timestamps; also the long-audio path of serve.py): prompt without <|notimestamps|>, the encoder
output and cross-attention K/V of the utterance stay on the card. transformers' timestamp rules are applied on the card
by the vocabulary program (TS_RULES=card, the default; the pass free-runs like the greedy loop) or by the host to the
logits of each step (TS_RULES=host, the reference); same token ids (ts_test.py, docs/TIMESTAMP_RULES.md).
Environment: TS_RULES (card | host | shadow) and the other switches documented next to their definitions below.
"""
import argparse, collections, copy, json, os, sys, time, unicodedata, zlib
import numpy as np
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.tt.whisper_generator import EncoderTraceState, run_encoder_traced_or_eager
from models.demos.audio.whisper.demo import demo as D

REPO = "openai/whisper-large-v3-turbo"
CR_MAX = 2.4                                   # openai-whisper's compression_ratio_threshold
TEMPS = (0.2, 0.4, 0.6, 0.8, 1.0)              # retry temperatures (after the greedy pass at 0.0)
CAP_RESET = os.environ.get("CAP_RESET", "1") != "0"   # defined token / position before a language's first capture (decode)
# TOK_RD: how the host gets the tokens of the free-running loop (and the first token behind the prompt).
#   0: from_device(hist / tok, blocking=False) + record_event per trace replay (each puts a worker barrier and a
#      prefetcher stall into the command queue: about 4.2 us of device time per replay).
#   poll (default): the vocabulary program's collector writes a 16-byte record [table column, position, generation,
#      tag] into a 16-slot ring in its L1 (vocab_prog.py / vp_io.cpp VP_TOKRD); the host reads the slot of the
#      position it waits for with ttnn.cluster.read_from_core until the tag of (current generation, position) is
#      there. The command queue carries no reads: the card never waits for the host. The generation (a DRAM word,
#      read by every vocabulary step) is raised by the host wherever positions start over (decode, _goto, first-token
#      redo), in queue order, so records of steps queued before (run-ahead past the end, a previous utterance or
#      language, a rewind) can never match.
TOK_RD = os.environ.get("TOK_RD", "poll")
# TS_RULES: how decode_timestamps() applies Whisper's timestamp rules (design: docs/TIMESTAMP_RULES.md, model: ts_rules.py).
#   card (default): the vocabulary program applies the rules (kernel define VP_TSR) and the timestamp-mode loop
#      free-runs on the card like the greedy loop (TOK_RD=poll records); a token the card flags "undecided" (rule (4)
#      within 2^-10 of its threshold, or an out-of-range logit) is decided again by the host like a loop-escape rewind.
#      Same token ids as host (checked on all FLEURS test clips, long audio and interleaved passes; ts_test.py).
#   host: the host-driven pass as before (per token: one blocking step, logits read, rules on the host); the reference.
#   shadow (test): host-driven pass with the rules + logits program: at every token the card's choice, flags and next
#      state are compared with the host's rule, the state transition and the bit-true model (self.ts_stats).
#   card / shadow need TOK_RD=poll (lookahead > 1) and the prompt trace; otherwise, and for a table without every
#   timestamp token, decode_timestamps() is the host-driven pass. With host nothing new is allocated or captured.
TS_RULES = os.environ.get("TS_RULES", "card")
assert TS_RULES in ("host", "card", "shadow"), f"TS_RULES={TS_RULES}"

# --guard phrase: a no-timestamp output that is one of these stock phrases (after _norm_phrase) on audio of at least
# GUARD_MIN_S seconds is decoded again in timestamp mode (decode_timestamps). Edit the lists here.
STOCK_PHRASES = {
    "en": ("thank you", "thank you very much", "thanks for watching", "thank you for watching", "you", "bye"),
    "ja": ("ご視聴ありがとうございました", "ありがとうございました"),
}
GUARD_MIN_S = 2.0


def _norm_phrase(text):
    """Lower case, punctuation and white space stripped at both ends."""
    s = text.lower()
    cut = lambda c: c.isspace() or unicodedata.category(c).startswith("P")
    i, j = 0, len(s)
    while i < j and cut(s[i]):
        i += 1
    while j > i and cut(s[j - 1]):
        j -= 1
    return s[i:j]


def compression_ratio(text):
    """openai-whisper's compression_ratio: utf-8 bytes / zlib-compressed bytes."""
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0


class EarlyStop:
    """Abort a runaway while its tokens arrive. Chosen offline (fb_rule_eval.py) over 5,850 decoded sequences:
    (B) the last p tokens (p <= 10) repeated 6 times back to back (passing sequences: at most 2 copies), checked after
    every token; (A) compression ratio of the text so far > 2.4, checked every 8 tokens from 24 tokens on (passing
    prefixes: at most 1.62). Neither fired on any passing sequence."""
    P, R, A_FROM, A_EVERY = 10, 6, 24, 8

    def __init__(self, decode):
        self.decode = decode

    def __call__(self, ids):
        """ids: token ids so far (no end of text). None = go on; ("B", p) = loop of period p; ("A", 0) = ratio."""
        t = len(ids)
        for p in range(1, self.P + 1):
            if t < p * self.R:
                break
            g = ids[t - p:]
            if all(ids[t - p * (j + 1):t - p * j] == g for j in range(1, self.R)):
                return ("B", p)
        if t >= self.A_FROM and t % self.A_EVERY == 0 and compression_ratio(self.decode(ids)) > CR_MAX:
            return ("A", 0)
        return None


# Decoder options used unless --opt overrides them: the recommended configuration.
#   fused=1      our gather-matmul program with bias / stream accumulation / GELU folded in
#   vocab=dram   whole vocabulary table in DRAM; core rows 8-9 become the attention ring
#   xattn=1      cross attention on keys/values resident on the attention ring (xattn_rows=4: four score rows per tile)
#   lnf=1        layer norms fused into the matmuls that follow them
#   sattn=1      self attention on caches resident on the attention ring (256 positions)
# The earlier configuration is --opt vocab=sram --opt xattn=0 --opt lnf=0 --opt sattn=0.
DEC_DEFAULTS = dict(mm_fp32=1, fused=1, vocab="dram", xattn=1, xattn_rows=4, lnf=1, sattn=1, merged=1, vp=1, lnp="hifi2")


class SramWhisper:
    def __init__(self, dev, language, keep, opts=None, max_new=224, suppress="hf", lookahead=1, host_encoder=False,
                 fallback=True, logits_dram=True, retry_stop=True, loop_escape=True, max_rewinds=5, more=None, hot_counts=None,
                 prompt_trace=True):
        """more: {language: keep} for further languages; hot_counts: {language: token counts} to rank the tokens held in
        SRAM when a table does not fit there."""
        self.dev, self.max_new, self.lookahead = dev, max_new, lookahead
        self.fallback, self.logits_dram, self.retry_stop = fallback, logits_dram, retry_stop
        self.loop_escape, self.max_rewinds = loop_escape, max_rewinds
        self.prompt_trace, self.ptrace, self.ptok, self.pos0 = prompt_trace, None, None, None
        self.drain, self._late = False, None     # drain=True: wait for the steps queued past the end (previous behaviour)
        self.force_loop = None          # debug (stress test): (emitted tokens before forcing, forced tokens)
        self.proc = WhisperProcessor.from_pretrained(REPO)
        hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
        self.cfg = hf.config
        sd = {k: v.clone() for k, v in hf.state_dict().items() if k.startswith(("model.decoder.", "proj_out."))}
        self.mapper = ttnn.ReplicateTensorToMesh(dev)
        gen = hf.generation_config
        # tokens the model may emit: the kept vocabulary minus what generation suppresses everywhere
        # (suppress="hf": generation_config.suppress_tokens as HF/OpenAI do; "none": nothing, as tt-metal's demo does)
        sup = set(gen.suppress_tokens or []) if suppress == "hf" else set()
        self.begin_suppress = set(gen.begin_suppress_tokens or [])
        self.eos = self.cfg.eos_token_id
        # timestamp mode (decode_timestamps, --guard): <|notimestamps|>, first timestamp token <|0.00|>, latest first one
        self.nots, self.max_init_ts = gen.no_timestamps_token_id, gen.max_initial_timestamp_index
        self.guard = "phrase" if logits_dram else "off"   # the pass needs the per-token trace that leaves its logits
        self._guard_ok = {}                               # per language: the table holds every timestamp token
        langs = {language: keep, **(more or {})}

        def score(lang):                         # SRAM priority; end of text and the first-token rule's tokens always
            if (hot_counts or {}).get(lang) is None:
                return None
            c = np.asarray(hot_counts[lang], dtype=np.float64).copy()
            c[[self.eos] + sorted(self.begin_suppress)] = np.inf
            return c
        self.L, self.lang = {}, None
        for i, (lang, kp) in enumerate(langs.items()):
            out = [t for t in kp if t not in sup]
            if i == 0:
                # decoder first: its arena must sit at the top of L1 before anything else is allocated
                self.dec = S.SramDecoder(dev, sd, out, {**DEC_DEFAULTS, **(opts or {})}, hot_score=score(lang))
                tab = self.dec.tab
            else:
                tab = self.dec.add_table(out, score(lang))   # same SRAM bytes as the first table
            if i and self.dec.vdram and self.dec.vp is None:   # vocab=dram: no table in SRAM, one image for all languages
                self.dec.arena.images[lang] = self.dec.arena.home
            else:
                self.dec.arena.save(lang)        # DRAM copy of every core's SRAM contents, for reloading after the encoder
            self.loaded = lang                   # whose image the SRAM holds now
            n = tab["n_table"]
            prompt = [self.cfg.decoder_start_token_id] + [t for _, t in self.proc.get_decoder_prompt_ids(language=lang, task="transcribe")]
            # table index -> token id; rows after the table hold the forced prompt tokens (never produced by the argmax)
            idx2tok = torch.tensor(tab["cols"] + prompt)
            emb = sd["model.decoder.embed_tokens.weight"].float()[idx2tok]
            self.L[lang] = dict(
                tab=tab, idx2tok=idx2tok, prefix=[n + j for j in range(len(prompt))],
                first_bad=torch.tensor([int(t) in self.begin_suppress for t in idx2tok[:n]]),
                pad_cols=tab["pad"],                             # padded copies of a column: never sampled
                tok2idx={t: j for j, t in enumerate(tab["cols"]) if not tab["pad"][j]},   # token id -> table index
                embed=ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
                trace=None, trace_lg=None,        # the token step; the same leaving the logits (host-driven paths)
                trace2=None,                      # TRACE_STEPS=2: two token steps (the greedy loop)
                logits=None,                      # logits: the trace's logits (DRAM, row major), read when sampling
                ptrace=None, ptok=None)           # the forced prompt as its own trace (_capture_prompt)
            print(f"INFO {lang}: table {len(out)} tokens -> {n} columns" +
                  (f" ({tab['n_hot']} in SRAM, {n - tab['n_hot']} in DRAM)" if tab["cold"] is not None else "") +
                  f" (+{len(prompt)} prompt rows in the embedding), suppress={suppress} ({len(set(kp) & sup)} kept tokens removed)", flush=True)
        self.default_lang = language
        self._select(language)
        self.early_stop = EarlyStop(lambda ids: self.proc.decode(ids, skip_special_tokens=True))
        # diagnostic: the original float32 encoder on the host instead of the card's encoder
        self.host_enc = copy.deepcopy(hf.model.encoder).float().eval() if host_encoder else None
        # tt-metal model (encoder + position embedding); its LM head and its own caches are not used
        self.params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), self.cfg, dev, self.mapper, max_seq_len=32)
        ttnn.deallocate(head)
        self.enc_state = EncoderTraceState()
        self.enc_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S.S_ENC, S.DM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                      ttnn.DRAM_MEMORY_CONFIG)
        self.pos_embed = self.params.decoder.embed_positions.weight
        # merged=1: the first layer's program reads the token and position rows itself (row-major tables in DRAM)
        self.pembed = ttnn.from_torch(sd["model.decoder.embed_positions.weight"].float(), dtype=ttnn.bfloat16,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=dev) if self.dec.merged else None
        dram = lambda shape, dt: ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT).to(dev, ttnn.DRAM_MEMORY_CONFIG)
        self.tok, self.pos1, self.pos20 = dram((1, 1), ttnn.uint32), dram((1, 1), ttnn.uint32), dram((S.H,), ttnn.int32)
        # TRACE_STEPS=2 (default; 1 = one step per trace as before): the greedy loop replays a trace of two token steps.
        # Every trace replay starts with a barrier (tt-metal waits for all cores, resets their launch state and only then
        # writes the first program's kernel config, binaries included): about 6.7 us between the vocabulary program and
        # the next layer 0 that a boundary inside a trace does not have. The vocabulary program also writes each token
        # to row (position & 1) of self.hist, which the host reads once per replay.
        # LAUNCH_FIX=0: TRACE_STEPS=1 and fused.py DL_CFG_PAD=0 by default (the programs and traces of before).
        dflt = "2" if os.environ.get("LAUNCH_FIX", "1") != "0" else "1"
        self.steps2 = os.environ.get("TRACE_STEPS", dflt) == "2" and self.dec.merged and self.dec.vp is not None
        self.hist = dram((2, 16), ttnn.uint32) if self.steps2 else None
        # TOK_RD=poll: the generation word (allocated before any capture, like every tensor a trace names)
        self.poll = TOK_RD == "poll" and self.dec.merged and self.dec.vp is not None and lookahead > 1
        assert TOK_RD in ("0", "poll"), f"TOK_RD={TOK_RD}"
        # the ring holds 16 positions (slot = position & 15): the card runs at most (steps per entry) * lookahead
        # positions ahead of the one the host waits for, which must stay below 16 or a record is overwritten unread
        assert not self.poll or (2 if self.steps2 else 1) * lookahead < 16, f"TOK_RD=poll: lookahead {lookahead} too deep for a 16-slot ring"
        # TOKRD_TS=1 (measurement, tokrd_tail.py): the records and a second ring with the collector's clock, also with
        # TOK_RD=0 (the host then still reads the tokens with from_device + record_event)
        ts = os.environ.get("TOKRD_TS", "0") == "1" and self.dec.merged and self.dec.vp is not None
        self.tokring = self.poll or ts
        self.gen, self.gen_t, self.ring = 0, None, None
        if self.tokring:
            self.gen_t = dram((1, 1), ttnn.uint32)
            self.dec.vp.tokrd = self.gen_t
            self.dec.vp.tokts = ts
            self.ring = self.dec.vp.ring()
        # sattn=1: our self-attention program holds SA_T (256) cache positions and clamps a higher one to SA_T - 1,
        # while layer 0 adds the position embedding of the real position. No step may run at a position >= SA_T,
        # including the steps queued ahead of the host and discarded (POS_CHECK=0: the previous check only).
        self.sa_t = None
        if self.dec.opts.get("sattn"):
            from fused import SA_T
            if os.environ.get("POS_CHECK", "1") != "0":
                self.sa_t = SA_T
                hi = self._max_pos()
                assert hi < SA_T, (f"sattn=1 holds {SA_T} positions: max_new {max_new} with lookahead {lookahead} "
                                   f"({'two' if self.steps2 else 'one'}-step traces) queues steps up to position {hi}")
            else:
                assert max_new + 8 <= SA_T, f"sattn=1 holds {SA_T} positions: max_new must be <= {SA_T - 8}"
        if prompt_trace:
            # constants of the prompt trace (_capture_prompt). They must exist before the first trace is captured: a
            # tensor allocated later can land where an earlier trace keeps its intermediates and is then overwritten
            # by every replay of that trace.
            const = lambda shape, dt, v: ttnn.from_torch(torch.full(shape, v, dtype=torch.int32), dtype=dt,
                                                         layout=ttnn.ROW_MAJOR_LAYOUT).to(dev, ttnn.DRAM_MEMORY_CONFIG)
            self.pos0 = const((S.H,), ttnn.int32, 0)
            for st in self.L.values():
                st["ptok"] = [const((1, 1), ttnn.uint32, t) for t in st["prefix"]]
            self.ptok = self.L[self.lang]["ptok"]
        self.redo = 0
        # TS_RULES=card / shadow: the rules' state (one DRAM page; allocated before the first capture, like the constants
        # above) and per language its initial value (copied by the timestamp-mode prompt trace) and table ranges
        self.ts_mode = TS_RULES if (TS_RULES != "host" and self.poll and prompt_trace and self.dec.merged) else "host"
        self.ts_state, self.ts_undecided, self.ts_last, self.ts_stats = None, 0, None, None
        if self.ts_mode != "host":
            import ts_rules as TR
            self.ts_state = self._ts_tensor([0] * 8)
            for lang, st in self.L.items():
                vt = st["tab"]["vp"]
                try:
                    cfg = TR.Cfg.from_cols(st["tab"]["cols"], vt["n_valid"], self.eos, self.nots, self.max_init_ts)
                except (ValueError, AssertionError) as e:
                    print(f"INFO TS_RULES={self.ts_mode}: {lang} table without the timestamp layout ({e}); host-driven there", flush=True)
                    cfg = None
                st.update(ts_cfg=cfg, ts_init=self._ts_tensor(TR.state_init(cfg)) if cfg else None,
                          ts_ptrace=None, ts1=None, ts2=None, ts_lg=None, ts_masks=None)
                if cfg is not None:
                    self.dec.vp.ts_info(vt, cfg)
        del hf

    def _max_pos(self):
        """Highest position any token step can run at (prompt of P tokens at 0 .. P - 1; the step at P - 1 + j emits
        out[j]; a step runs only while len(out) <= max_new - 1). Blocking paths (lookahead 1, sampling, rewind, first
        token redo): one step at P - 1 + len(out) -> P + max_new - 2. Free-running loop (_fast, decode) with k =
        lookahead entries of s steps (s = 2 with two-step traces): an entry is queued while len(out) = L <= max_new - 1
        and k - 1 entries are outstanding, at qpos = P - 1 + L + s (k - 1), its last step at qpos + s - 1
        -> P + max_new - 3 + s k (defaults P = 4, max_new = 224, k = 2, s = 2: 229). Without a rewind L is odd at every
        queue with s = 2, so an odd max_new stays one below; a rewind can leave L of either parity."""
        P = max(len(st["prefix"]) for st in self.L.values())
        hi = P + self.max_new - 2
        if self.lookahead > 1:
            hi = max(hi, P + self.max_new - 3 + (2 if self.steps2 else 1) * self.lookahead)
        return hi

    def _select(self, lang):
        """Per-language state for the next utterance (table, token maps, embedding, trace). The SRAM image is loaded by
        the reload in encode()."""
        if lang == self.lang:
            return
        if self.lang is not None:
            self.L[self.lang].update(trace=self.trace, trace_lg=self.trace_lg, logits=self.logits, ptrace=self.ptrace, ptok=self.ptok,
                                     trace2=self.trace2)
        st = self.L[lang]
        for k in ("idx2tok", "prefix", "first_bad", "pad_cols", "tok2idx", "embed", "trace", "trace_lg", "logits", "ptrace", "ptok",
                  "trace2"):
            setattr(self, k, st[k])
        self.dec.use(st["tab"])
        self.lang = lang

    # ---- per utterance ------------------------------------------------------------------------------------------
    def encode(self, audio):
        """The encoder gets the SRAM: the decoder's arena is released, tt-metal's front end and encoder run as shipped,
        the cross-attention keys/values go to the DRAM caches, then every core reloads its decoder weights from DRAM."""
        t0 = time.perf_counter()
        ff = getattr(self, "feat_fast", None)          # --features fast: feat_fast.FastLogMel (bit-identical log-mel)
        feats = ff(audio) if ff is not None else self.proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        t1 = time.perf_counter()
        pipe = getattr(self, "enc_pipe", None)         # --enc-mode trace: front end + encoder + K/V as one trace
        if pipe is not None and self.host_enc is None:
            host = pipe.host_features(feats, n=getattr(ff, "last_n", None) if ff is not None else None)
            self.dec.arena.release()
            pipe.run(host)
            # STAGE_SYNC=0 (default): the host does not wait between the stages - the restore (and, in decode(), the
            # prompt and the loop's first steps) is queued behind the encoder's trace; enc_ms / reload_ms are then
            # the host's time to queue them and the device time of all three shows up in prefix_ms.
            # STAGE_SYNC=1 waits after each stage: separate stage times, 0.2 ms more per utterance.
            wait = os.environ.get("STAGE_SYNC", "0") != "0"
            if wait:
                ttnn.synchronize_device(self.dev)
            t2 = time.perf_counter()
            if not self.dec.arena.restore(self.lang, fresh=pipe.staged if os.environ.get("ARENA_RD", "2") == "2" else ()):
                pipe.copies()                          # (ARENA_RD=2: the restore program reads K/V into their views itself)
            self.loaded = self.lang
            if wait:
                ttnn.synchronize_device(self.dev)
            t4 = time.perf_counter()
            # enc_ms = host conversion + front end + encoder + cross K/V (one trace); kv_ms not separable
            return dict(feat_ms=(t1 - t0) * 1e3, enc_ms=(t2 - t1) * 1e3, kv_ms=0.0, reload_ms=(t4 - t2) * 1e3)
        if self.host_enc is not None:
            with torch.no_grad():
                enc = self.host_enc(feats.float()).last_hidden_state[0]
            t2 = time.perf_counter()
            if self.loaded != self.lang:
                self.dec.arena.release(); self.dec.arena.restore(self.lang); self.loaded = self.lang
            # K/V computed on the host in float32, stored 8-bit in the DRAM caches (xattn=1: in the SRAM views of
            # rows 8-9, hence after any restore)
            self.dec.set_encoder(enc)
            ttnn.synchronize_device(self.dev)
            t3 = time.perf_counter()
            return dict(feat_ms=(t1 - t0) * 1e3, enc_ms=(t2 - t1) * 1e3, kv_ms=(t3 - t2) * 1e3, reload_ms=0.0)
        self.dec.arena.release()
        emb = F.preprocess_encoder_inputs(self.cfg, feats.unsqueeze(1), parameters=self.params.encoder, device=self.dev,
                                          weights_mesh_mapper=self.mapper, input_mesh_mapper=self.mapper)
        enc = run_encoder_traced_or_eager(self.dev, self.cfg, self.params.encoder, 1, emb, enable_encoder_trace=True,
                                          trace_state=self.enc_state)
        ttnn.copy(enc, self.enc_out)
        ttnn.synchronize_device(self.dev)
        t2 = time.perf_counter()
        xattn = getattr(self.dec.layers[0], "ar", None) is not None
        staged = []                              # xattn=1: (DRAM temporary, SRAM view) to move after the restore
        dram = ttnn.DRAM_MEMORY_CONFIG
        for i, layer in enumerate(self.dec.layers):
            k, v = F.calculate_key_values(self.cfg, self.enc_out, parameters=self.params.decoder.layers[i].encoder_attn)
            if xattn:
                # resident layout of the cross-attention program (fused.xattn): keys transposed [1,H,64,1536] and scaled
                # by 1/sqrt(64), values [1,H,1536,64], frames 1500..1535 zero, 8-bit. Prepared in DRAM while the encoder
                # still owns the SRAM; the views on rows 8-9 are rewritten by the restore, so they are filled after it.
                pad = S.S_PAD - S.S_ENC
                kt = ttnn.transpose(k, -2, -1, memory_config=dram)
                kt2 = ttnn.multiply(kt, S.D ** -0.5, memory_config=dram)
                kt3 = ttnn.pad(kt2, [(0, 0), (0, 0), (0, 0), (0, pad)], 0.0, memory_config=dram)
                v3 = ttnn.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)], 0.0, memory_config=dram)
                for t in (kt, kt2):
                    ttnn.deallocate(t)
                for src, dst in ((kt3, layer.kt), (v3, layer.vt)):
                    y = ttnn.typecast(src, dst.dtype, memory_config=dram) if src.dtype != dst.dtype else src
                    if y is not src:
                        ttnn.deallocate(src)
                    staged.append((y, dst))
                ttnn.deallocate(k); ttnn.deallocate(v)
                continue
            for src, dst in ((k, layer.kx), (v, layer.vx)):
                x = ttnn.reshape(src, (S.H, 1, S.S_ENC, S.D))                    # [1, H, S, d] -> [H, 1, S, d] (one user)
                y = ttnn.pad(x, [(0, 0), (0, 0), (0, S.S_PAD - S.S_ENC), (0, 0)], 0.0)
                if y.dtype != dst.dtype:
                    y = ttnn.typecast(y, dst.dtype)
                ttnn.copy(y, dst)
                ttnn.deallocate(y)
            ttnn.deallocate(k); ttnn.deallocate(v)
        del emb
        ttnn.synchronize_device(self.dev)
        t3 = time.perf_counter()
        self.dec.arena.restore(self.lang)
        self.loaded = self.lang
        for src, dst in staged:                  # DRAM -> the resident views on rows 8-9
            ttnn.copy(src, dst)
            ttnn.deallocate(src)
        ttnn.synchronize_device(self.dev)
        t4 = time.perf_counter()
        return dict(feat_ms=(t1 - t0) * 1e3, enc_ms=(t2 - t1) * 1e3, kv_ms=(t3 - t2) * 1e3, reload_ms=(t4 - t3) * 1e3)

    # ---- token loop ---------------------------------------------------------------------------------------------
    def _step(self, keep_logits=False, capture=False, dump=True):
        """One token step. With the vocabulary program (vp=1) the argmax and the feedback are inside it; dump=False is
        the fast step (logits never leave the cores), dump=True also leaves them in DRAM (self.logits)."""
        d = self.dec
        if d.merged and d.vp is not None:
            lg = d.step_merged(self.pos20, dict(tok=self.tok, embed=self.embed, pembed=self.pembed, hist=self.hist),
                               logits="dump" if dump else True)
            if capture and dump:
                self.logits = lg
            return ttnn.to_torch(lg).float().reshape(-1)[:d.n_table] if keep_logits else None
        if d.merged:                                        # one launch per layer, embedding and final norm included
            logits = d.step_merged(self.pos20, dict(tok=self.tok, embed=self.embed, pembed=self.pembed))
        else:
            x = ttnn.embedding(self.tok, self.embed, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            p = ttnn.embedding(self.pos1, self.pos_embed, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x = ttnn.add(x, p)
            x = ttnn.reshape(x, (1, 1, 1, S.DM))
            s = ttnn.interleaved_to_sharded(x, d.rings[0].ws(S.D))
            s, logits = d.step(s, self.pos20)
            ttnn.deallocate(s)
        if logits.memory_config().is_sharded():
            lg = ttnn.sharded_to_interleaved(logits, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(logits)
        else:
            lg = logits                                     # split table: [hot | cold] already interleaved
        # with the fallback the row-major logits go to DRAM (SRAM is full during the step) and the captured tensor is
        # kept as a trace output (self.logits) for the host-driven sampling path
        if self.logits_dram:
            rm = ttnn.to_layout(ttnn.reshape(lg, (1, 1, d.n_table)), ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            rm = ttnn.to_layout(ttnn.reshape(lg, (1, 1, d.n_table)), ttnn.ROW_MAJOR_LAYOUT)
        idx = ttnn.argmax(rm, dim=-1)
        ttnn.copy(idx, self.tok)
        ttnn.plus_one(self.pos20)
        if not d.merged:
            ttnn.plus_one(self.pos1)
        if capture and self.logits_dram:
            self.logits = rm
        if keep_logits:
            return ttnn.to_torch(rm).float().reshape(-1)[:d.n_table]
        return None

    def _set(self, tensor, value):
        shape = (S.H,) if tensor is self.pos20 else (1, 1)
        host = ttnn.from_torch(torch.full(shape, value, dtype=torch.int32), dtype=tensor.dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, tensor)

    def _capture(self):
        """self.trace: the token step of the greedy loop; self.trace_lg: the step that leaves the logits for the host
        (sampling, rewind). One and the same trace unless the vocabulary program is used (vp=1)."""
        self._step(); ttnn.synchronize_device(self.dev)
        self.trace_lg = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self._step(capture=True)
        ttnn.end_trace_capture(self.dev, self.trace_lg, cq_id=0)
        ttnn.synchronize_device(self.dev)
        self.trace = self.trace_lg
        if self.dec.vp is not None:
            self._step(dump=False); ttnn.synchronize_device(self.dev)
            self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._step(dump=False)
            ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
            ttnn.synchronize_device(self.dev)
        if self.steps2:
            self._step(dump=False); self._step(dump=False); ttnn.synchronize_device(self.dev)
            self.trace2 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._step(dump=False)
            self._step(dump=False)
            ttnn.end_trace_capture(self.dev, self.trace2, cq_id=0)
            ttnn.synchronize_device(self.dev)

    def _capture_prompt(self):
        """The forced prompt as one trace: position 0, every prompt token but the last through the layers only, the
        last one as the input of the next step. The steps of the prompt need no logits - what the full step does
        with them (vocabulary matmul, argmax, token feedback) is overwritten by the next forced token - so the token
        ids are the same as with the full step per prompt token, and the host writes nothing.
        PROMPT_KV_ONLY=1 (default): in those steps the last layer runs only up to its self-attention key/value cache
        rows - its output (the final vector) is not read by anything; 0: the full last layer."""
        kv_last = os.environ.get("PROMPT_KV_ONLY", "1") == "1"

        def body():
            ttnn.copy(self.pos0, self.pos20)
            for t in self.ptok:
                ttnn.copy(t, self.tok)                       # (the first layer's program stays the one of the token loop)
                if t is not self.ptok[-1]:
                    self.dec.step_merged(self.pos20, dict(tok=self.tok, embed=self.embed, pembed=self.pembed), logits=False,
                                         kv_last=kv_last)
                    ttnn.plus_one(self.pos20)
        body(); ttnn.synchronize_device(self.dev)
        self.ptrace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        body()
        ttnn.end_trace_capture(self.dev, self.ptrace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def _prompt(self, lg=False):
        """Queue the forced prompt. Afterwards the card is at 'last prompt token stepped': self.tok = the first token
        (lg: and self.logits = that step's logits)."""
        last = self.trace_lg if lg else self.trace
        if self.ptrace is not None:
            ttnn.execute_trace(self.dev, self.ptrace, cq_id=0, blocking=False)
            ttnn.execute_trace(self.dev, last, cq_id=0, blocking=False)
            return
        self._set(self.pos20, 0); self._set(self.pos1, 0)
        for j, t in enumerate(self.prefix):
            self._set(self.tok, t)
            ttnn.execute_trace(self.dev, last if j == len(self.prefix) - 1 else self.trace, cq_id=0, blocking=False)

    def _bump(self):
        """TOK_RD=poll: a new generation for the steps queued from here on (queue order)."""
        if self.tokring:
            self.gen = self.gen % 0x3FFFFFFF + 1         # (= gen + 1 up to 2^30; the device word is an int32)
            self._set(self.gen_t, self.gen)

    def _poll(self, p):
        """TOK_RD=poll: table column of the step at position p of the current generation (waits for its record). A
        16-byte read over PCIe may be split into smaller reads: once the tag is seen the slot is complete in L1 (one
        16-byte unit, written at once), so it is read again and only that second read is used."""
        x, y, a = self.ring
        a += (p & 15) * 16
        g = self.gen
        want = ((g << 10) | (p & 1023)) & 0xFFFFFFFF
        t0 = time.perf_counter()
        while True:
            w = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, a, 16), dtype=np.uint32)
            if int(w[3]) == want:
                w = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, a, 16), dtype=np.uint32)
                if int(w[3]) == want and int(w[2]) == g and int(w[1]) == p:
                    return int(w[0])
            if time.perf_counter() - t0 > 20:
                raise RuntimeError(f"TOK_RD=poll: no record for position {p}, generation {g} (slot holds {w.tolist()})")

    @staticmethod
    def _nsteps(e):
        """Token steps covered by a pending entry of _queue."""
        if isinstance(e[0], str):
            return e[1]
        return 1 if len(e) == 2 or e[2] is None else 2

    def _fast(self, out, stop, limit=None, pending=None):
        """Continue the greedy trace loop from the current device state (self.tok = input of the next step, positions
        set). Returns the early-stop verdict that ended it (None = end of text / length limit). The device state after
        it is 'some steps past out[-1]'. Steps still queued when the end is seen are not waited for (self.drain=False,
        the default): everything that follows goes through the same command queue and so runs after them; the card
        finishes them while the host returns the text and prepares the next utterance. Their token reads stay
        referenced in self._late until the next call."""
        limit = min(limit or self.max_new, self.max_new)
        hit = None
        if self.lookahead <= 1:
            while out[-1] != self.eos and len(out) < limit:
                ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=True)
                out.append(int(self.idx2tok[int(ttnn.to_torch(self.tok).reshape(-1)[0])]))
                if stop is not None and out[-1] != self.eos:
                    hit = stop(out)
                    if hit:
                        break
        else:
            # the card free-runs: keep `lookahead` token steps queued, each followed by an asynchronous read of the
            # sampled token; the host only looks for the end. Steps queued past the end are discarded.
            pending = pending or []                     # (decode() may have queued the first steps behind the prompt)
            self._late = None
            # TRACE_STEPS=2: an entry (read, event, p) covers the two steps at positions p, p + 1 (tokens in rows p & 1,
            # (p + 1) & 1 of self.hist); p = None: one step, its token in self.tok. qpos = position of the next step queued.
            qpos = len(self.prefix) - 1 + len(out) + sum(self._nsteps(e) for e in pending)
            while out[-1] != self.eos and len(out) < limit:
                while len(pending) < self.lookahead:
                    pending.append(self._queue(qpos))
                    qpos += self._nsteps(pending[-1])
                host, ev, *p = pending.pop(0)
                if isinstance(host, str):
                    toks = [int(self.idx2tok[self._poll(p[0] + j)]) for j in range(ev)]
                else:
                    ttnn.event_synchronize(ev)
                    toks = self._tokens(host, p[0] if p else None)
                for t in toks:
                    out.append(t)
                    if stop is not None and out[-1] != self.eos:
                        hit = stop(out)
                        if hit:
                            break
                    if out[-1] == self.eos or len(out) >= limit:
                        break
                if hit:
                    break
            if self.drain:
                ttnn.synchronize_device(self.dev)            # waits for the steps still queued
            else:
                self._late = pending                         # keep the host buffers of the reads in flight alive
        return hit

    def _queue(self, p):
        """Queue the loop's next step(s) at position p and an asynchronous read of the token(s): (read, event, p or None)."""
        if self.sa_t is not None:                    # (the constructor's bound, should lookahead / max_new change later)
            assert p + self.steps2 < self.sa_t, f"step at position {p + self.steps2} >= {self.sa_t} cache positions"
        if self.poll:
            ttnn.execute_trace(self.dev, self.trace2 if self.steps2 else self.trace, cq_id=0, blocking=False)
            return "poll", 2 if self.steps2 else 1, p
        if self.steps2:
            ttnn.execute_trace(self.dev, self.trace2, cq_id=0, blocking=False)
            return ttnn.from_device(self.hist, blocking=False, cq_id=0), ttnn.record_event(self.dev, 0), p
        ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
        return ttnn.from_device(self.tok, blocking=False, cq_id=0), ttnn.record_event(self.dev, 0), None

    def _tokens(self, host, p):
        """Token ids of a read made by _queue (p: position of its first step, None: one step)."""
        if p is None:
            return [int(self.idx2tok[int(ttnn.to_torch(host).reshape(-1)[0])])]
        h = ttnn.to_torch(host).reshape(2, 16)[:, 0]
        return [int(self.idx2tok[int(h[p & 1])]), int(self.idx2tok[int(h[(p + 1) & 1])])]

    def _goto(self, out, k):
        """Device state for emitting out[k]: input token out[k-1] (or the last prompt token) at its position.
        Self-attention cache entries past that position are hidden by the causal mask (cur_pos), so nothing else."""
        pos = len(self.prefix) + k - 1
        self._bump()
        self._set(self.pos20, pos); self._set(self.pos1, pos)
        self._set(self.tok, self.prefix[-1] if k == 0 else self.tok2idx[out[k - 1]])

    def _rewind(self, out, q, banned):
        """Recompute the step that emitted out[q] (one blocking trace execution), take the argmax of its logits
        without the padded columns, the begin-suppressed tokens (q == 0) and banned[q]; feed it back. Returns
        (new out, debug record)."""
        self._goto(out, q)
        ttnn.execute_trace(self.dev, self.trace_lg, cq_id=0, blocking=True)
        lg = ttnn.to_torch(self.logits).float().reshape(-1)[:self.dec.n_table]
        lg[self.pad_cols] = float("-inf")
        if q == 0:
            lg[self.first_bad] = float("-inf")
        top = torch.topk(lg, 5)
        for i in banned[q]:
            lg[i] = float("-inf")
        i = int(lg.argmax())
        self._set(self.tok, i)
        tx = lambda t: self.proc.decode([t])
        dbg = dict(q=q, banned=[tx(int(self.idx2tok[b])) for b in banned[q]], chosen=tx(int(self.idx2tok[i])),
                   top5=[[tx(int(self.idx2tok[int(j)])), round(float(v), 3)] for v, j in zip(top.values, top.indices)])
        return out[:q] + [int(self.idx2tok[i])], dbg

    def decode(self, stop=None):
        """Greedy pass. stop: early-stop rule called with the token ids so far. Loop escape (rewind and ban): when
        the loop rule fires (period p, R copies) the pass goes back to the first token of the second copy, bans
        that token there and continues the fast loop; at most max_rewinds times, then the pass is aborted.
        Returns (text, ids, timings, aborted token count or None, rewind records)."""
        if self.trace is None:
            if CAP_RESET:
                # The capture's eager steps read self.tok / pos20 as the previous language's run-ahead left them: a
                # table index of the other language (English up to 34,147 against 9,252 Japanese embedding rows) and a
                # position up to the end of its run. Start them where the very first capture of the process starts
                # (index 0, position 0: the zeros the tensors are created with). The eager steps then write
                # self-attention cache rows 0 .. n - 1 (n = 4 with TRACE_STEPS=2 and vp=1; the steps inside the
                # captures are recorded, not run), all inside the prompt rows 0 .. len(prefix) - 1, which every
                # utterance rewrites before any step reads them. CAP_RESET=0: as before.
                self._set(self.pos20, 0); self._set(self.pos1, 0); self._set(self.tok, 0)
            self._capture()
        if self.ptrace is None and self.prompt_trace and self.dec.merged:
            self._capture_prompt()
        t0 = time.perf_counter()
        self._bump()                                     # TOK_RD=poll: this utterance's steps
        # forced prompt through the trace; the token after it must not be one of the begin-suppressed tokens (end of
        # text, blank). The trace's argmax does not know that rule, so if it picks one of them (rare) the last prompt
        # step is repeated eagerly and the rule applied to the logits on the host - same result as masking always.
        self._prompt()
        pend = None
        if self.lookahead > 1 and self.force_loop is None and os.environ.get("STAGE_SYNC", "0") == "0":
            # no wait for the first token either: it is read like the loop's tokens, and the loop's first steps are
            # queued behind the prompt right away (the same steps the loop would queue after seeing the token)
            pend = [("poll", 1, len(self.prefix) - 1) if self.poll else
                    (ttnn.from_device(self.tok, blocking=False, cq_id=0), ttnn.record_event(self.dev, 0), None)]
            qpos = len(self.prefix)
            for j in range(self.lookahead):
                pend.append(self._queue(qpos))
                qpos += self._nsteps(pend[-1])
            host, ev, p1 = pend.pop(0)
            if isinstance(host, str):
                first = self._poll(p1)
            else:
                ttnn.event_synchronize(ev)
                first = int(ttnn.to_torch(host).reshape(-1)[0])
        else:
            first = int(ttnn.to_torch(self.tok).reshape(-1)[0])
        if bool(self.first_bad[first]) or os.environ.get("REDO_ALWAYS") == "1":      # (REDO_ALWAYS: test of this path)
            if pend is not None:                       # the steps queued ahead ran on a token that is not allowed here
                ttnn.synchronize_device(self.dev)
                pend = None
            p = len(self.prefix) - 1
            self._bump()                               # (the steps queued ahead wrote records of these positions)
            self._set(self.pos20, p); self._set(self.pos1, p); self._set(self.tok, self.prefix[-1])
            lg = self._step(keep_logits=True)
            lg[self.pad_cols] = float("-inf")
            lg[self.first_bad] = float("-inf")
            first = int(lg.argmax())
            self._set(self.tok, first)
            self.redo += 1
        out = [int(self.idx2tok[first])]
        aborted, rewinds, banned = None, [], {}
        t1 = time.perf_counter()
        hit = None
        if self.force_loop is not None:
            hit = self._forced(out, stop)
        while True:
            if hit is None:
                hit = self._fast(out, stop, pending=pend)
                pend = None
            if not hit:
                break
            kind, p = hit
            if kind == "B" and self.loop_escape and len(rewinds) < self.max_rewinds:
                q = len(out) - p * EarlyStop.R + p
                banned.setdefault(q, set()).add(self.tok2idx[out[q]])
                rec = [q, out[q]]
                out, dbg = self._rewind(out, q, banned)
                rewinds.append(dict(at=rec, **dbg))
                hit = None
                continue
            aborted = len(out)
            break
        t2 = time.perf_counter()
        n = len(out) - 1
        text = self.proc.decode([t for t in out if t != self.eos], skip_special_tokens=True)
        return text, out, dict(prefix_ms=(t1 - t0) * 1e3, loop_ms=(t2 - t1) * 1e3, tokens=len(out),
                               tok_per_s=n / (t2 - t1) if n else 0.0), aborted, rewinds

    def _forced(self, out, stop):
        """Debug (stress test): greedy up to `k0` emitted tokens, then the host forces the next `nf` tokens to repeat
        the last 2-gram (the steps do run on the card, so the caches hold the forced loop), the detector watching.
        Returns the detector verdict if it fired during forcing, else None (then the fast loop goes on)."""
        k0, nf = self.force_loop
        self._fast(out, None, limit=k0)
        if out[-1] == self.eos or len(out) < 2:
            return None
        self._goto(out, len(out))
        g = out[-2:]
        for j in range(nf):
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=True)   # emits a token; replaced below
            out.append(g[j % 2])
            self._set(self.tok, self.tok2idx[out[-1]])
            hit = stop(out) if stop is not None else None
            if hit:
                return hit
        return None

    def decode_sampled(self, temp, gen, stop=None):
        """One host-driven sampling pass at temperature `temp`: each step is the same trace (blocking); the host reads
        that step's logits, masks the padded table columns (and the begin-suppressed tokens on the first step),
        samples from softmax(logits / temp) and overwrites the trace's own argmax in self.tok before the next step."""
        self._prompt(lg=True)
        ttnn.synchronize_device(self.dev)
        out, aborted = [], None
        while True:
            lg = ttnn.to_torch(self.logits).float().reshape(-1)[:self.dec.n_table]
            lg[self.pad_cols] = float("-inf")
            if not out:
                lg[self.first_bad] = float("-inf")
            i = int(torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=gen))
            out.append(int(self.idx2tok[i]))
            if out[-1] == self.eos or len(out) >= self.max_new:
                break
            if stop is not None and stop(out):
                aborted = len(out)
                break
            self._set(self.tok, i)
            ttnn.execute_trace(self.dev, self.trace_lg, cq_id=0, blocking=True)
        text = self.proc.decode([t for t in out if t != self.eos], skip_special_tokens=True)
        return text, out, aborted

    def decode_timestamps(self):
        """Greedy pass in timestamp mode on the utterance already on the card (encoder output / cross-attention K/V
        are untouched by decoding, so the encoder is not run again). Returns (text without timestamp tokens, ids incl.
        timestamp tokens and end of text, ms, stop): stop = None (end of text), "limit" (max_new tokens), "loop" (the
        greedy pass's early-stop rule on the text tokens tripped; the pass ends there) or "empty" (nothing allowed).
        TS_RULES=card (default): _decode_ts_card(); host: _decode_ts_host() (same ids); shadow: _decode_ts_shadow()."""
        st = self.L[self.lang]
        if self.ts_mode != "host" and st.get("ts_cfg") is not None:
            return self._decode_ts_shadow() if self.ts_mode == "shadow" else self._decode_ts_card()
        return self._decode_ts_host()

    def _ts_host_choice(self, lg, out):
        """transformers' WhisperTimeStampLogitsProcessor (as generate(return_timestamps=True) runs it, behind the
        suppression that the table already embodies) on one step's logits lg (float32 [n_table], modified), given the
        token ids `out` emitted so far: the table index chosen, or None if nothing is allowed."""
        st = self.L[self.lang]
        if st.get("ts_masks") is None:
            n, TS0 = self.dec.n_table, self.nots + 1
            tok = self.idx2tok[:n]
            st["ts_masks"] = (tok, tok >= TS0, tok < self.eos, tok == self.nots, tok > TS0 + self.max_init_ts)
        tok, is_ts, below_eos, nots, late_first = st["ts_masks"]
        TS0 = self.nots + 1
        lg[self.pad_cols] = float("-inf")
        lg[nots] = float("-inf")
        last = len(out) >= 1 and out[-1] >= TS0
        pen = len(out) < 2 or out[-2] >= TS0
        if last:                                     # timestamps in pairs
            lg[is_ts if pen else below_eos] = float("-inf")
        ts = [t for t in out if t >= TS0]
        if ts:                                       # no decreasing timestamps (nor <|0.00|> twice)
            lg[is_ts & (tok < (ts[-1] if last and not pen else ts[-1] + 1))] = float("-inf")
        if not out:                                  # first token: a timestamp <= max_initial_timestamp
            lg[~is_ts | late_first] = float("-inf")
        if not bool(torch.isfinite(lg).any()):       # nothing is allowed (not reachable with a table _guard accepts)
            return None
        lp = torch.log_softmax(lg, -1)
        if lp[is_ts].logsumexp(-1) > lp[~is_ts].max():
            lg[~is_ts] = float("-inf")
        return int(lg.argmax())

    def _ts_stop(self, out):
        """End conditions after out[-1] (as the host-driven pass checks them): (done, stop)."""
        if out[-1] == self.eos:
            return True, None
        if len(out) >= self.max_new:
            return True, "limit"
        if out[-1] < self.eos and self.early_stop([t for t in out if t < self.eos]):   # loop rule on the text tokens
            return True, "loop"
        return False, None

    def _decode_ts_host(self):
        """The host-driven pass (TS_RULES=host): prompt <|startoftranscript|><|lang|><|transcribe|> (the first three
        prompt rows; the prompt trace holds four) as single steps from position 0, then per token the step that leaves
        its logits (trace_lg, blocking); the host applies the rules (_ts_host_choice) and feeds the argmax back."""
        t0 = time.perf_counter()
        n, P = self.dec.n_table, self.prefix[:3]
        assert len(self.prefix) == 4 and int(self.idx2tok[self.prefix[-1]]) == self.nots, "prompt rows"
        tok = self.idx2tok[:n]
        self._bump()                                     # (TOK_RD=poll: positions start over)
        self._set(self.pos20, 0); self._set(self.pos1, 0)
        for j, t in enumerate(P):
            self._set(self.tok, t)
            ttnn.execute_trace(self.dev, self.trace_lg if j == len(P) - 1 else self.trace, cq_id=0, blocking=j == len(P) - 1)
        out, stop = [], None
        while True:
            lg = ttnn.to_torch(self.logits).float().reshape(-1)[:n]
            i = self._ts_host_choice(lg, out)
            if i is None:
                stop = "empty"
                break
            out.append(int(tok[i]))
            done, stop = self._ts_stop(out)
            if done:
                break
            self._set(self.tok, i)
            ttnn.execute_trace(self.dev, self.trace_lg, cq_id=0, blocking=True)
        text = self.proc.decode([t for t in out if t < self.eos], skip_special_tokens=True)
        return text, out, (time.perf_counter() - t0) * 1e3, stop

    # ---- TS_RULES=card / shadow ----------------------------------------------------------------------------------
    def _ts_tensor(self, words):
        """A uint32 [1, 16] DRAM tensor holding words (< 2^31 each)."""
        w = torch.zeros((1, 16), dtype=torch.int32)
        w[0, :len(words)] = torch.tensor([int(v) for v in words], dtype=torch.int32)
        return ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT).to(self.dev, ttnn.DRAM_MEMORY_CONFIG)

    def _ts_write(self, words):
        """Host -> the rules' state (queue order, like _set)."""
        w = torch.zeros((1, 16), dtype=torch.int32)
        w[0, :len(words)] = torch.tensor([int(v) for v in words], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.ts_state)

    def _ts_read(self):
        """The rules' state as the card holds it (8 words; blocking)."""
        return [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(self.ts_state).to(torch.int64).reshape(-1)[:8]]

    def _poll_raw(self, p):
        """_poll, but the whole word 0 of the record (timestamp mode: table column | flags << 16)."""
        x, y, a = self.ring
        a += (p & 15) * 16
        g = self.gen
        want = ((g << 10) | (p & 1023)) & 0xFFFFFFFF
        t0 = time.perf_counter()
        while True:
            w = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, a, 16), dtype=np.uint32)
            if int(w[3]) == want:
                w = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, a, 16), dtype=np.uint32)
                if int(w[3]) == want and int(w[2]) == g and int(w[1]) == p:
                    return int(w[0])
            if time.perf_counter() - t0 > 20:
                raise RuntimeError(f"TOK_RD=poll: no record for position {p}, generation {g} (slot holds {w.tolist()})")

    def _ts_capture(self, st):
        """Timestamp-mode traces of the current language (first use): ts_lg (one step with the rules, leaving its
        logits), ts1 (one step), ts2 (TRACE_STEPS=2: two steps), ts_ptrace (prompt of three tokens - the first two
        through the layers only, as _capture_prompt - and the rules' initial state). The eager steps before each
        capture start from token 0, position 0 and the initial state (as CAP_RESET): they write self-attention cache
        rows inside the prompt rows only, which every pass rewrites before a step reads them."""
        kv_last = os.environ.get("PROMPT_KV_ONLY", "1") == "1"
        self._set(self.pos20, 0); self._set(self.pos1, 0); self._set(self.tok, 0)
        ttnn.copy(st["ts_init"], self.ts_state)
        first = dict(tok=self.tok, embed=self.embed, pembed=self.pembed, hist=self.hist, ts=self.ts_state)

        def cap(body):
            body(); ttnn.synchronize_device(self.dev)
            t = ttnn.begin_trace_capture(self.dev, cq_id=0)
            body()
            ttnn.end_trace_capture(self.dev, t, cq_id=0)
            ttnn.synchronize_device(self.dev)
            return t

        def prompt():
            ttnn.copy(self.pos0, self.pos20)
            for t in st["ptok"][:3]:
                ttnn.copy(t, self.tok)
                if t is not st["ptok"][2]:
                    self.dec.step_merged(self.pos20, dict(tok=self.tok, embed=self.embed, pembed=self.pembed), logits=False,
                                         kv_last=kv_last)
                    ttnn.plus_one(self.pos20)
            ttnn.copy(st["ts_init"], self.ts_state)
        st["ts_lg"] = cap(lambda: self.dec.step_merged(self.pos20, first, logits="dump"))
        st["ts1"] = cap(lambda: self.dec.step_merged(self.pos20, first, logits=True))
        if self.steps2:
            st["ts2"] = cap(lambda: (self.dec.step_merged(self.pos20, first, logits=True),
                                     self.dec.step_merged(self.pos20, first, logits=True)))
        st["ts_ptrace"] = cap(prompt)

    def _ts_queue(self, st, p):
        """Queue the timestamp-mode loop's next step(s) at position p; returns (p, steps)."""
        k = 2 if self.steps2 else 1
        if self.sa_t is not None:
            assert p + k - 1 < self.sa_t, f"step at position {p + k - 1} >= {self.sa_t} cache positions"
        ttnn.execute_trace(self.dev, st["ts2"] if self.steps2 else st["ts1"], cq_id=0, blocking=False)
        return p, k

    def _ts_fallback(self, st, out, hist, hs):
        """An undecided token: go back to the step that emits out[len(out)] (like _goto), run it with the rules +
        logits program (blocking), decide on the host (_ts_host_choice), write the token and the state that follows it
        (ts_rules.transition, the collector's function). Returns the table index or None (nothing allowed)."""
        import ts_rules as TR
        k = len(out)
        pos = 2 + k                                       # (three prompt tokens at 0 .. 2; out[k] comes from position 2 + k)
        self._bump()
        self._set(self.pos20, pos); self._set(self.pos1, pos)
        self._set(self.tok, self.prefix[2] if k == 0 else hist[-1])
        self._ts_write(hs)
        ttnn.execute_trace(self.dev, st["ts_lg"], cq_id=0, blocking=True)
        lg = ttnn.to_torch(self.dec.tab["vp"]["lg"]).float().reshape(-1)[:self.dec.n_table]
        i = self._ts_host_choice(lg, out)
        if i is not None:
            self._set(self.tok, i)
            self._ts_write(TR.transition(st["ts_cfg"], hs, i))
        return i

    def _decode_ts_card(self):
        """TS_RULES=card: the timestamp-mode pass free-running on the card (rules in the vocabulary program), tokens
        read from the collector's ring as in the greedy loop; undecided tokens through _ts_fallback. Same return value
        and ids as _decode_ts_host(). Counts: self.ts_last (this pass), self.ts_undecided (all passes)."""
        import ts_rules as TR
        t0 = time.perf_counter()
        st = self.L[self.lang]
        cfg = st["ts_cfg"]
        assert len(self.prefix) == 4 and int(self.idx2tok[self.prefix[-1]]) == self.nots, "prompt rows"
        if st["ts1"] is None:
            self._ts_capture(st)
        tok = self.idx2tok[:self.dec.n_table]
        P = 3
        self._bump()
        ttnn.execute_trace(self.dev, st["ts_ptrace"], cq_id=0, blocking=False)
        ttnn.execute_trace(self.dev, st["ts1"], cq_id=0, blocking=False)       # the step at P - 1 emits out[0]
        pend, qpos = [(P - 1, 1)], P
        for _ in range(self.lookahead):
            pend.append(self._ts_queue(st, qpos))
            qpos += pend[-1][1]
        out, hist, hs, stop, und = [], [], TR.state_init(cfg), None, 0
        done = False
        while not done:
            while len(pend) < self.lookahead:
                pend.append(self._ts_queue(st, qpos))
                qpos += pend[-1][1]
            p, k = pend.pop(0)
            for j in range(k):
                w0 = self._poll_raw(p + j)
                ch, fl = w0 & 0xFFFF, w0 >> 16
                if fl & TR.F_UNDEC:
                    und += 1
                    ch = self._ts_fallback(st, out, hist, hs)
                    pend, qpos = [], P + len(out)         # (stale steps: the generation moved on)
                    if ch is None:
                        stop, done = "empty", True
                        break
                out.append(int(tok[ch]))
                hist.append(ch)
                hs = TR.transition(cfg, hs, ch)
                done, stop = self._ts_stop(out)
                if done or not pend and fl & TR.F_UNDEC:
                    break
        self.ts_undecided += und
        self.ts_last = dict(mode="card", tokens=len(out), undecided=und)
        text = self.proc.decode([t for t in out if t < self.eos], skip_special_tokens=True)
        return text, out, (time.perf_counter() - t0) * 1e3, stop

    def _decode_ts_shadow(self):
        """TS_RULES=shadow (test): host-driven like _decode_ts_host (the host's rule decides every token) but with the
        timestamp-mode traces: per token the card's choice / flags (ring record), its next state and, with
        TS_SHADOW_MODEL=1 (default), the bit-true model on the same logits are compared. Counts in self.ts_stats
        (cumulative): tokens, undecided, guess_wrong (undecided and the card's guess != host), choice_mismatch (decided
        and != host: a bug), state_mismatch (card's next state != transition(card's choice)), model_mismatch (choice,
        flags or state != the model), layout_mismatch (VocabProg.col_ranges != ts_rules.vp_layout)."""
        import ts_rules as TR
        t0 = time.perf_counter()
        st = self.L[self.lang]
        cfg = st["ts_cfg"]
        assert len(self.prefix) == 4 and int(self.idx2tok[self.prefix[-1]]) == self.nots, "prompt rows"
        if st["ts1"] is None:
            self._ts_capture(st)
        S = self.ts_stats = self.ts_stats or dict(tokens=0, undecided=0, guess_wrong=0, choice_mismatch=0,
                                                  state_mismatch=0, model_mismatch=0, model_checked=0, layout_mismatch=0,
                                                  first_bad=[])
        model = os.environ.get("TS_SHADOW_MODEL", "1") == "1"
        vt = self.dec.tab["vp"]
        if model and "ts_model" not in st:
            cores = self.dec.vp.col_ranges(vt)
            name = "en" if vt["n_valid"] > 20000 else "ja"
            ref = TR.vp_layout(**TR.LAYOUT[name])["cores"] if vt["n_valid"] == TR.LAYOUT[name]["n_valid"] else None
            if ref is not None and [list(map(tuple, r)) for r in cores] != [list(map(tuple, r)) for r in ref]:
                S["layout_mismatch"] += 1
            st["ts_model"] = (TR.core_cols(cores, vt["n_valid"]), (vt["tsi"]["c0"], vt["tsi"]["c1"]))
        tok = self.idx2tok[:self.dec.n_table]
        P = 3
        self._bump()
        ttnn.execute_trace(self.dev, st["ts_ptrace"], cq_id=0, blocking=False)
        ttnn.execute_trace(self.dev, st["ts_lg"], cq_id=0, blocking=True)
        out, hist, hs, stop = [], [], TR.state_init(cfg), None
        while True:
            p = P - 1 + len(out)
            lg = ttnn.to_torch(vt["lg"]).float().reshape(-1)[:self.dec.n_table]
            bits = lg.numpy().astype(np.float32).view(np.uint32).astype(np.uint64)
            i = self._ts_host_choice(lg.clone(), out)
            w0 = self._poll_raw(p)
            ch, fl = w0 & 0xFFFF, w0 >> 16
            nst = self._ts_read()
            S["tokens"] += 1
            bad = []
            if nst != TR.transition(cfg, hs, ch):
                S["state_mismatch"] += 1
                bad.append("state")
            if model:
                mch, mfl, mst, _ = TR.card_step(cfg, hs, bits, *st["ts_model"])
                S["model_checked"] += 1
                if (mch, mfl, mst) != (ch, fl, nst):
                    S["model_mismatch"] += 1
                    bad.append(f"model ({mch}, {mfl})")
            if fl & TR.F_UNDEC:
                S["undecided"] += 1
                S["guess_wrong"] += ch != i
            elif ch != i:
                S["choice_mismatch"] += 1
                bad.append("choice")
            if bad and len(S["first_bad"]) < 20:
                S["first_bad"].append(dict(lang=self.lang, k=len(out), card=(ch, fl), host=i, state=hs, card_state=nst, what=bad))
            if i is None:
                stop = "empty"
                break
            out.append(int(tok[i]))
            hist.append(i)
            hs = TR.transition(cfg, hs, i)
            done, stop = self._ts_stop(out)
            if done:
                break
            if ch != i or nst != hs:
                self._set(self.tok, i)
                self._ts_write(hs)
            ttnn.execute_trace(self.dev, st["ts_lg"], cq_id=0, blocking=True)
        self.ts_last = dict(mode="shadow", tokens=len(out))
        text = self.proc.decode([t for t in out if t < self.eos], skip_special_tokens=True)
        return text, out, (time.perf_counter() - t0) * 1e3, stop

    def _guard(self, audio, text, ids, m):
        """--guard phrase: stock phrase on >= GUARD_MIN_S s of audio -> timestamp-mode pass; its text replaces the
        original unless the pass hit the token limit, tripped the early-stop loop rule, came back empty or is itself a
        stock phrase (guard_used = "ts" | "kept:limit" | "kept:loop" | "kept:empty" | "kept:phrase").
        --guard always (test): the timestamp-mode pass on every clip, same choice. Records the pass in m."""
        phrases = STOCK_PHRASES.get(self.lang, ())
        ok = self._guard_ok.get(self.lang)
        if ok is None:                                   # a keep list without the timestamp tokens (keep_en_script_nots):
            tok = self.idx2tok[:self.dec.n_table]        # the pass would start on an arbitrary token - no guard then
            ok = self._guard_ok[self.lang] = bool(int((tok > self.nots).sum()) == self.cfg.vocab_size - self.nots - 1 and
                                                  bool((tok == self.eos).any()))
            if not ok:
                print(f"INFO --guard: the {self.lang} table does not hold every timestamp token; no guard for this language", flush=True)
        if not ok:
            m["guard"] = 0
            return text, ids
        if self.guard == "phrase" and (len(audio) < GUARD_MIN_S * 16000 or _norm_phrase(text) not in phrases):
            m["guard"] = 0
            return text, ids
        t_text, t_ids, ms, stop = self.decode_timestamps()
        use = ("kept:" + stop if stop else "kept:empty" if not _norm_phrase(t_text) else
               "kept:phrase" if _norm_phrase(t_text) in phrases else "ts")
        m.update(guard=1, guard_used=use, guard_ms=ms, guard_tokens=len(t_ids), guard_nots_hyp=text, guard_nots_ids=ids,
                 guard_ts_hyp=t_text, guard_ts_ids=t_ids)
        return (t_text, t_ids) if use == "ts" else (text, ids)

    def transcribe(self, audio, key="", debug_temp=None, language=None):
        """key (the file name) seeds the sampling. debug_temp: also run one sampling pass at that temperature after
        the greedy pass and report it in sample_hyp / sample_ids (the result itself stays the greedy one).
        language: one of the configured languages (default: the first)."""
        t0 = time.perf_counter()
        self._select(language or self.default_lang)
        m = self.encode(audio)
        stop = self.early_stop if self.fallback else None
        text, ids, d, aborted, rewinds = self.decode(stop)
        m.update(d)
        m.update(cr=compression_ratio(text), fallback=0, temp=0.0, early_stop=aborted, rewinds=len(rewinds),
                 rewind_at=[r["at"] for r in rewinds])
        if rewinds:
            m["rewind_dbg"] = rewinds
        if self.fallback and (aborted is not None or m["cr"] > CR_MAX):
            t1 = time.perf_counter()
            m["greedy_hyp"] = text
            # candidates ranked by (aborted, compression ratio): an aborted text is truncated, its ratio means nothing
            tried = [(aborted is not None, m["cr"], 0.0, text, ids)]
            for j, temp in enumerate(TEMPS):
                gen = torch.Generator().manual_seed(zlib.crc32(f"{key}:{j + 1}".encode()))
                t_text, t_ids, t_ab = self.decode_sampled(temp, gen, stop if self.retry_stop else None)
                m["fallback"] = j + 1
                tried.append((t_ab is not None, compression_ratio(t_text), temp, t_text, t_ids))
                if t_ab is None and tried[-1][1] <= CR_MAX:
                    break
            m["attempts"] = [dict(temp=a[2], aborted=a[0], cr=round(a[1], 3), hyp=a[3][:80]) for a in tried]
            best = tried[-1] if not tried[-1][0] and tried[-1][1] <= CR_MAX else min(tried, key=lambda a: (a[0], a[1]))
            _, m["cr"], m["temp"], text, ids = best
            m["fb_ms"] = (time.perf_counter() - t1) * 1e3
        if self.guard != "off":
            text, ids = self._guard(audio, text, ids, m)
        if debug_temp is not None:
            gen = torch.Generator().manual_seed(zlib.crc32(f"{key}:debug".encode()))
            t2 = time.perf_counter()
            s_text, s_ids, s_ab = self.decode_sampled(debug_temp, gen, stop)
            m.update(sample_hyp=s_text, sample_ids=s_ids, sample_aborted=s_ab, sample_ms=(time.perf_counter() - t2) * 1e3)
        m["wall_ms"] = (time.perf_counter() - t0) * 1e3
        return text, ids, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("language"); ap.add_argument("clip_dir"); ap.add_argument("out_path")
    ap.add_argument("--keep", required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--opt", action="append", default=[], help="decoder option key=value over DEC_DEFAULTS (fused=1 vocab=dram xattn=1 xattn_rows=4 lnf=1 sattn=1 merged=1 vp=1 lnp=hifi2; vp=0 = tt-metal's vocabulary matmul + argmax, lnp=0 = layer-norm statistics on every core, merged=0 (needs vp=0) = one program per stage); "
                    "e.g. sattn=0, lnf=0, xattn=0 (needs sattn=0), vocab=sram (needs xattn=0), fused=0 (needs all of them off)")
    ap.add_argument("--suppress", choices=("hf", "none"), default="hf")
    ap.add_argument("--lookahead", type=int, default=2, help="token steps kept queued on the card (1 = wait for every token)")
    ap.add_argument("--drain", choices=("on", "off"), default="off",
                    help="on: wait for the token steps queued past the end of text before returning (previous behaviour)")
    ap.add_argument("--host-encoder", action="store_true", help="diagnostic: PyTorch float32 encoder on the host CPU")
    ap.add_argument("--fallback", choices=("on", "off"), default="on",
                    help="repetition fallback (early stop + temperature sampling); off = the original fast path exactly")
    ap.add_argument("--debug-sample", type=float, help="debug: after each greedy pass also sample once at this temperature")
    ap.add_argument("--loop-escape", choices=("on", "off"), default="on",
                    help="rewind and ban when the loop rule fires in the greedy pass (only with --fallback on)")
    ap.add_argument("--debug-force-loop", type=int, nargs=2, metavar=("K0", "NF"),
                    help="stress test: greedy to K0 emitted tokens, then force NF tokens repeating the last 2-gram")
    ap.add_argument("--guard", choices=("off", "phrase", "always"), default="phrase",
                    help="phrase (default): a stock-phrase output (STOCK_PHRASES) on >= 2 s of audio is decoded again in timestamp "
                         "mode; always (test): the timestamp-mode pass on every clip; off = the plain path exactly")
    ap.add_argument("--retry-stop", choices=("on", "off"), default="on", help="debug: early-stop rule in the sampled retries")
    ap.add_argument("--only", action="append", help="debug: only these clip files")
    ap.add_argument("--enc", default="fast12", help="encoder settings, a name from enc_variants.VARIANTS, optionally +knob=value (fast12 = "
                    "fast11 with both NoCs carrying x and weights and the first weight group of fc1 and Q/K/V fetched while the "
                    "program before has the NoC to spare: same bits, encoder 9.2 -> 8.5 ms; fast11 = "
                    "fast9 with fc1 in one multiplier pass, an exact GELU routine, and the attention as our own programs on K and V "
                    "resident in L1: encoder 11.3 -> 8.3 ms, CER / WER unchanged on six sets, closer to the float model at the "
                    "decoder (enc_nll.py), and no way for padding rows to reach the result; fast9 = fast8f "
                    "with one multiplier pass in fc2 / out_proj / Q/K/V on weights rounded to the 5 bits that pass reads, Q/K/V as our "
                    "own program, heads merged by the attention program: 2 ms faster, CER / WER unchanged on six sets; fast8f = fast8n "
                    "with the add + norm in front of fc1 inside fc1's launch, same bits; fast8n = fast8t "
                    "with the residual stream free of its per-frame constant and add + layer norm as one program of ours; fast8t = "
                    "fast8 with our fc1 program, operands "
                    "swapped so that HiFi2 is exact; fast8k = that program at HiFi3 without the swap; fast8k2 = HiFi2 without the swap, "
                    "ja CER +0.04 pt; fast8 = tt-metal's fc1; stock = as shipped by tt-metal)")
    ap.add_argument("--prompt-trace", choices=("on", "off"), default="on",
                    help="on: the forced prompt is one trace without the vocabulary step (same tokens); off: one full step per prompt token")
    ap.add_argument("--lang2", help="second language in the same process (per-request switch), e.g. en")
    ap.add_argument("--keep2", help="keep list of the second language")
    ap.add_argument("--clips2", help="clip directory of the second language; clips of both sets are run alternating")
    ap.add_argument("--features", choices=("hf", "fast"), default="fast",
                    help="log-mel: hf = WhisperProcessor; fast = feat_fast.FastLogMel (only the frames that see audio; bit-identical)")
    ap.add_argument("--enc-mode", choices=("eager", "trace"), default="trace",
                    help="eager = conv front end eager + tt-metal's encoder trace + eager cross K/V; "
                         "trace = all three as one trace (enc_pipe.EncPipe)")
    ap.add_argument("--feat-threads", type=int, default=0, help="torch.set_num_threads for the features (0 = torch default)")
    ap.add_argument("--enc-pipe", action="append", default=[], help="EncPipe knob key=value (kv_l1=0/1, copies_trace=0/1, kv_mode=v4 (default) | v2 = previous K/V op sequence, same values)")
    a = ap.parse_args()
    rnd = lambda v, n: round(v, n) if isinstance(v, float) else v
    opts = {}
    for o in a.opt:
        k, v = o.split("=")
        opts[k] = int(v) if v.isdigit() else v
    sets = [(a.language, a.clip_dir, a.keep)] + ([(a.lang2, a.clips2, a.keep2)] if a.lang2 else [])
    # token counts that rank which tokens of a too-big table stay in SRAM: vocab/counts_<language>.npy next to the keep list
    counts = {l: np.load(c) for l, _, k in sets for c in [os.path.join(os.path.dirname(os.path.abspath(k)), f"counts_{l}.npy")]
              if os.path.exists(c)}
    # FE_SHORT=1 (enc_pipe): every conv input length keeps its sliding-window tables in L1_SMALL (1600 B per bank
    # holds about two lengths; the 9 lengths of the default buckets need more than 4096, less than 6144). The region
    # moves the start of the circular-buffer space up: with 16384 the English decoder's step program no longer fit
    # below the arena (CB clash, 4 KB over); 8192 is used. FE_L1S overrides.
    l1s = int(os.environ.get("FE_L1S", "0")) or (F.WHISPER_L1_SMALL_SIZE if os.environ.get("FE_SHORT", "1") == "0" or a.enc_mode != "trace"
                                                   else 8192)
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=l1s,
                                trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
    try:
        if a.enc != "stock":
            import enc_variants
            enc_variants.install(a.enc)
            print(f"INFO encoder variant {a.enc}", flush=True)
        w = SramWhisper(dev, a.language, json.load(open(a.keep)), opts, suppress=a.suppress, lookahead=a.lookahead, host_encoder=a.host_encoder,
                        fallback=a.fallback == "on", retry_stop=a.retry_stop == "on", loop_escape=a.loop_escape != "off", logits_dram=a.fallback == "on" or a.debug_sample is not None or a.guard != "off",
                        more={l: json.load(open(k)) for l, _, k in sets[1:]}, hot_counts=counts, prompt_trace=a.prompt_trace == "on")
        if a.debug_force_loop:
            w.force_loop = tuple(a.debug_force_loop)
        w.drain = a.drain == "on"
        w.guard = a.guard
        if a.features == "fast":
            from feat_fast import FastLogMel
            w.feat_fast = FastLogMel(w.proc.feature_extractor, threads=a.feat_threads)
        if a.enc_mode == "trace":
            from enc_pipe import EncPipe
            w.enc_pipe = EncPipe(w, **{k: (int(v) if v.isdigit() else v) for k, v in (o.split("=") for o in a.enc_pipe)})
        print(f"INFO features {a.features}, encoder mode {a.enc_mode} {a.enc_pipe}", flush=True)
        metas = []
        for j, (lang, cdir, _) in enumerate(sets):
            meta = json.load(open(os.path.join(cdir, "meta.json")))
            if a.only and j == 0:
                meta = [m for m in meta if m["file"] in a.only]
            if a.limit:
                meta = meta[:a.limit]
            metas.append([(lang, cdir, m) for m in meta])
        for lang, cdir, m0 in (ms[0] for ms in metas):
            audio0, _ = sf.read(os.path.join(cdir, m0["file"]), dtype="float32")
            for _ in range(2):                               # warm-up: compiles programs, captures both traces
                text0, _, t0 = w.transcribe(audio0, m0["file"], language=lang)
            print(f"INFO warm-up clip {m0['file']}: {text0!r} | {json.dumps({k: rnd(v, 2) for k, v in t0.items()}, ensure_ascii=False)}", flush=True)
        # one set: in order; two sets: alternating (a, b, a, b, ...), the rest of the longer set at the end
        items = [x for pair in zip(*metas) for x in pair] + [x for ms in metas for x in ms[min(map(len, metas)):]] if len(metas) > 1 else metas[0]
        rows = []
        with open(a.out_path, "w") as f:
            for lang, cdir, m in items:
                audio, sr = sf.read(os.path.join(cdir, m["file"]), dtype="float32")
                text, ids, t = w.transcribe(audio, m["file"], a.debug_sample, language=lang)
                t["lang"] = lang
                rows.append(t)
                extra = dict(lang=lang) if len(sets) > 1 else {}
                f.write(json.dumps(dict(file=m["file"], **extra, hyp=text, ids=ids, **{k: rnd(v, 3) for k, v in t.items() if k != "lang"}), ensure_ascii=False) + "\n")
        for lang in ([None] if len(sets) == 1 else [None] + [l for l, _, _ in sets]):
            rs = [r for r in rows if lang is None or r["lang"] == lang]
            med = lambda k: float(np.median([r[k] for r in rs]))
            print(f"DONE {len(rs)} clips{'' if lang is None else ' ' + lang}: wall median {med('wall_ms'):.1f} ms mean {np.mean([r['wall_ms'] for r in rs]):.1f} | "
                  f"features {med('feat_ms'):.1f} encoder {med('enc_ms'):.1f} cross-K/V {med('kv_ms'):.1f} reload {med('reload_ms'):.2f} prefix {med('prefix_ms'):.1f} "
                  f"loop {med('loop_ms'):.1f} ms | features to first token {float(np.median([r['enc_ms'] + r['kv_ms'] + r['reload_ms'] + r['prefix_ms'] for r in rs])):.2f} ms"
                  f"{'' if os.environ.get('STAGE_SYNC', '0') != '0' else ' (stages queued without waits: encoder / reload / prefix are not separate, STAGE_SYNC=1 separates them)'}"
                  f" | {med('tok_per_s'):.0f} tok/s ({1e3/med('tok_per_s'):.3f} ms/token) | tokens {med('tokens'):.0f} | "
                  f"wall p95 {np.percentile([r['wall_ms'] for r in rs], 95):.1f} max {max(r['wall_ms'] for r in rs):.1f} | first-token redo {w.redo} | "
                  f"clips hitting the {w.max_new}-token limit {sum(r['tokens'] >= w.max_new for r in rs)} | "
                  f"fallback {a.fallback}: clips triggered {sum(r['fallback'] > 0 for r in rs)}, retries {sum(r['fallback'] for r in rs)}, "
                  f"early stops {sum(r['early_stop'] is not None for r in rs)}, clips rewound {sum(r['rewinds'] > 0 for r in rs)}, "
                  f"rewinds {sum(r['rewinds'] for r in rs)}", flush=True)
        if a.guard != "off":
            g = [r for r in rows if r.get("guard")]
            gm = lambda k: f"{float(np.median([r[k] for r in g])):.1f}" if g else "-"
            print(f"GUARD {a.guard}: fired on {len(g)} of {len(rows)} clips, outcomes {dict(sorted(collections.Counter(r['guard_used'] for r in g).items()))}; "
                  f"extra time median {gm('guard_ms')} ms, tokens median {gm('guard_tokens')}, "
                  f"ms per token median {float(np.median([r['guard_ms'] / r['guard_tokens'] for r in g])) if g else 0:.3f}", flush=True)
        fl = getattr(getattr(w, "enc_pipe", None), "fe_log", None)
        if fl:                                           # STAGE_SYNC=1, FE_SHORT=1: front-end trace time per input length
            for mm in sorted({x for x, _ in fl}):
                v = [t for x, t in fl if x == mm]
                print(f"FE m={mm}: {len(v)} clips, front end + rebuild {float(np.median(v)):.3f} ms median (blocking trace call)", flush=True)
        if getattr(getattr(w, "enc_pipe", None), "short", False):
            print(f"INFO FE_SHORT=1 buckets {w.enc_pipe.buckets}, l1_small {l1s}", flush=True)
    except Exception as e:  # noqa
        import traceback
        lines = [l.strip() for l in str(e).splitlines() if l.strip()]
        msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
        i = lines.index(msg) if msg in lines else 0
        print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+5])[:900]}", flush=True)
        print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
    ttnn.close_mesh_device(dev)
