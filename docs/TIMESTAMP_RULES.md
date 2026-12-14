# Timestamp rules on the card

Whisper decodes in two modes:
- **Without timestamps** (the default path of `sram_whisper.py`).
- **With timestamps**. This mode is used:
  - by the stock-phrase guard (`--guard phrase`), and
  - by the server's long-audio path, which seeks through 30-s windows by the timestamp tokens.

In timestamp mode every step must apply the rules of transformers' `WhisperTimeStampLogitsProcessor` before the
argmax. Done on the host, that means one blocking step per token: read the logits over PCIe, apply the rules in
torch, write the token back - 1.35 ms per token for English and 0.62 ms for Japanese, against 0.20 / 0.14 ms for the
free-running default loop.

Here the vocabulary program (`vocab_prog.py`, `kernels/vp_io.cpp`) applies the rules itself, so the timestamp-mode
loop free-runs on the card like the default loop, at 0.209 / 0.143 ms per token, with the same token ids as the
host-driven pass.
- Switch: `TS_RULES` (environment variable of `sram_whisper.py`).
  - `card`: the default.
  - `host`: the host-driven pass, kept as the reference.
  - `shadow`: a test mode (host-driven, with the card's decision checked at every token).
- Model: `ts_rules.py` (reference rule, state transition and a bit-true integer model of the kernels).
- Tests: `ts_offline.py` (no device) and `ts_test.py` (device).

The default (no-timestamp) path does not use any of this. All of the timestamp code in the kernel sits inside
`#ifdef VP_TSR`; for each of the 144 define combinations of the default programs, `vp_io.cpp` preprocesses to the
same text as before the timestamp support was added, and the default path gave the reference token ids and the same
per-token time with the timestamp programs loaded. Compiled binaries and recorded traces were not compared byte for
byte.

## The rule

The vocabulary table holds the kept tokens in ascending token id. Every class of token is therefore a range of
table columns:

| class | columns |
|---|---|
| text | `[0, eos)` |
| specials | `[eos, ts0)` without `<\|notimestamps\|>` (`nots = ts0 - 1`) |
| timestamps | `[ts0, ts0 + 1501)` in time order |
| padding | from `n_valid` on (never allowed) |

The processor masks, in this order:
1. Padding and `<|notimestamps|>`.
2. Pairs. After a timestamp that closes a pair (the token before it is also a timestamp, or it is the first token),
   only text and specials may follow. After a timestamp that opens a pair, only timestamps and specials.
3. Monotonic. No timestamp below the last one (and not the same one again unless it opens a pair).
4. The first token must be a timestamp `<= <|0.00|> + max_initial_timestamp` (50 steps = 1.00 s).
5. If `logsumexp(log-prob over the allowed timestamps) > max(log-prob over the allowed other tokens)`, only
   timestamps remain.

The result is the argmax over what is left, with ties going to the lowest column.

Masks 1-4 reduce to a small state: an allowed timestamp range `[lo, hi]`, text allowed yes/no, specials allowed
yes/no. Mask 5 does not need the log-partition, which cancels:

    fire  <=>  ln sum_{i allowed ts} exp(x_i - T)  >  X - T

Here T is the best allowed timestamp logit and X the best allowed other logit. When the rule fires, the choice is
the best allowed timestamp; otherwise it is the best allowed other token. When it does not fire, T <= X; T = X is
possible only when a single timestamp is allowed (then S = 1 and the margin is exactly zero). That tie goes to the
other token, whose column is lower, and on the card it falls inside the band below, so the host decides it.

## State and records

**State**: 8 words of uint32 in one DRAM page. Every core of the vocabulary program reads it; the collector core
writes the next one after each token.

| word | content |
|---|---|
| 0, 1 | `lo`, `hi`: allowed timestamp columns `[lo, hi]` (inclusive; `lo > hi` = none) |
| 2 | bit 0 text allowed, bit 1 specials allowed |
| 3 | tokens emitted in this pass (saturating at 65535) |
| 4 | the last token is a timestamp |
| 5 | the token before it is a timestamp |
| 6 | column of the last timestamp emitted (`0x7FFFFFFF` = none) |
| 7 | 0 |

The initial state of each language is copied in by the timestamp-mode prompt trace. `ts_rules.transition` is the
same function as the collector's.

**Per-core record**: 16 bytes, in the collector's table, like the default record. Each of the 110 cores scans its
own columns of the table:

| word | content |
|---|---|
| 0 | best allowed text / special logit, as an int32 that orders like the float (`INT32_MIN` = none) |
| 1 | best allowed timestamp logit, the same encoding |
| 2 | column of word 0 \| (column of word 1 - ts0) << 16 \| out-of-range flag << 30 |
| 3 | `S_c = sum over the core's allowed timestamps of exp(x_i - T_c)`, fixed point Q.21, with `T_c` = word 1 |

The collector then does the following:
1. Takes the best of each class over all records.
2. Rescales and adds the sums of the cores that hold timestamp columns: `S = sum_c S_c * exp(T_c - T)`.
3. Decides rule 5.
4. Writes the token, position, history and next state.
5. Puts `column | flags << 16` into the token ring that the host polls.

| flag | meaning |
|---|---|
| 1 | undecided: the host decides this token |
| 2 | rule 5 fired |
| 4 | a logit was out of range (also undecided) |
| 8 | nothing allowed (also undecided; the host stops the pass) |

## Integer arithmetic, error bound, band

The cores of the vocabulary program are RISC-V cores without a floating-point unit (RV32IM with the bit-manipulation
extensions). Everything is integer:

- **`fix(x)`**: float32 to signed Q.20, truncated toward zero, read from the bits. It is valid for |x| < 1024;
  otherwise the record carries the out-of-range flag.
- **`exp_neg(d)`** for d >= 0 in Q.20, giving Q.31:
  1. `u = mulhu(d << 7, round(2^31 log2 e))`, i.e. d log2 e in Q.26.
  2. Its integer part k is a shift.
  3. The fraction goes through a 129-entry table of 2^(-j/128) with linear interpolation on the next 19 bits.
  - Terms with d >= 22 are dropped (e^-22 = 2.8e-10).
  - Measured over all 23 M inputs: the function never increases, and where its value is at least 2^-10 the largest
    relative error is 3.7e-6 (2^-18.05); below that, the absolute error is what matters (the truncation to Q.31 makes
    the relative error of the smallest values large).
- **Per-core sum**: a 64-bit accumulator of Q.31 terms; `S_c = acc >> 10` (at most 1501 * 2^21 < 2^32).
- **Decision**, with `delta = X - T` in Q.20:
  - If delta <= 0, compare `lhs = S` with `rhs = exp_neg(-delta) >> 10`.
  - If 0 < delta < 8, compare `lhs = S * exp_neg(delta) >> 31` with `rhs = 2^21`.
  - If delta >= 8, the rule cannot fire (S <= 1501 < e^8).

**Error bound** (relative, i.e. in the log margin). The card's computation is within about 2^-15.7 of the exact value,
bounded here by 2^-15 = 3.1e-5; this file lists the contributions but does not derive the bound step by step. The
contributions are:
- the conversions;
- the table, applied at three levels;
- the truncations;
- the dropped terms.

The host's float32 rule is itself within about 1.0e-4 (2^-13.3) of exact in the worst case (a naive sum of 1501
terms plus the rounding of log-softmax).

**Band**: the collector marks a token **undecided** when `|lhs - rhs| <= rhs >> 10`, i.e. when the margin is within
2^-10 (9.8e-4) of the threshold. That is more than 7 times the two bounds together. A token the card decides is
therefore both the exact choice and the float32 host's choice. An undecided token is decided by the host.

**Host fallback** (`sram_whisper.py _ts_fallback`). For an undecided token the host:
1. starts a new generation of the token ring;
2. runs that one step again with the logits kept in DRAM (blocking);
3. applies the original host rule to them;
4. writes the token and the next state;
5. queues the free-running loop again.

On the FLEURS test sets this happened for 3 of 53,451 tokens. All 3 came out identical to the host-driven pass; in
all three the card's own guess was already right, so a fallback that changes the token has not occurred in these
tests (the rewind and re-queue themselves ran each time).

A NaN or infinite logit is outside the scope, as on the default path. Among the allowed timestamps it sets the
out-of-range flag, so the host decides that token; when no timestamp is allowed at that step it is not flagged.

## Validation

FLEURS test sets: 647 English and 650 Japanese clips. Keep lists `keep_en_script` / `keep_ja_100`; Blackhole p150b.

| check | result |
|---|---|
| `ts_offline.py synth n_synth=6000`: synthetic adversarial cases (margins a few ulp from the threshold, equal timestamps, a single allowed timestamp, extreme and out-of-range values, empty sets), 3 core splits | 5,026 cases, 0 decided cases that differ from the reference or the exact decision |
| `ts_offline.py real=`: logits recorded on the card (host-driven passes, 200 clips per language) replayed through the model with the program's column split and three other splits | 5,766 en + 10,140 ja tokens: state replay identical, 0 decided tokens that differ, 1 undecided |
| `ts_test.py shadow`: per token on the card, choice, flags and next state against the host's rule, the transition and the bit-true model on the same logits | 53,451 tokens, 0 mismatches; 3 undecided (the card's guess was right on all 3); column layout = model |
| `ts_test.py ident`: card-driven against host-driven pass on the same encoder output, all test clips | 647 / 647 and 650 / 650 identical ids and stop; 3 host fallbacks |
| the pipeline with `--guard always` (the timestamp pass on every clip), `TS_RULES=card` against `host` | 647 / 647 and 650 / 650 identical |
| `ts_test.py inter`: timestamp passes and default utterances of both languages alternating, 80 clips per language | 160 / 160 timestamp passes identical to host-driven, 160 / 160 utterances identical to the reference ids |
| `ts_test.py long`: a 60-minute Japanese recording (not distributed) through the long path (30-s windows inside the VAD regions, seek by the timestamps) | every window (seek, stop incl. loop stops, segment ids) identical to the host-driven path |
| default path with the timestamp programs loaded | test sets identical to the reference ids (and the six FLEURS sets); per-token time unchanged |

## Measured cost

| | en | ja |
|---|---|---|
| default loop, us per token | 202.1 | 139.5 |
| timestamp pass, host-driven, us per token | 1345 | 621 |
| timestamp pass, card-driven, us per token | 209.2 | 142.7 |
| card-driven, fixed cost per pass | 0.53 ms | 0.48 ms |

Timing notes:
- **Per token**: the card adds 3 - 7 us over the default loop. That is the fixed-point sum over the timestamp
  columns on the cores that hold them (224 per core in English, 96 in Japanese) and the collector's combine step.
- **Long audio** (30-s windows, Japanese): `encode()` + `decode_timestamps()` takes 9.3 ms + 157 us per token of
  wall time per window. That is what `transcribe()` costs on the same windows (9.2 ms + 162 us per token): the prompt
  and the first steps are queued behind the encoder without a host wait.
- **60-minute Japanese recording** (not distributed; 195 windows): 4.0 s of card time instead of 10.0 s host-driven.
- **Code size**: the timestamp programs' data-movement kernel is bigger (non-collector 3.8 KB, collector 5.7 KB of
  code, against 1.7 / 2.2 KB). Only the timestamp-mode traces carry it.
- **Kernel-config placement**: with the default `VP_TS_CFG_PAD` (1088 bytes) the placement is in the fast range
  (832 - 1344; outside it, 3.5 us more per token).

## Running the tests

Device tests go through `dev_batch.sh`, the offline check through `cjob.sh` (paths inside the container: `/work` =
`whisper/`). `bash whisper/tools/validate.sh ts` runs the first two on all test clips:

```bash
bash whisper/tools/dev_batch.sh 900 "python3 /work/ts_test.py shadow --n 650"   # card vs host rule vs model at every token
bash whisper/tools/dev_batch.sh 900 "python3 /work/ts_test.py ident --n 650"    # card-driven = host-driven ids and stop
bash whisper/tools/dev_batch.sh 900 "python3 /work/ts_test.py inter --n 80 --ref-en /work/cer_debug/g28_en.jsonl --ref-ja /work/cer_debug/g28_ja.jsonl"
bash whisper/tools/dev_batch.sh 900 "python3 /work/ts_test.py long --wav /work/out/lt_en15m.wav --lang en --check"
bash whisper/tools/dev_batch.sh 900 "python3 /work/ts_test.py record --n 200 --langs en --npz /work/out/ts_en.npz"
bash whisper/tools/cjob.sh 600 "python3 /work/ts_offline.py"                    # no device: constants, primitives, synthetic cases
bash whisper/tools/cjob.sh 600 "python3 /work/ts_offline.py real=/work/out/ts_en.npz"
```

`long` takes any 16-kHz mono WAV, for example one made by `mk_longtest.py` ([SERVER.md](SERVER.md)), and optionally
`--regions` (a JSON list of `[start_s, end_s]`), `--out` / `--ref` to store and compare its windows. For Japanese,
`long` takes `--lang ja` with a Japanese file, and `record` takes `--langs ja`.

Every device mode ends with `TS_TEST <mode> PASS` or `FAIL`. Differences are printed as `BAD` lines, and model
disagreements in `ts_offline.py` as `BUG` lines. The expected count of both is 0.
