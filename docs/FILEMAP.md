# File map

Index of the code, grouped by role; one line per file from its docstring or header comment.
Paths are relative to the repository root; `whisper/` is the directory mounted at `/work` in the container.
Group (a) was made by reading the code (imports reached with the argparse defaults of `sram_whisper.py` and the
default environment).

## (a) The pipeline: `whisper/sram_whisper.py` with default options

Import closure (14 local modules; lazy imports included when the defaults reach them):

- `whisper/sram_whisper.py` — Whisper large-v3-turbo on Blackhole: tt-metal's encoder + the SRAM-resident decoder (sram_decoder.py), greedy.
- `whisper/sram_decoder.py` — Whisper decoder layer with the weights resident in each core's SRAM (Blackhole), built from stock ttnn programs.
- `whisper/fused.py` — Custom programs for the SRAM decoder, launched from Python with ttnn.generic_op.
- `whisper/sram_fused.py` — Decoder layer of sram_decoder.py with our own gather-matmul program (fused.py) in place of "matmul, then add".
- `whisper/vocab_prog.py` — The vocabulary step of the token loop as one program: logits = y @ table, argmax, token and position feedback.
- `whisper/enc_variants.py` — tt-metal's Whisper encoder (transformer stack) re-stated with its numeric settings exposed as knobs.
- `whisper/enc_qkv.py` — Encoder Q/K/V linear as our own program: q, k, v = split(x @ W + b), written in the layout the attention reads.
- `whisper/enc_fc1.py` — Encoder fc1 as our own program: GELU(x @ W + b) with the GELU hidden behind the matmul.
- `whisper/enc_sdpa.py` — Encoder self-attention as our own program: every core computes the heads 2cx, 2cx + 1 for its query tile rows from
- `whisper/enc_addnorm.py` — Encoder "add + layer norm" as our own program: h1 = h + o and x = h1 * rsqrt(mean(h1^2) + eps) in one launch.
- `whisper/feat_fast.py` — Whisper log-mel features, bit-identical to transformers' WhisperFeatureExtractor (torch path, dither 0, no
- `whisper/enc_pipe.py` — Per-utterance device work before the token loop as ONE trace: conv front end -> encoder (the installed
- `whisper/fe_short.py` — Shortened conv front end (EncPipe, FE_SHORT=1).
- `whisper/enc_kv5.py` — Cross-attention K/V, kv_mode "v5" (EncPipe, ENC_KV=v5): ONE program of ours between the stock fused K/V linear and

Kernels the default configuration compiles (26 sources) and the local headers they include (6):

- `whisper/kernels/arena_rd.cpp` — Arena restore (sram_decoder.Arena.restore, ARENA_RD=1): this core reads its slice of the arena's DRAM image, page by
- `whisper/kernels/dl_compute.cpp` — One token through a whole decoder layer on one core of the layer's ring (20 cores, weights resident in SRAM).
- `whisper/kernels/dl_io.cpp` — Data movement of the merged decoder-layer program on a layer core (compute side: dl_compute.cpp).
- `whisper/kernels/da_compute.cpp` — Attention core of the merged decoder-layer program (one head per core): self attention on the resident key/value
- `whisper/kernels/da_io.cpp` — Data movement of the merged decoder-layer program on an attention core (compute side: da_compute.cpp).
- `whisper/kernels/vp_compute.cpp` — Vocabulary step of the token loop on one core: logits = y @ W for this core's columns of the table (vocab_prog.py).
- `whisper/kernels/vp_io.cpp` — Vocabulary step: control on every core (vocab_prog.py; compute side vp_compute.cpp).
- `whisper/kernels/vp_pack.cpp` — Lays out the DRAM part of the vocabulary table for vp_rd.cpp (once per table; runs on every streaming core for its *(only when a vocabulary table spills to DRAM (English list: yes, Japanese: no))*
- `whisper/kernels/vp_rd.cpp` — Vocabulary step: streams this core's columns of the DRAM part of the table into cb_ws (vocab_prog.py). *(only when a vocabulary table spills to DRAM (English list: yes, Japanese: no))*
- `whisper/kernels/ean_init.cpp` — Once per encoder run, before the first "add + layer norm" program: the state tensor of every core.
- `whisper/kernels/ean_compute.cpp` — Encoder "add + layer norm" on one core of the 10 x 10 grid (enc_addnorm.py; data movement: ean_io.cpp):
- `whisper/kernels/ean_io.cpp` — Data movement of the encoder "add + layer norm" program (compute side: ean_compute.cpp), two kernels per core:
- `whisper/kernels/eq_init.cpp` — Once per encoder run, before the first Q/K/V program: its state tensor on every core (as efc1_init.cpp).
- `whisper/kernels/efc1_pack.cpp` — One-off: lay the fc1 weights out for efc1_w.cpp. A slot (core column cx, group g) holds the output columns
- `whisper/kernels/eqs_compute.cpp` — Encoder Q/K/V linear for our attention program (enc_sdpa.py, kernels/esd_compute.cpp): eq_compute.cpp with the
- `whisper/kernels/eqs2_dm.cpp` — Data movement of the encoder Q/K/V program for our attention with two lanes (enc_lane.h), both processors from
- `whisper/kernels/esd_compute.cpp` — Encoder self-attention, one core of the 10 x 10 grid (enc_sdpa.py; operands from kernels/eqs_compute.cpp /
- `whisper/kernels/e7_help_dm.cpp` — Data movement of a core that computes moved attention jobs (kernels/e7_help.h): the helper of a column in the spare
- `whisper/kernels/epf_dm.cpp` — Group 0 of a weight tensor into the slot that outlives the programs (enc_fc1.py: Pre; enc_lane.h: Prefetch), by
- `whisper/kernels/pre_init.cpp` — Once per encoder run: the word behind the slot that outlives the programs (enc_fc1.py: Pre) says "holds nothing".
- `whisper/kernels/efn_compute.cpp` — Encoder: h1 = h + o, x = norm(h1), y = GELU(x @ W + b) as ONE launch, on one core of the 10 x 10 grid
- `whisper/kernels/efn2_dm.cpp` — Data movement of the encoder's fused "add + layer norm + fc1" program with two lanes (enc_lane.h), both
- `whisper/kernels/fe_fill.cpp` — Shortened conv front end (enc_pipe.EncPipe, FE_SHORT=1): rebuilds the 1500-position embedding F from the output S
- `whisper/kernels/kv5_rd.cpp` — Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), data movement processor 0: reads this core's tiles of
- `whisper/kernels/kv5_compute.cpp` — Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), compute: the nk K tiles of this core are transposed
- `whisper/kernels/kv5_wr.cpp` — Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), data movement processor 1: writes the packed 8-bit
- `whisper/kernels/gelu_p8.h` — GELU for the 4 tiles of a committed fc1 sub-block, on the pack thread, in ONE SFPU call: as exact as float32 allows
- `whisper/kernels/noc_fan.h` — The same bytes to the same local address of n cores: one unicast write per core, as noc_async_write issues them,
- `whisper/kernels/noc_out.h` — "The NIU has finished reading this write's data from L1": the condition before a write's source is overwritten.
- `whisper/kernels/enc_lane.h` — Two lanes for the transfers of the encoder's matmul programs (x along a core row, weights and arenas down a core
- `whisper/kernels/ean_xg.h` — ENC_XG: the sums-of-squares exchange of the encoder's add + layer norm (ean_io.cpp, efn2_dm.cpp, efn_io.cpp) in a
- `whisper/kernels/e7_help.h` — The attention's moved jobs (enc_sdpa.py, ENC_E7): a core that computes (head, query tile row) jobs of other cores

Entry points built on the pipeline:

- `whisper/serve.py` — OpenAI-compatible transcription server for the Blackhole Whisper pipeline (sram_whisper.SramWhisper).
- `whisper/tools/serve.sh` — serve.sh start|stop|status|run|wait-ready [server options]   -   the transcription server (whisper/serve.py) in the container

## (b) Evaluation, comparison and support tools

- `whisper/cer_eval.py` — Character error rate of each result file in cer/ against the FLEURS references, plus agreement and latency.
- `whisper/cer_pair.py` — Paired CER comparison of two result files in cer/ (same method as the PAIR lines of cer_eval.py).
- `whisper/cer_vs.py` — CER of result files on the 648 FLEURS-ja clips without f0110/f0325, paired against a base file.
- `whisper/eval_pair.py` — Generic pooled paired comparison of result files by prefix (statistics and normalisation as in eval_pooled.py).
- `whisper/eval_pooled.py` — Pooled paired comparison of the fc1 variants over FLEURS test + validation + train (file names below, in cer_debug/):
- `whisper/eval_sets.py` — Error rate of result files against the FLEURS references, with a paired comparison against a baseline file.
- `whisper/fb_rule_eval.py` — Offline choice of the early-stop rule for the repetition fallback (no device).
- `whisper/ref_cer.py` — Reference transcription of the clip set with the original PyTorch model on the host CPU (float32, greedy).
- `whisper/fetch_fleurs.py` — Download a public FLEURS split and unpack it (wav files + meta.json).
- `whisper/tt_whisper_cer.py` — Transcribe a clip set on Blackhole with a chosen weight precision; one JSON line per clip (text + token ids).
- `whisper/vocab_prune.py` — Classify the Whisper vocabulary by script and build keep-lists for a Japanese + English deployment.
- `whisper/vocab_count.py` — Count how often each Whisper token occurs in a large English and a large Japanese text corpus.
- `whisper/vocab_plan.py` — Size of language-targeted vocabularies for Whisper large-v3(-turbo), from script classes + corpus counts.
- `whisper/layer_ref.py` — PyTorch fp32 reference for the decoder: per-layer inputs/outputs at every decode position of a real clip.
- `whisper/tt_health.py` — Is the card usable? Opens the device, runs one small matmul on it and compares with the host. A few seconds.
- `whisper/feat_check.py` — feat_fast.FastLogMel vs the HF WhisperProcessor on every clip of both evaluation sets (host only, no device).
- `whisper/attn_stats.py` — Host only (no device): the encoder self-attention of the float model on real clips.
- `whisper/tools/av_encode.py` — av_encode.py IN OUT CONTAINER CODEC [BITRATE]   re-encode audio with PyAV (prep environment: /opt/asr-prep/venv/bin/python):
- `whisper/tools/cjob.sh` — cjob.sh <seconds> "<command in the container, cwd /tt>"      host-only jobs (NO device) in the container (TT_CONTAINER, default ttw)
- `whisper/tools/cmp_float.py` — pipeline transcripts (ids) of a run vs the float model's greedy ids of the nll cache (first clips of the test sets)
- `whisper/tools/cmp_float2.py` — -
- `whisper/tools/cmp_ids.py` — -
- `whisper/tools/cmp_lines.py` — -
- `whisper/tools/dev_batch.sh` — dev_batch.sh <seconds> "<command in the container, cwd /tt; no quotes or pipes inside: put them in a script>"
- `whisper/tools/final_d.sh` — decoder change: sources $2 (file tag $1) against the six-set run $4 (same ids expected); stress; timing against the
- `whisper/tools/final_g.sh` — encoder variant $1 (file tag $2, sources $3) against the six-set run $4 (same ids expected); stress; timing against
- `whisper/tools/hang_guard.sh` — Test helper (host side): run a device command that may hang while holding the device lock; on a timeout reset
- `whisper/tools/make_container.sh` — make_container.sh [tt-metal checkout]     create and start the container every script here assumes (docs/SETUP.md)
- `whisper/tools/make_prep_env.sh` — make_prep_env.sh [prefix]     run INSIDE the container: creates the audio-prep helper's Python environment
- `whisper/tools/med.py` — -
- `whisper/tools/nll_ana.py` — per-clip view of an enc_nll result file: how the KL is distributed over clips, robust comparisons
- `whisper/tools/pace_upload.py` — pace_upload.py URL FILE OUT.json [options] [field=value ...]   multipart upload to serve.py at a fixed rate (stdlib only).
- `whisper/tools/serve_unit.sh` — serve_unit.sh [--system]   prints a systemd unit file for the transcription server (tools/serve.sh run) to stdout.
- `whisper/tools/trace_ring_sim/both.py` — -
- `whisper/tools/trace_ring_sim/ks2.py` — -
- `whisper/tools/trace_ring_sim/ksens.py` — -
- `whisper/tools/trace_ring_sim/kstep.py` — -
- `whisper/tools/trace_ring_sim/one.py` — -
- `whisper/tools/trace_ring_sim/pad.py` — -
- `whisper/tools/trace_ring_sim/pad2.py` — -
- `whisper/tools/trace_ring_sim/run1.py` — -
- `whisper/tools/trace_ring_sim/scan.py` — -
- `whisper/tools/trace_ring_sim/sta.py` — A Python port of the trace allocator of tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413):
- `whisper/tools/trace_ring_sim/two.py` — -
- `whisper/tools/val6_env.sh` — accuracy runs on the six FLEURS sets (test / validation / train, ja and en) with environment settings for the run;
- `whisper/tools/validate.sh` — validate.sh [stress] [sets] [ts] [six]  the checks every change of this project had to pass, on this tree (/work)
- `whisper/tools/validate_inner.sh` — validate_inner.sh <part> <output dir>     runs inside the container (started by validate.sh through dev_batch.sh)
- `whisper/wt/ev/ana.py` — Held-out evaluation of one clip set: error rates (normalisation of /work/eval_sets.py), paired differences against
- `whisper/wt/ev/ana_all500.sh` — keep_en_script vs keep_en_100 on all clips of each held-out set (no float32 reference needed)
- `whisper/wt/ev/ana_ev.sh` — held-out analyses for keep_en_script (EV_MAIN=es) and keep_en_100 on the fresh LibriSpeech sample (EV_MAIN=k100)
- `whisper/wt/ev/ana_ls2.sh` — -
- `whisper/wt/ev/cmp_nots.sh` — -
- `whisper/wt/ev/keep_rule.py` — Rule-based English keep lists (no frequency threshold), from /work/vocab_groups.json only (no transcript is read).
- `whisper/wt/ev/prep_ls2.py` — A second, disjoint LibriSpeech test-other sample -> /work/heldout/en_ls_other2/ (format of wt/ho/prep_sets.py).
- `whisper/wt/ev/ref_ids.py` — Float32 PyTorch reference (as /work/ref_cer.py: greedy, full vocabulary, forced language, no timestamps, HF default
- `whisper/wt/ev/refscan.py` — Scan every float32 reference with token ids: special ids >= 50257 other than end of text, Japanese single-character
- `whisper/wt/ev/worse.py` — Clips where keep_en_script (ev_s*) has more word errors than keep_en_100 (g14*) on FLEURS en train / test / dev.
- `whisper/wt/ho/ana.py` — Held-out evaluation of one clip set: error rates (normalisation of /work/eval_sets.py), paired differences against
- `whisper/wt/ho/ana_all.sh` — all held-out analyses -> stdout (container)
- `whisper/wt/ho/edge_table.py` — Edge-case table: per clip, each system's text (or '-' if missing), ids v24 = v12 = v24b, pipeline flags.
- `whisper/wt/ho/fetch.py` — Anonymous download of single files from public HF dataset repos into /work/heldout/raw/<repo with __>/.
- `whisper/wt/ho/make_edge.py` — Synthesise the edge-case clip sets /work/heldout/edge_ja and /work/heldout/edge_en from the held-out clips.
- `whisper/wt/ho/mkbatch.sh` — mkbatch.sh <batch no> <lang>:<set dir in container>:<tag prefix>:<labels comma list> ...  -> cer_debug/ho_batchN.sh
- `whisper/wt/ho/prep_sets.py` — Unpack held-out (non-FLEURS) clip sets from downloaded parquet shards into /work/heldout/<set>/ (16 kHz mono PCM_16
- `whisper/wt/ho/probe_repos.py` — List files / gating / licence of candidate public dataset repos (anonymous).
- `whisper/wt/ho/ref_chain.sh` — host side: float32 reference jobs one after the other (each its own cjob, < 2.5 h; resumable)
- `whisper/wt/ho/ref_chain2.sh` — -
- `whisper/wt/ho/ref_ids.py` — Float32 PyTorch reference (as /work/ref_cer.py: greedy, full vocabulary, forced language, no timestamps, HF default
- `whisper/wt/ho/ref_run.sh` — float32 reference over clip sets: ref_run.sh <lang>:<set>[:limit] ...   (resumable)
- `whisper/wt/ho/ts_ana.py` — Timestamp-mode float32 (ho_<set>_ts.jsonl) against no-timestamp float32 (_ref), the V100 (_v100d, _v100b1) and v24;
- `whisper/wt/ho/ts_chain.sh` — host side: timestamp-mode float32 runs, one cjob per set (each well under 2.5 h; resumable)
- `whisper/wt/ho/ts_ids.py` — Float32 PyTorch, greedy WITH timestamps (return_timestamps=True, single 30-s window, beam 1, no sampling); keeps the
- `whisper/wt/ho/worst.py` — Clips where system B loses most edits against A (normalisation of eval_sets.py).
- `ttrun` — ttrun "<command>": run a command in the ttw container (cwd /tt) with exclusive use of the Blackhole card.
- `thermal_sampler.sh` — thermal_sampler.sh <logfile>: one line per second: time, AICLK [MHz], ASIC temperature [mC], power [uW], current [mA], vcore [mV]
- `whisper/run_tt_whisper.sh` — Run Whisper on the Blackhole card and print per-clip latency.

## (c) Tests of single programs (`*_test.py`)

- `whisper/dl_test.py` — Decoder with one program per layer (decoder option merged=1): agreement with PyTorch and time per token.
- `whisper/ean_test.py` — Encoder "add + layer norm" (enc_addnorm.AddNorm) against tt-metal's add + layer_norm, same operands.
- `whisper/efn_test.py` — Encoder "add + layer norm + fc1" as one launch (enc_fc1.Fc1K.fused) against the two programs it joins
- `whisper/en_split_test.py` — English table split hot (SRAM) / cold (DRAM): exactness against PyTorch fp32 and against one big table, and time.
- `whisper/eq_test.py` — Encoder Q/K/V: our program (enc_qkv.QkvK) against tt-metal's linear + nlp_create_qkv_heads, same operands.
- `whisper/esd_test.py` — Encoder self-attention: our two programs (enc_qkv.QkvS + enc_sdpa.SdpaK) against tt-metal's path as the encoder
- `whisper/fc1_test.py` — Encoder fc1: our program (enc_fc1.Fc1K) against tt-metal's fc1 of the `fast8` encoder, same operands.
- `whisper/gelu_model_test.py` — Host only: what a GELU approximation in the encoder's fc1 costs in the float model (everything else exact).
- `whisper/sdpa_model_test.py` — Host only: what the approximations of an own self-attention cost in the float model (everything else exact).
- `whisper/sdpa_pad_test.py` — tt-metal's attention op and the rows that pad a sequence to whole tiles: does their content reach the result?
- `whisper/serve_test.py` — Test client for serve.py (stdlib HTTP; numpy / soundfile / soxr only to make test audio).
- `whisper/sram_decoder_test.py` — All 4 decoder layers + final norm + vocabulary table, weights resident in SRAM: agreement with PyTorch and time/token.
- `whisper/sram_layer_test.py` — One SRAM-resident decoder layer on real weights: agreement with PyTorch at every position, then time per token.
- `whisper/stock_decoder_test.py` — Baseline for sram_decoder_test.py: tt-metal's own 4 decoder layers + final norm + LM head on the same reference.
- `whisper/stock_layer_test.py` — Baseline for sram_layer_test.py: tt-metal's own Whisper decoder layer on the same reference inputs.
- `whisper/ts_test.py` — Device tests of the timestamp rules on the card (TS_RULES=card, docs/TIMESTAMP_RULES.md). In the container:
- `whisper/vdram_test.py` — Vocabulary table entirely in DRAM (decoder option vocab=dram) vs the current SRAM / hot+cold table.
- `whisper/vp_test.py` — The vocabulary program alone (vocab_prog.py): correctness against float64 on the stored operands, and time.

## (d) Measurement probes and experiments

Main tree (`whisper/*.py` not listed above):

- `whisper/bcast_probe.py` — Probe: broadcast in a rectangle of cores with NoC multicast + tag words (kernels/bcast_probe.cpp).
- `whisper/cold_probe.py` — Cold part of a split vocabulary table: stock matmul over an 8-bit table in DRAM on the final hidden vector, with
- `whisper/decode_fast.py` — Fast decoding to float32 mono 16 kHz with the samples of the helper's PyAV path (prep_helper.py Job._decode:
- `whisper/dram_probe.py` — How fast can worker cores read from DRAM? (kernels/dram_probe.cpp)
- `whisper/dstep_probe.py` — What one step of the decoder's matmuls costs (kernels/dstep_compute.cpp): a 1x32 slice of x times one 8-bit
- `whisper/e7_probe.py` — e7 probe (step 1): what sets the attention program's end? The attention program (enc_sdpa.SdpaK, with the weight
- `whisper/e7_run.py` — e7: the attention program (enc_sdpa.SdpaK, with the weight prefetch as in the encoder) under ENC_E7 modes:
- `whisper/elfsz.py` — Host only: packed sizes (LOAD segments) of the kernels a run used, from generated/inspector/kernels.yaml.
- `whisper/enc_block_err.py` — The two updates of one encoder layer on the device against the float model on the same input: the attention
- `whisper/enc_breakdown.py` — Breakdown of SramWhisper.encode() (features, front end, encoder trace, cross K/V, reload), op by op.
- `whisper/enc_dbg.py` — Debug: run the encoder of a variant eagerly on one clip and report non-finite values after every op.
- `whisper/enc_eq_check.py` — ENC_EARLY: the encoder's output and the 8 resident K/V views, switch off against on, per clip.
- `whisper/enc_kl.py` — Does an encoder variant change what the decoder sees? A continuous, paired measure (CER on 650 clips moves by
- `whisper/enc_kl_model.py` — Host only: what ONE numeric approximation in the encoder does to the decoder's predictions (float model, everything
- `whisper/enc_layer_err.py` — One encoder layer at a time on the device, fed with the float model's own input of that layer: the error a
- `whisper/enc_nll.py` — How far an encoder variant moves the DECODER's predictions from the float model's: a measure with far more
- `whisper/enc_pipe_check.py` — Bit-identity of the resident cross-attention keys/values (layer.kt / layer.vt of the 4 decoder layers) between
- `whisper/enc_pipe_kv.py` — Faster variants of EncPipe.kv() (cross-attention K/V of the 4 decoder layers). Experimental; kv_probe.py times them
- `whisper/enc_probe.py` — Which numeric setting of tt-metal's Whisper encoder costs accuracy? Encoder output against PyTorch float32.
- `whisper/enc_repeat.py` — Does a traced encoder give the same output twice? enc_nll.py found encoder outputs that belong to no clip in 3-5 %
- `whisper/enc_short_cer.py` — Host only (PyTorch float32, greedy): what does running the encoder on fewer than 1500 frames do to the TRANSCRIPTS?
- `whisper/enc_speed.py` — Encoder speed + accuracy for enc_variants variants.
- `whisper/fc1_hist.py` — Host only: distribution of the encoder fc1's pre-activations in the float model on real clips, and what a GELU
- `whisper/fc1_probe.py` — Probe: how much of the encoder fc1's GELU can hide behind the matmul (compute only, everything resident).
- `whisper/fc1_real.py` — fc1 on real activations: tt-metal's program against ours, each compared with float64 computed from ITS OWN input.
- `whisper/fe_check.py` — FE_SHORT: the encoder's input and the 8 resident K/V views, FE_SHORT=0 against FE_SHORT=1, per clip.
- `whisper/fe_cmp.py` — compare two fe_check.py dumps: python3 fe_cmp.py off.pt on.pt
- `whisper/fe_probe.py` — Premise check for a shortened conv front end: does tt-metal's conv1d give the same bits for the same window when
- `whisper/fe_probe2.py` — Shortened front end + fe_fill against the full front end, padded bytes included; device times as traces.
- `whisper/feat_par_check.py` — Host-only bit check: FastLogMel with FEAT_PAR=1 / FEAT_TAIL widths against the old code path (FEAT_PAR=0, 3000 frames).
- `whisper/feat_prof2.py` — Host-only: FastLogMel's statements timed in sequence, as the call runs them (no device).
- `whisper/feat_thr_check.py` — Host-only: are FastLogMel's features the same bits at other torch thread counts? feat_thr_check.py <clips per lang> <threads,...>
- `whisper/fuse_probe.py` — Custom-program probes for the SRAM decoder (ttnn.generic_op), one ring of 20 cores, random data.
- `whisper/gapx.py` — Launch-gap experiments: per-token device time of traces holding k token steps (the pipeline's step, the same
- `whisper/gelu_fit2.py` — Host only: the GELU bump polynomial of kernels/gelu_r7i.h fitted for the encoder's real fc1 pre-activations.
- `whisper/gelu_fit3.py` — Host only: how exact can the GELU bump polynomial be made, by degree (see gelu_fit2.py for the setting).
- `whisper/gelu_fit4.py` — Host only: the degree-10 GELU bump polynomial as the SFPU can evaluate it.
- `whisper/gelu_fit5.py` — Host only: GELU bump as a low-degree polynomial raised to a power of two (fewer SFPU instructions per row).
- `whisper/gelu_fit6.py` — Host only: the chosen GELU form with one coefficient as a 16-bit immediate (kernels/gelu_p8.h).
- `whisper/gelu_probe.py` — Probe for cheap SFPU GELU routines (copy of fc1_probe.py, extended): speed inside the fc1 and the routine's own error.
- `whisper/gelu_ref.py` — Host-only numerical design of cheap SFPU GELU approximations (no device).
- `whisper/kv5_cmp.py` — compare two kv5_dump.py files: python3 kv5_cmp.py a.pt b.pt
- `whisper/kv5_dump.py` — K/V bytes as the decoder reads them, per clip, for one kv_mode (compare two runs with kv5_cmp.py).
- `whisper/kv5_probe.py` — Cross-attention K/V stage: device time of kv_mode v4 / v5 and their op costs, bit-identity of the 8 staged results.
- `whisper/kv_probe.py` — Device time of K/V-preparation variants (enc_pipe_kv.EncPipeKV) and bit-identity of their 8 staged tensors
- `whisper/kvcmp_probe.py` — PROMPT_KV_ONLY check: dump the device state that later steps read, for a comparison of a run with the switch on
- `whisper/l1_info.py` — -
- `whisper/launch_probe.py` — Probe: what a program launch costs on the encoder's 10 x 10 grid, and what it depends on.
- `whisper/ln_fold_study.py` — Host-only study (no device): what does folding the encoder layer norms into the weights of the next matmul cost?
- `whisper/ln_fuse_probe.py` — Layer norm fused into the gather matmul (kernels/gmm_ln_compute.cpp): one ring of 20 cores, checked against torch
- `whisper/ln_sweep.py` — Layer norm / add on the 1500x1280 residual stream: interleaved L1 vs sharded layouts (random data).
- `whisper/longform.py` — Long audio: the device-independent part of the server's long path (no ttnn, no torch).
- `whisper/mk_longtest.py` — Long test audio from the clips of a public set (FLEURS or a held-out set of wt/ho/), deterministic:
- `whisper/mm_sweep.py` — Matmul program-config sweep for the 4 encoder matmul shapes (random data, activations L1 interleaved, weights
- `whisper/noc_rate_probe.py` — Probe: what the NIUs and the NoC links of the 10 x 10 grid carry (kernels/noc_rate.cpp).
- `whisper/outg_probe.py` — Probe: is a write's source still being read out of L1 when noc_async_writes_flushed() returns? (kernels/outg_probe.cpp;
- `whisper/pack8_study.py` — Host only: how the packer turns float32 DEST values into 8-bit block floats (data: gelu_probe.py out8).
- `whisper/pipe_probe.py` — Device time of the parts of EncPipe's trace, and of K/V-preparation variants (bit-identity against kv v1).
- `whisper/prep_client.py` — Server side of the audio-prep helper (prep_helper.py): starts it, sends jobs, dispatches its events (stdlib only).
- `whisper/prep_helper.py` — Audio-prep helper of serve.py: decoding, gain normalisation and Silero VAD for the long path, in its own process and
- `whisper/prim_probe.py` — Probe of the building blocks of the merged decoder-layer program (kernels/prim_compute.cpp).
- `whisper/pv3_probe.py` — p @ V + sum as one matmul with three output columns over a nine-plane in1 layout (kernels/pv3_probe.cpp).
- `whisper/reload_probe.py` — Device time of the two parts of the `reload` stage: the arena restore and the cross K/V copies.
- `whisper/replay_probe.py` — Probe: what one trace replay costs on the device, and what it depends on.
- `whisper/sattn_probe.py` — Decoder self attention with the key/value caches resident in SRAM, one head per core (kernels/sattn_*.cpp).
- `whisper/score_range.py` — Host only: the range of the encoder self-attention's scores (float model), for the fixed offset of our attention
- `whisper/sdpa_emu.py` — Host only: which approximation of our attention kernel costs what (cached q, k, v of one layer, attn_stats.py).
- `whisper/sdpa_probe.py` — Probe: one core's share of the encoder self-attention as our own compute kernel (compute only, operands resident).
- `whisper/sdpa_ttm_err.py` — tt-metal's attention program on the cached q, k, v of one layer (attn_stats.py), the error measures of sdpa_probe.py.
- `whisper/sock_probe.py` — Probe: ways to get two words per trace replay from the device to the host.
- `whisper/split_model.py` — split_model.py [OUT_DIR]   split faster-whisper's Silero VAD v6 (silero_vad_v6.onnx from the installed package) into
- `whisper/sram_layer_debug.py` — Where inside the SRAM layer does the error against PyTorch come from? Compares device intermediates of one layer
- `whisper/stamp_probe.py` — Probe: dispatcher time stamps around trace replays. Needs the instrumented runtime copy (patch
- `whisper/stream_q_study.py` — Host only: what storing the encoder's residual stream as bfloat16 costs, relative to what a layer adds to it.
- `whisper/tagw_probe.py` — Probe / regression test: when the tag word at the end of ONE NoC write is visible in the receiver's L1, is every
- `whisper/tail_probe.py` — Where the token's tail goes: trace-slope time of the step with the glue operations added one at a time.
- `whisper/tiny_probe.py` — Probe: a one-row vector as 1x32 tiles instead of 32x32 tiles on the in0 side of the block matmul.
- `whisper/tokrd_tail.py` — Probe: wall-clock time from the card producing the end-of-text token to the host (a) seeing it in the loop and
- `whisper/tq_study.py` — Host-only numerical study (float PyTorch Whisper large-v3-turbo, CPU): low-bit quantization of
- `whisper/trunc_ref.py` — Host only (PyTorch fp32): how much does running the encoder on the first N frames (instead of the 30-s padded 1500)
- `whisper/ts_offline.py` — Offline validation of the timestamp rules' integer model (ts_rules.py, docs/TIMESTAMP_RULES.md); no device.
- `whisper/ts_rules.py` — Whisper's timestamp rules on the card: reference, state transition and a bit-true integer model of the kernels.
- `whisper/tt_whisper.py` — Whisper latency on the Blackhole card using tt-metal's whisper demo pipeline.
- `whisper/tt_whisper_probe.py` — Whisper turbo on Blackhole: (1) batch 1 vs 2 scaling, (2) per-op time breakdown of encoder and decoder.
- `whisper/vad_exact.py` — Exact parallel Silero VAD (faster-whisper 1.2.1's silero_vad_v6.onnx split by split_model.py).
- `whisper/vdram_cmp.py` — Compare the teacher-forced logits saved by two vdram_test.py runs (matched by token id).
- `whisper/vdram_l1_probe.py` — How the L1 of rows 8-9 can be given to something else when the vocabulary table is in DRAM (no decoder needed).
- `whisper/vocab_alarm.py` — Can an alarm computed from the hot logits alone predict that a cold column wins the table argmax?
- `whisper/w40gap_probe.py` — DL_W40 probe: device time per token step of the pipeline's decoder (vp=1) in its own configuration, by parts.
- `whisper/xattn4_probe.py` — Cross attention with four score rows per tile (kernels/xattn4_*.cpp) against the one-row program (kernels/xattn_*.cpp).
- `whisper/xattn_kv_check.py` — xattn=1 in the pipeline: are the resident cross-attention keys/values prepared on the card (SramWhisper.encode)
- `whisper/xattn_probe.py` — Cross attention with keys/values resident in SRAM, one head per core, our own compute kernel (kernels/xattn_compute.cpp).

Feature-extraction experiments (`whisper/prep/`):

- `whisper/prep/bf16_check.py` — all clips of both sets: ttnn's float32->bfloat16 (tile) conversion == torch .to(bfloat16)
- `whisper/prep/ft1.py` — -
- `whisper/prep/ft2.py` — -
- `whisper/prep/ft3.py` — -
- `whisper/prep/ft4.py` — -
- `whisper/prep/ft5.py` — -

## (e) Kernels not used by the default configuration

- `whisper/kernels/bcast_probe.cpp` — Probe: broadcast inside a rectangle of cores with NoC multicast, synchronised by tag words. Never hangs: every wait *(built only by bcast_probe.py)*
- `whisper/kernels/crta_check.cpp` — launch_probe.py tests=crta: common runtime arguments and the core's own coordinates, as a kernel sees them *(built only by launch_probe.py)*
- `whisper/kernels/dram_probe.cpp` — DRAM read-rate probe (dram_probe.py): this core reads `n` pages of `page` bytes of a DRAM tensor, `q` requests in *(built only by dram_probe.py)*
- `whisper/kernels/dstep_compute.cpp` — Probe: what one step of the decoder's matmuls costs. x = 1280 values stored densely, read as 40 1x32 tiles (in0); *(built only by dstep_probe.py)*
- `whisper/kernels/e7_esd_probe.cpp` — Encoder self-attention, one core of the 10 x 10 grid (enc_sdpa.py; operands from kernels/eqs_compute.cpp / *(built only by e7_probe.py)*
- `whisper/kernels/efc1_compute.cpp` — Encoder fc1 on one core of the 10 x 10 grid: out[M x 16 tiles] = GELU(x[M x 40] @ W[40 x 16] + b), with the GELU *(selected by --enc fast8k/fast8k2/fast8t/fast8n)*
- `whisper/kernels/efc1_init.cpp` — Once per encoder run, before the first fc1: the state tensor of the fc1 program on every core. *(selected by --enc fast8k .. fast9 (fc1k other than lofi))*
- `whisper/kernels/efc1_io.cpp` — Data movement of the encoder fc1 program (compute side: efc1_compute.cpp), one kernel on every core of the *(selected by --enc fast8k/fast8k2/fast8t/fast8n)*
- `whisper/kernels/efc1_w.cpp` — Weights of the encoder fc1 program: on every core, on the second data movement processor and its NoC (the x *(selected by ENC_LANES=0; --enc fast8k/fast8k2/fast8t/fast8n)*
- `whisper/kernels/efn_io.cpp` — Data movement, processor 0 / NoC 0, of the encoder's fused "add + layer norm + fc1" program (compute side: *(selected by ENC_LANES=0)*
- `whisper/kernels/efn_w.cpp` — Processor 1 / NoC 1 of the encoder's fused "add + layer norm + fc1" program (efn_compute.cpp, efn_io.cpp): *(selected by ENC_LANES=0)*
- `whisper/kernels/empty_cmp.cpp` — launch_probe.py: a compute kernel that does nothing *(built only by launch_probe.py)*
- `whisper/kernels/empty_dm.cpp` — launch_probe.py: a data movement kernel that does nothing, or (SPIN) nothing for SPIN wall-clock ticks *(built only by launch_probe.py, esd_test.py)*
- `whisper/kernels/eq_compute.cpp` — Encoder Q/K/V linear on one core of the 10 x 10 grid: out[M x 12 tiles] = x[M x 40] @ W[40 x 12] + b, as *(selected by --enc fast9/fast10 (qkvk without sdk))*
- `whisper/kernels/eq_io.cpp` — Data movement, processor 0 / NoC 0, of the encoder Q/K/V program (compute side: eq_compute.cpp; weights: *(selected by --enc fast9/fast10 (qkvk without sdk))*
- `whisper/kernels/eqs_io.cpp` — Data movement, processor 0 / NoC 0, of the encoder Q/K/V program for our attention (compute side: *(selected by ENC_LANES=0)*
- `whisper/kernels/eso_compute.cpp` — Encoder self-attention AND the projection behind it (out_proj) in one launch, one core of the 10 x 10 grid *(selected by enc_sdpa.SdpaO (no current caller))*
- `whisper/kernels/eso_io.cpp` — Data movement, processor 0 / NoC 0, of the encoder attention + out_proj program (compute: eso_compute.cpp; the *(selected by enc_sdpa.SdpaO (no current caller))*
- `whisper/kernels/fc1g_compute.cpp` — tanh_lean_init / gelu_tanh_lean in this file are adapted from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413): *(built only by gelu_probe.py)*
- `whisper/kernels/fc1p_compute.cpp` — Probe: the encoder's fc1 on one core with everything resident, to see how much of the GELU can hide behind the *(built only by fc1_probe.py)*
- `whisper/kernels/gelu_r7i.h` — GELU for the 4 tiles of a committed fc1 sub-block, on the pack thread, in ONE SFPU call (gelu_probe.py, *(selected by --enc ...+fc1g=r7)*
- `whisper/kernels/gmm_compute.cpp` — Parts of this file are derived from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413): *(selected by --opt merged=0 vp=0 (fused=1))*
- `whisper/kernels/gmm_ln_compute.cpp` — The matmul part of this file is derived, through gmm_compute.cpp, from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413): *(selected by --opt merged=0 vp=0 (fused=1))*
- `whisper/kernels/gomsg_dm.cpp` — Probe: copy this core's go-message slots (they carry the dispatch core's NOC coordinates, the target of the *(built only by sock_probe.py, stamp_probe.py)*
- `whisper/kernels/kv5_raw.cpp` — Check helper (kv5_dump.py): copies the pages of a tensor (e.g. bfloat8_b tiles, DRAM interleaved) byte for byte into *(built only by kv5_dump.py)*
- `whisper/kernels/noc_rate.cpp` — Probe: what a core's NIUs and the NoC links carry (noc_rate_probe.py). One kernel on every core of the grid, on the *(built only by noc_rate_probe.py)*
- `whisper/kernels/outg_probe.cpp` — outg_probe.py: is a write's source still being read when noc_async_writes_flushed() returns? *(built only by outg_probe.py)*
- `whisper/kernels/prim_compute.cpp` — Probe of the building blocks of the merged decoder-layer program. One core, x = 1280 values stored densely *(built only by prim_probe.py)*
- `whisper/kernels/pv3_probe.cpp` — pv3_probe.py: p @ V of the cross attention, today's form (ct = 2 from the layer's contiguous V, then the sum as a *(built only by pv3_probe.py)*
- `whisper/kernels/rp_cmp.cpp` — replay_probe.py: a compute kernel that does nothing and carries BLOAT unused 4-byte instructions per TRISC binary *(built only by replay_probe.py, stamp_probe.py)*
- `whisper/kernels/rp_dm.cpp` — replay_probe.py: a data movement kernel that spins SPIN wall-clock ticks (if defined) and carries BLOAT unused *(built only by replay_probe.py, stamp_probe.py)*
- `whisper/kernels/sattn_compute.cpp` — Decoder self attention for one head per core, key/value caches resident in this core's L1. *(selected by --opt merged=0 sattn=1)*
- `whisper/kernels/sattn_io.cpp` — Data movement for the self-attention program (sattn_compute.cpp), one head per core. *(selected by --opt merged=0 sattn=1)*
- `whisper/kernels/sdpap_compute.cpp` — Probe: one core's share of the encoder self-attention with everything resident in L1 (sdpa_probe.py). *(built only by sdpa_probe.py)*
- `whisper/kernels/sock_dm.cpp` — sock_probe.py: a data movement kernel standing in for one token step. Every core spins SPIN wall-clock ticks; then *(built only by sock_probe.py)*
- `whisper/kernels/tagw_probe.cpp` — Probe kernel (tagw_probe.py): is every byte of one NoC write visible in the receiver's L1 once the write's tag word *(built only by tagw_probe.py)*
- `whisper/kernels/tagw_probe_hammer.cpp` — Probe kernel (tagw_probe.py, condition "hammer"): L1 traffic on a receiver core while it takes the probe's slot *(built only by tagw_probe.py)*
- `whisper/kernels/tiny_mm_compute.cpp` — Probe: out[0, 0:64] = x @ W on one core, x = 1280 values (40 inner tiles) held locally, W resident (40 x 2 tiles). *(built only by tiny_probe.py)*
- `whisper/kernels/xattn4_compute.cpp` — Cross attention for one query row per core, keys and values resident in this core's L1 — four score rows per tile. *(selected by --opt merged=0 xattn_rows=4)*
- `whisper/kernels/xattn4_io.cpp` — Data movement for xattn4_compute.cpp: tile row 0 of the two query tiles goes from the layer core straight into the *(selected by --opt merged=0 xattn_rows=4)*
- `whisper/kernels/xattn_compute.cpp` — Cross attention for one query row per core, keys and values resident in this core's L1. *(selected by --opt merged=0 xattn_rows=1)*
- `whisper/kernels/xattn_io.cpp` — Data movement for the cross-attention program: fetch the query tiles from the layer core that holds them, and *(selected by --opt merged=0 xattn_rows=1)*

## (f) Data files from the submodule `whisper/refdata`

The git submodule `whisper/refdata` is the data repository `blackhole-whisper-data` (CC BY-SA 4.0): the reference token
ids and the vocabulary files made from datasets. docs/SETUP.md (section 5) copies them to the paths below, where the
code reads them; git ignores the copies.

Reference token ids: output of the validated state per clip (file name, text, token ids, timings); what
`tools/validate.sh`, `serve_test.py` and the commands in the README compare against.

- `whisper/cer_debug/g28_dev_en.jsonl`
- `whisper/cer_debug/g28_dev_ja.jsonl`
- `whisper/cer_debug/g28_en.jsonl`
- `whisper/cer_debug/g28_ja.jsonl`
- `whisper/cer_debug/g28_train_en.jsonl`
- `whisper/cer_debug/g28_train_ja.jsonl`
- `whisper/cer_debug/v17_fl.jsonl`
- `whisper/cer_debug/v17_mix.jsonl`
- `whisper/cer_debug/v17_sm.jsonl`

Token counts and vocabulary lists (docs/DATA.md):

- `whisper/vocab/counts_en.npy`
- `whisper/vocab/counts_ja.npy`
- `whisper/vocab/keep_en_100.json`
- `whisper/vocab/keep_ja_100.json`

## Other code

- `tt-metal-dev/build.sh` — Build tt-metal / ttnn from src/ (commit 81a4413) into build/, then refresh py/ (a private copy of the installed
- `tt-metal-dev/env_build.sh` — Select the source build (tt-metal-dev/py = installed ttnn package with the libraries from tt-metal-dev/build) for one

