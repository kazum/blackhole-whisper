# Data, models and what is not in the repository

Audio, datasets and model weights are not shipped here: scripts download them from the publishers (anonymous
access), and they stay under their own licences. The files made from datasets (reference outputs, token counts,
vocabulary lists) are not in this repository either: they come from a separate data repository ("Data files from
the data repository" below). The licence column is what the publisher's page said on 2026-12-14 where a page is named, and is
marked otherwise; check the source before you redistribute anything.

## Model

| | source | licence |
|---|---|---|
| Whisper large-v3-turbo (weights, tokenizer, processor) | `openai/whisper-large-v3-turbo` on the Hugging Face hub, through `transformers.from_pretrained` | MIT (model card tag) |

## Audio

| set | used for | fetched by | licence |
|---|---|---|---|
| FLEURS `en_us`, `ja_jp` (test, validation, train) | all timing and the six-set accuracy runs; reference ids | `whisper/fetch_fleurs.py` (`google/fleurs`, branch `refs/convert/parquet`, not pinned; the script prints the commit it read) | CC BY 4.0 (licence tag of the dataset card, read on 2026-12-16) |
| LibriSpeech test-other | held-out evaluation | `whisper/wt/ho/fetch.py`, `prep_sets.py`; second sample `wt/ev/prep_ls2.py` (via `hf-audio/esb-datasets-test-only-sorted`) | CC BY 4.0 (openslr.org/12) |
| VoxPopuli (English, test) | held-out evaluation, the stock-phrase guard | same | CC0 for the data (VoxPopuli repository), with the European Parliament's legal notice for the raw recordings |
| AMI (test) | held-out evaluation | same | CC BY 4.0 (AMI corpus licence page) |
| Common Voice 8.0 Japanese | held-out evaluation | `wt/ho/fetch.py` (mirror `japanese-asr/ja_asr.common_voice_8_0`) | the mirror states no licence; Mozilla publishes Common Voice under CC0 (not re-checked here) |
| JSUT basic5000 | held-out evaluation | `wt/ho/fetch.py` (mirror `japanese-asr/ja_asr.jsut_basic5000`) | the mirror states no licence; the author's page: text CC BY-SA 4.0 etc., audio for academic / non-commercial research and personal use, **redistribution not permitted** |
| ReazonSpeech (test) | held-out evaluation; also the source of nine early clips used during development (`whisper/clips/`, not in the repository) | `wt/ho/fetch.py` (mirror `japanese-asr/ja_asr.reazonspeech_test`) | the mirror states no licence; the publisher: CDLA-Sharing-1.0, **solely for the purpose of Article 30-4 of the Japanese Copyright Act** (information analysis) |
| edge-case sets `edge_en`, `edge_ja` | robustness checks | `wt/ho/make_edge.py` (cuts, mixes, noise from the held-out sets above) | as the sets they are cut from |

No transcripts and no model output for the held-out sets are in this repository (the last three rows restrict
redistribution).

Each fetch script writes `wav` files and a `meta.json` (file name, reference text) into a directory under
`whisper/`; `whisper/fleurs_*` and `whisper/heldout/` are in `.gitignore`.

Long test recordings for the server are built from these sets by `whisper/mk_longtest.py` (clips concatenated with
gaps, silences and random gains; [SERVER.md](SERVER.md)); they are not shipped and stay under the licences of the
sets they are made from.

## Software and models used by the server's audio preparation

Installed from PyPI into the container's prep environment by `whisper/tools/make_prep_env.sh`
(`tools/requirements-prep.txt`); nothing of it is in this repository. Licences as stated in the installed packages'
metadata and licence files:

| | used for | licence |
|---|---|---|
| faster-whisper 1.2.1 (SYSTRAN) | its copy of the Silero VAD v6 model (`faster_whisper/assets/silero_vad_v6.onnx`) and its VAD functions (`get_speech_timestamps`, the model call); not its transcription | MIT, Copyright (c) 2023 SYSTRAN |
| Silero VAD v6 model (Silero Team), as shipped inside faster-whisper | voice-activity detection | MIT, Copyright (c) 2020-present Silero Team (github.com/snakers4/silero-vad); faster-whisper's `vad.py` says its code is adapted from that repository |
| the split VAD model (`front.onnx`, `rnn.onnx`) | the exact parallel VAD | made from the model above at environment-build time by `whisper/split_model.py` (`onnx.utils.extract_model`); a derivative of the Silero model, generated locally and never redistributed here |
| PyAV 19.0.2 | decoding and resampling of uploads | BSD-3-Clause |
| FFmpeg libraries bundled in the PyAV wheel (libavcodec, libavformat, libswresample, ...) | the codecs and the resampler behind PyAV | the libraries report "LGPL version 3 or later" (`av.library_meta`); the wheel also bundles codec libraries (for example libmp3lame, libopus, libx264) under their own licences |
| onnxruntime 1.31.0 (Microsoft) | running the VAD model | MIT |
| onnx 1.23.2 | splitting the model (environment build only) | Apache-2.0 |
| numpy 2.5.4 | everything numeric in the helper | BSD-3-Clause and others (numpy's metadata) |

The pipeline's own environment (`/opt/venv`, `tools/requirements*.txt`) has transformers (Apache-2.0), whose
`WhisperTimeStampLogitsProcessor` is the reference for the timestamp rules (see `NOTICE`).

## Data files from the data repository

The reference outputs, the token counts and the vocabulary lists made from the counts are made from other people's
datasets. They are in the separate repository `blackhole-whisper-data`, included here as the git submodule
`whisper/refdata` and offered under CC BY-SA 4.0; its README names their sources and their licences. Copy them to
the paths below, where the code reads them, as [SETUP.md](SETUP.md) (section 5) shows; git ignores the copies.

| path after copying | what it contains | made by |
|---|---|---|
| `whisper/cer_debug/g28_*.jsonl` (six FLEURS sets), `v17_fl.jsonl`, `v17_sm.jsonl`, `v17_mix.jsonl` (stress runs of `tools/validate.sh`) | this pipeline's output per FLEURS clip: file name, text, token ids, timings; the references the validation compares against | `sram_whisper.py` |
| `whisper/vocab/counts_en.npy` | one count per token id: the train split of wikitext-103 raw (`Salesforce/wikitext`), tokenised | `vocab_count.py en` |
| `whisper/vocab/counts_ja.npy` | the same for one shard of Japanese Wikipedia 2023-11-01 (`wikimedia/wikipedia`) | `vocab_count.py ja` |
| `whisper/vocab/keep_ja_100.json`, `keep_en_100.json` | token ids kept for one language: tokenizer groups plus the tokens counted at least 100 times | `vocab_plan.py 100` |

The vocabulary files can be made again in the container (network access to huggingface.co):
`python3 /work/vocab_count.py en`, `python3 /work/vocab_count.py ja`, then `python3 /work/vocab_plan.py 100`, which
writes the two `_100` lists (and `keep_ja_en_100.json`, which nothing uses). Lists for other thresholds
(`vocab_plan.py <N>`) are not shipped. The reference outputs are what `sram_whisper.py` writes for the FLEURS sets
(README, quick start).

## Files made from the tokenizer alone

| file | made from | by |
|---|---|---|
| `whisper/vocab_groups.json` | the Whisper tokenizer | `vocab_prune.py` |
| `whisper/vocab/keep_en_script.json`, `keep_en_script_nots.json`, `keep_en_full.json` | tokenizer groups only | `wt/ev/keep_rule.py` |

They are made from the tokenizer of [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
(MIT according to the model card) and hold token ids only, no token text.

Everything in this repository is under its Apache-2.0 licence (`NOTICE` names the parts derived from other
projects); the data files are a separate repository under CC BY-SA 4.0.

## What the code mentions and the repository does not contain

State names `vNN` in comments, file names and result labels are validated states of the pipeline during development;
the repository holds the last of them (README, "Results at a glance"). The earlier states, the author's lab notebook
and run logs are not in the repository. The pipeline, the server, the quick start and `tools/validate.sh` do not need
them; some evaluation and analysis scripts read result files that are not in the repository and run only after those
are produced again (the rows below), and the last line of `whisper/wt/ho/ana_all.sh` reads `whisper/clips/`, which
is not in the repository.

| | why | how to get it |
|---|---|---|
| `whisper/fleurs_*`, `whisper/heldout/` | audio | the fetch scripts above |
| `whisper/layer_ref/*.pt`, `cer_debug/*.pt` | reference activations and tensor dumps (up to 8 GB) | `whisper/layer_ref.py` writes the reference for one clip; the single-program tests (`dl_test.py` ...) take it as their first argument |
| result files labelled `v100d` / `v100b1` (`ho_<set>_v100d.jsonl`, ...) | output of the author's GPU service (faster-whisper on a V100), the comparison point of the evaluation scripts | any OpenAI-compatible endpoint can be measured the same way |
| result files of earlier states named by evaluation scripts (`ho_<set>_<state>.jsonl`, ...) | outputs of single runs during development | run `sram_whisper.py` on the set again (for example through `wt/ho/mkbatch.sh`) |
| `whisper/clips/` (read by the last line of `wt/ho/ana_all.sh`) | nine early ReazonSpeech clips used during development | not distributed; leave that line out |
| `Ordering.md`, `Counters.md` (named in kernel comments) | the NoC pages of Tenstorrent's public ISA documentation | https://github.com/tenstorrent/tt-isa-documentation |
| `tt-metal-dev/src`, `build`, `py*` | tt-metal source and build trees | `tt-metal-dev/README.md` |
