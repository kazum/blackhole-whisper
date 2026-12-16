#!/bin/bash
# validate.sh [stress] [sets] [ts] [six]  the checks every change of this project had to pass, on this tree (/work)
#   stress (default): forced repetition loop, temperature sampling, first-token redo, two languages in one process
#                     in both orders - token ids against the reference files in cer_debug/ (about 10 minutes)
#   sets   (default): the FLEURS test sets, Japanese and English, ids against g28 (about 5 minutes)
#   ts     (default): the timestamp rules on the card (ts_test.py, docs/TIMESTAMP_RULES.md): shadow (the card's
#                     choice, flags and state at every token against the host's rule and the bit-true model) and
#                     identity (card-driven = host-driven ids and stop), all FLEURS test clips of both languages (about
#                     10 minutes)
#   six             : all six FLEURS sets (test, validation, train; both languages), ids against g28
# Needs /work/fleurs_ja and /work/fleurs_en (six: also the _dev and _train directories; docs/SETUP.md). Every run
# writes into a new directory whisper/out/validate/<date>-<time>-<pid>/<part>/ (outputs and logs of each stage); no
# stage reads a file of an earlier run. Every batch runs under dev_batch.sh, which fails on a non-zero exit, a
# time-out or a card that is unhealthy after the job.
# Exit status: 0 only if every part passed; otherwise 1 (the parts after a failed one still run). The last line is
# "VALIDATE PASS ..." or "VALIDATE FAIL: <parts>".
# The reference ids were produced on a Blackhole p150b with the tt-metal build named in docs/SETUP.md.
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/../out/validate" || exit 1    # on the host, before the container (root) would create it: serve.sh writes its log there
RUN=$(date +%Y%m%d-%H%M%S)-$$
mkdir "$HERE/../out/validate/$RUN" || { echo "VALIDATE FAIL: cannot make a new output directory"; exit 1; }
[ $# -eq 0 ] && set -- stress sets ts
for part in "$@"; do
  case "$part" in
    stress) inner="stress1 stress2";;
    sets|ts) inner=$part;;
    six) inner="six_ja six_en";;
    *) echo "unknown part $part (stress | sets | ts | six)"; exit 2;;
  esac
done
FAILED=""
for part in "$@"; do
  case "$part" in stress) inner="stress1 stress2";; six) inner="six_ja six_en";; *) inner=$part;; esac
  for p in $inner; do
    mkdir "$HERE/../out/validate/$RUN/$p" || { FAILED="$FAILED $p"; continue; }
    bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh $p /work/out/validate/$RUN/$p" || FAILED="$FAILED $p"
  done
done
if [ -z "$FAILED" ]; then echo "VALIDATE PASS ($*; outputs in whisper/out/validate/$RUN)"; exit 0; fi
echo "VALIDATE FAIL:$FAILED (outputs in whisper/out/validate/$RUN)"; exit 1
