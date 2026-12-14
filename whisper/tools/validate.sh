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
# Needs /work/fleurs_ja and /work/fleurs_en (six: also the _dev and _train directories; docs/SETUP.md). Results go to
# whisper/out/. Every batch runs under dev_batch.sh: look for "GUARD card healthy after the job" after each.
# The reference ids were produced on a Blackhole p150b with the tt-metal build named in docs/SETUP.md.
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/../out"      # on the host, before the container (root) would create it: serve.sh writes its log there
[ $# -eq 0 ] && set -- stress sets ts
for part in "$@"; do
  case "$part" in
    stress) bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh stress1"
            bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh stress2";;
    sets)   bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh sets";;
    ts)     bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh ts";;
    six)    bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh six_ja"
            bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh six_en";;
    *) echo "unknown part $part (stress | sets | ts | six)"; exit 1;;
  esac
done
