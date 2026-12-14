#!/bin/bash
# validate.sh [stress] [sets] [six]      the checks every change of this project had to pass, on this tree (/work)
#   stress (default): forced repetition loop, temperature sampling, first-token redo, two languages in one process
#                     in both orders - token ids against the reference files in cer_debug/ (about 10 minutes)
#   sets   (default): the FLEURS test sets, Japanese and English, ids against g28 (about 5 minutes)
#   six             : all six FLEURS sets (test, validation, train; both languages), ids against g28
# Needs /work/fleurs_ja and /work/fleurs_en (six: also the _dev and _train directories; docs/SETUP.md). Results go to
# whisper/out/. Every batch runs under dev_batch.sh: look for "GUARD card healthy after the job" after each.
# The reference ids were produced on a Blackhole p150b with the tt-metal build named in docs/SETUP.md.
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 0 ] && set -- stress sets
for part in "$@"; do
  case "$part" in
    stress) bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh stress1"
            bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh stress2";;
    sets)   bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh sets";;
    six)    bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh six_ja"
            bash "$HERE/dev_batch.sh" 1500 "bash /work/tools/validate_inner.sh six_en";;
    *) echo "unknown part $part (stress | sets | six)"; exit 1;;
  esac
done
