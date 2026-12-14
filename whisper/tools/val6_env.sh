#!/bin/bash
# accuracy runs on the six FLEURS sets (test / validation / train, ja and en) with environment settings for the run;
# one device lock per set, so that short device jobs can run in between. Ids are compared with the reference prefix.
# usage: val6_env.sh <file prefix> "<VAR=value ...>" <source dir in the container> [reference prefix]
P=$1; ENVS=$2; SRC=$3; REF=${4:-g28}
T=$(cd "$(dirname "$0")/../.." && pwd)/ttrun
W="python3 $SRC/sram_whisper.py"; K=/work/vocab; D=/work/cer_debug
# keep lists: KEEP_JA / KEEP_EN (file names without .json in /work/vocab). Since 2026-12-14 the English list is the one
# without a frequency threshold (keep_en_script, reference prefix g28); KEEP_EN=keep_en_100: the list before.
KEEP_ja=${KEEP_JA:-keep_ja_100}; KEEP_en=${KEEP_EN:-keep_en_script}
for lang in ja en; do
  kv=KEEP_$lang; KF=$K/${!kv}.json
  for suf in "" _dev _train; do
    echo "== $lang$suf"
    $T "$ENVS timeout 3000 $W $lang /work/fleurs_$lang$suf $D/${P}${suf}_$lang.jsonl --keep $KF 2>&1 | grep -E '^(DONE|ERR)|Error|Traceback|clash|TT_FATAL|TT_THROW' | cut -c1-330; python3 /work/tools/cmp_ids.py $D/${REF}${suf}_$lang.jsonl $D/${P}${suf}_$lang.jsonl"
  done
done
