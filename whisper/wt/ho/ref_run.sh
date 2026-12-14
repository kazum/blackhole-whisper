#!/bin/bash
# float32 reference over clip sets: ref_run.sh <lang>:<set>[:limit] ...   (resumable)
for s in "$@"; do
  IFS=: read lang set lim <<< "$s"
  OMP_NUM_THREADS=8 nice -n 19 python3 /work/wt/ho/ref_ids.py $lang /work/heldout/$set /work/cer_debug/ho_${set}_ref.jsonl ${lim:+--limit $lim} 2>&1 | grep -E "INFO|DONE|Error|Trace"
done
