#!/bin/bash
# host side: float32 reference jobs one after the other (each its own cjob, < 2.5 h; resumable)
cd "$(dirname "$0")/../.."
TY=$(cat wt/ho/vox_thanks.txt)
bash tools/cjob.sh 9000 "OMP_NUM_THREADS=8 nice -n 19 python3 /work/wt/ho/ref_ids.py en /work/heldout/en_voxpopuli /work/cer_debug/ho_en_voxpopuli_ref.jsonl --only $TY 2>&1 | grep -E 'INFO|DONE|Error|Trace'; bash /work/wt/ho/ref_run.sh ja:edge_ja en:edge_en en:en_voxpopuli ja:ja_reazon"
bash tools/cjob.sh 9000 "bash /work/wt/ho/ref_run.sh ja:ja_cv8 en:en_ls_other en:en_ami ja:ja_jsut"
