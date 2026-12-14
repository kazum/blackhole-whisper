#!/bin/bash
# host side: timestamp-mode float32 runs, one cjob per set (each well under 2.5 h; resumable)
cd "$(dirname "$0")/../.."
W="nice -n 19 python3 /work/wt/ho/ts_ids.py"
bash tools/cjob.sh 9000 "$W en /work/heldout/en_voxpopuli /work/cer_debug/ho_en_voxpopuli_ts.jsonl --diag /work/cer_debug/ho_en_voxpopuli_ref.jsonl 2>&1 | grep -E 'INFO|DONE|Error|Trace'"
bash tools/cjob.sh 9000 "$W ja /work/heldout/ja_cv8 /work/cer_debug/ho_ja_cv8_ts.jsonl 2>&1 | grep -E 'INFO|DONE|Error|Trace'"
bash tools/cjob.sh 9000 "$W en /work/heldout/en_ls_other /work/cer_debug/ho_en_ls_other_ts.jsonl --limit 300 2>&1 | grep -E 'INFO|DONE|Error|Trace'"
bash tools/cjob.sh 9000 "$W ja /work/heldout/ja_reazon /work/cer_debug/ho_ja_reazon_ts.jsonl --limit 300 2>&1 | grep -E 'INFO|DONE|Error|Trace'"
bash tools/cjob.sh 9000 "$W en /work/heldout/en_ami /work/cer_debug/ho_en_ami_ts.jsonl --limit 300 2>&1 | grep -E 'INFO|DONE|Error|Trace'"
