#!/bin/bash
# keep_en_script vs keep_en_100 on all clips of each held-out set (no float32 reference needed)
for n in en_ls_other en_voxpopuli en_ami en_ls_other2; do
  echo "######## $n all clips: keep_en_script (v24 label) vs k100"
  EV_NOREF=1 EV_MAIN=es python3 /work/wt/ev/ana.py en /work/heldout/$n $n 2>&1 | grep -E "^(==|ERR|PAIR)"
done
