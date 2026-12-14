#!/bin/bash
echo "######## en_ls_other2: keep_en_script (v24 label) vs k100 / ref"
EV_MAIN=es EV_KEEP=/work/vocab/keep_en_script.json python3 /work/wt/ev/ana.py en /work/heldout/en_ls_other2 en_ls_other2 2>&1 | grep -v -i "warn\|clean_up" | grep -v "DIFF\|^  "
echo "######## en_ls_other2: keep_en_100 (v24 label) vs ref"
EV_MAIN=k100 EV_KEEP=/work/vocab/keep_en_100.json python3 /work/wt/ev/ana.py en /work/heldout/en_ls_other2 en_ls_other2 2>&1 | grep -v -i "warn\|clean_up"
python3 /work/wt/ev/refscan.py 2>&1 | grep -A3 "ho_en_ls_other2_ref"
