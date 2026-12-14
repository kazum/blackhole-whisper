#!/bin/bash
# held-out analyses for keep_en_script (EV_MAIN=es) and keep_en_100 on the fresh LibriSpeech sample (EV_MAIN=k100)
for n in en_ls_other en_voxpopuli en_ami en_ls_other2 edge_en; do
  echo "######## $n: keep_en_script (labelled v24 below) vs k100 / ref"
  EV_MAIN=es EV_KEEP=/work/vocab/keep_en_script.json python3 /work/wt/ev/ana.py en /work/heldout/$n $n 2>&1 | grep -v -i "warn\|clean_up"
done
echo "######## en_ls_other2: keep_en_100 (labelled v24 below) vs ref"
EV_MAIN=k100 EV_KEEP=/work/vocab/keep_en_100.json python3 /work/wt/ev/ana.py en /work/heldout/en_ls_other2 en_ls_other2 2>&1 | grep -v -i "warn\|clean_up"
