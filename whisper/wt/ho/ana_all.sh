#!/bin/bash
# all held-out analyses -> stdout (container)
for s in ja:ja_jsut ja:ja_cv8 ja:ja_reazon en:en_ls_other en:en_voxpopuli en:en_ami; do
  IFS=: read l n <<< "$s"
  python3 /work/wt/ho/ana.py $l /work/heldout/$n $n 2>&1 | grep -v -i "warn\|clean_up"
done
python3 /work/wt/ho/ana.py ja /work/clips ja_clips9 2>&1 | grep -v -i "warn\|clean_up"
