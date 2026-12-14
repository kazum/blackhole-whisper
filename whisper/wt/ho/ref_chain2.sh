#!/bin/bash
cd "$(dirname "$0")/../.."
while docker exec "${TT_CONTAINER:-ttw}" pgrep -f "ref_ids.py ja /work/heldout/ja_cv8" >/dev/null; do sleep 20; done
bash tools/cjob.sh 9000 "bash /work/wt/ho/ref_run.sh en:en_ls_other:300 en:en_ami:300 ja:ja_jsut:300"
