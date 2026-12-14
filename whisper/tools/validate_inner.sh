#!/bin/bash
# validate_inner.sh <part>     runs inside the container (started by validate.sh through dev_batch.sh)
cd /tt
S=/work; D=/work/cer_debug; O=/work/out; J="--keep /work/vocab/keep_ja_100.json"; E="--keep /work/vocab/keep_en_script.json"
mkdir -p $O
r() { timeout 900 "$@" 2>&1 | grep --line-buffered -E '^(DONE [0-9]+ clips:|GUARD|ERR)|Error|Traceback|clash|TT_FATAL|TT_THROW' | cut -c1-330; }
ids() { python3 /work/tools/cmp_ids.py "$1" "$2"; }
mixchk() { python3 - "$1" <<'PY'
import json, sys
D = '/work/cer_debug/'
ref = {l: {x['file']: x['ids'] for x in map(json.loads, open(D + f'g28_{l}.jsonl'))} for l in ('ja', 'en')}
r = [json.loads(l) for l in open(sys.argv[1])]
for l in ('ja', 'en'):
    x = [y for y in r if y['lang'] == l]
    print('CMP', sys.argv[1].split('/')[-1], l, len(x), 'clips, ids identical to g28 on', sum(y['ids'] == ref[l][y['file']] for y in x))
PY
}
case "$1" in
  stress1)
    echo "== forced loop (rewind and fallback paths)"; r python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_fl.jsonl $J --limit 30 --debug-force-loop 11 12; python3 /work/tools/cmp_lines.py $D/v17_fl.jsonl $O/val_fl.jsonl
    echo "== sampling"; r python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_sm.jsonl $J --limit 30 --debug-sample 0.4; python3 /work/tools/cmp_lines.py $D/v17_sm.jsonl $O/val_sm.jsonl
    echo "== first-token redo on every clip, ja"; r env REDO_ALWAYS=1 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_redo_ja.jsonl $J --limit 120; ids $D/g28_ja.jsonl $O/val_redo_ja.jsonl
    echo "== first-token redo on every clip, en"; r env REDO_ALWAYS=1 python3 $S/sram_whisper.py en /work/fleurs_en $O/val_redo_en.jsonl $E --limit 120; ids $D/g28_en.jsonl $O/val_redo_en.jsonl;;
  stress2)
    echo "== two languages, ja first"; r python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_mix.jsonl $J --limit 100 --lang2 en --keep2 /work/vocab/keep_en_script.json --clips2 /work/fleurs_en; mixchk $O/val_mix.jsonl
    echo "== two languages, en first"; r python3 $S/sram_whisper.py en /work/fleurs_en $O/val_mixe.jsonl $E --limit 100 --lang2 ja --keep2 /work/vocab/keep_ja_100.json --clips2 /work/fleurs_ja; mixchk $O/val_mixe.jsonl
    echo "== two languages, earlier English list (the v17 reference)"; r python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_mixo.jsonl $J --limit 100 --lang2 en --keep2 /work/vocab/keep_en_100.json --clips2 /work/fleurs_en; python3 /work/tools/cmp_lines.py $D/v17_mix.jsonl $O/val_mixo.jsonl;;
  sets)
    echo "== ja test"; r python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_ja.jsonl $J; ids $D/g28_ja.jsonl $O/val_ja.jsonl
    echo "== en test"; r python3 $S/sram_whisper.py en /work/fleurs_en $O/val_en.jsonl $E; ids $D/g28_en.jsonl $O/val_en.jsonl;;
  ts)
    t() { timeout 700 "$@" 2>&1 | grep --line-buffered -E '^(SUMMARY|BAD|TS_TEST|ERR)|Error|Traceback|TT_FATAL|TT_THROW' | cut -c1-400; }
    echo "== timestamp rules: shadow, all test clips"; t python3 $S/ts_test.py shadow --n 650
    echo "== timestamp rules: card-driven = host-driven, all test clips"; t python3 $S/ts_test.py ident --n 650;;
  six_ja|six_en)
    l=${1#six_}; K=$J; [ $l = en ] && K=$E
    for suf in "" _dev _train; do
      echo "== $l$suf"; r python3 $S/sram_whisper.py $l /work/fleurs_$l$suf $O/val6${suf}_$l.jsonl $K; ids $D/g28${suf}_$l.jsonl $O/val6${suf}_$l.jsonl
    done;;
  *) echo "unknown part $1"; exit 1;;
esac
echo "VALIDATE $1 END"
