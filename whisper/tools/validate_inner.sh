#!/bin/bash
# validate_inner.sh <part> <output dir>     runs inside the container (started by validate.sh through dev_batch.sh)
# The output dir must exist and be empty (validate.sh makes a new one for every part of every run), so no stage can
# read a file left by an earlier run. Every stage counts as passed only if its program exits 0 within its time-out,
# prints its DONE line with the expected number of clips and no ERR line, and the comparison (cmp_ids.py /
# cmp_lines.py / ts_test.py, strict) exits 0. Exit status: 0 = every stage passed, 1 = a stage failed, 2 = usage.
# The last line is "VALIDATE <part> PASS" or "VALIDATE <part> FAIL: <stages>".
cd /tt || exit 2
P=$1; O=$2
S=/work; D=/work/cer_debug; J="--keep /work/vocab/keep_ja_100.json"; E="--keep /work/vocab/keep_en_script.json"
[ -n "$P" ] && [ -n "$O" ] || { echo "usage: validate_inner.sh <part> <new empty output dir>"; exit 2; }
[ -d "$O" ] && [ -z "$(ls -A "$O")" ] || { echo "VALIDATE $P FAIL: output dir $O missing or not empty"; exit 2; }
FAILED=""
fail() { echo "FAIL $*"; FAILED="$FAILED ${1%:}"; }
n_ref() { grep -c . "$1"; }        # records in a reference file
# run <name> <expected clips> <command ...>: output and log in $O, progress lines shown as before
run() {
  local name=$1 n=$2 rc; shift 2
  timeout 900 "$@" 2>&1 | tee "$O/$name.log" | grep --line-buffered -E '^(DONE [0-9]+ clips:|GUARD|ERR)|Error|Traceback|clash|TT_FATAL|TT_THROW' | cut -c1-330
  rc=${PIPESTATUS[0]}
  if [ $rc -ne 0 ]; then fail "$name: exit $rc$([ $rc -eq 124 ] && echo ' (time-out)')"; return 1; fi
  if grep -q '^ERR' "$O/$name.log"; then fail "$name: ERR line"; return 1; fi
  if ! grep -q "^DONE $n clips:" "$O/$name.log"; then fail "$name: no 'DONE $n clips' line"; return 1; fi
  return 0
}
check() { "$@" || fail "$CUR: comparison"; }
stage() { CUR=$1; echo "== $2"; }
case "$P" in
  stress1)
    stage fl "forced loop (rewind and fallback paths)"
    run fl 30 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_fl.jsonl $J --limit 30 --debug-force-loop 11 12 &&
      check python3 /work/tools/cmp_lines.py $D/v17_fl.jsonl $O/val_fl.jsonl --require-escape
    stage sm "sampling (the sampled ids)"
    run sm 30 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_sm.jsonl $J --limit 30 --debug-sample 0.4 &&
      check python3 /work/tools/cmp_lines.py $D/v17_sm.jsonl $O/val_sm.jsonl --key sample_ids
    stage redo_ja "first-token redo on every clip, ja"
    run redo_ja 120 env REDO_ALWAYS=1 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_redo_ja.jsonl $J --limit 120 &&
      check python3 /work/tools/cmp_ids.py $D/g28_ja.jsonl $O/val_redo_ja.jsonl --subset 120
    stage redo_en "first-token redo on every clip, en"
    run redo_en 120 env REDO_ALWAYS=1 python3 $S/sram_whisper.py en /work/fleurs_en $O/val_redo_en.jsonl $E --limit 120 &&
      check python3 /work/tools/cmp_ids.py $D/g28_en.jsonl $O/val_redo_en.jsonl --subset 120;;
  stress2)
    stage mix "two languages, ja first"
    run mix 200 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_mix.jsonl $J --limit 100 --lang2 en --keep2 /work/vocab/keep_en_script.json --clips2 /work/fleurs_en &&
      { check python3 /work/tools/cmp_ids.py $D/g28_ja.jsonl $O/val_mix.jsonl --lang ja --subset 100
        check python3 /work/tools/cmp_ids.py $D/g28_en.jsonl $O/val_mix.jsonl --lang en --subset 100; }
    stage mixe "two languages, en first"
    run mixe 200 python3 $S/sram_whisper.py en /work/fleurs_en $O/val_mixe.jsonl $E --limit 100 --lang2 ja --keep2 /work/vocab/keep_ja_100.json --clips2 /work/fleurs_ja &&
      { check python3 /work/tools/cmp_ids.py $D/g28_en.jsonl $O/val_mixe.jsonl --lang en --subset 100
        check python3 /work/tools/cmp_ids.py $D/g28_ja.jsonl $O/val_mixe.jsonl --lang ja --subset 100; }
    stage mixo "two languages, earlier English list (the v17 reference)"
    run mixo 200 python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_mixo.jsonl $J --limit 100 --lang2 en --keep2 /work/vocab/keep_en_100.json --clips2 /work/fleurs_en &&
      check python3 /work/tools/cmp_lines.py $D/v17_mix.jsonl $O/val_mixo.jsonl;;
  sets)
    stage ja "ja test"
    run ja "$(n_ref $D/g28_ja.jsonl)" python3 $S/sram_whisper.py ja /work/fleurs_ja $O/val_ja.jsonl $J &&
      check python3 /work/tools/cmp_ids.py $D/g28_ja.jsonl $O/val_ja.jsonl
    stage en "en test"
    run en "$(n_ref $D/g28_en.jsonl)" python3 $S/sram_whisper.py en /work/fleurs_en $O/val_en.jsonl $E &&
      check python3 /work/tools/cmp_ids.py $D/g28_en.jsonl $O/val_en.jsonl;;
  ts)
    X="ja=$(n_ref $D/g28_ja.jsonl),en=$(n_ref $D/g28_en.jsonl)"
    t() {   # ts_test.py: its own exit status (TS_TEST PASS / FAIL), all test clips of both languages expected
      local name=$1 rc; shift
      timeout 700 "$@" --expect "$X" 2>&1 | tee "$O/ts_$name.log" | grep --line-buffered -E '^(SUMMARY|BAD|TS_TEST|ERR)|Error|Traceback|TT_FATAL|TT_THROW' | cut -c1-400
      rc=${PIPESTATUS[0]}
      [ $rc -eq 0 ] && grep -q "^TS_TEST $name PASS" "$O/ts_$name.log" || fail "ts_$name: exit $rc$([ $rc -eq 124 ] && echo ' (time-out)')"
    }
    stage ts_shadow "timestamp rules: shadow, all test clips"; t shadow python3 $S/ts_test.py shadow --n 650
    stage ts_ident "timestamp rules: card-driven = host-driven, all test clips"; t ident python3 $S/ts_test.py ident --n 650;;
  six_ja|six_en)
    l=${P#six_}; K=$J; [ $l = en ] && K=$E
    for suf in "" _dev _train; do
      stage "$l$suf" "$l$suf"
      run "$l$suf" "$(n_ref $D/g28${suf}_$l.jsonl)" python3 $S/sram_whisper.py $l /work/fleurs_$l$suf $O/val6${suf}_$l.jsonl $K &&
        check python3 /work/tools/cmp_ids.py $D/g28${suf}_$l.jsonl $O/val6${suf}_$l.jsonl
    done;;
  *) echo "unknown part $P"; exit 2;;
esac
if [ -z "$FAILED" ]; then echo "VALIDATE $P PASS"; exit 0; fi
echo "VALIDATE $P FAIL:$FAILED"; exit 1
