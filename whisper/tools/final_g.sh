#!/bin/bash
# encoder variant $1 (file tag $2, sources $3) against the six-set run $4 (same ids expected); stress; timing against
# fast8f in the same session (compared with f_<lang>.jsonl of an earlier fast8f run)
ENC=$1; G=$2; SRC=$3; REF=$4
W="python3 $SRC/sram_whisper.py"; K=/work/vocab; D=/work/cer_debug
f() { grep -E '^(DONE|ERR)|Error|Traceback|clash|TT_FATAL|TT_THROW' | cut -c1-330; }
for lang in ja en; do
  echo "== $lang $ENC"; timeout 900 $W $lang /work/fleurs_$lang $D/${G}_$lang.jsonl --keep $K/keep_${lang}_100.json --enc $ENC 2>&1 | f
  python3 /work/tools/cmp_ids.py $D/${REF}_$lang.jsonl $D/${G}_$lang.jsonl
done
echo "== ja forced loop"; timeout 900 $W ja /work/fleurs_ja $D/${G}_fl.jsonl --keep $K/keep_ja_100.json --limit 30 --debug-force-loop 11 12 --enc $ENC 2>&1 | f
echo "== ja sampled";     timeout 900 $W ja /work/fleurs_ja $D/${G}_sm.jsonl --keep $K/keep_ja_100.json --limit 30 --debug-sample 0.4 --enc $ENC 2>&1 | f
echo "== mix";            timeout 1200 $W ja /work/fleurs_ja $D/${G}_mix.jsonl --keep $K/keep_ja_100.json --limit 100 --lang2 en --keep2 $K/keep_en_100.json --clips2 /work/fleurs_en --enc $ENC 2>&1 | f
echo "== fast8f again, same session (timing reference)"
for lang in ja en; do
  timeout 900 $W $lang /work/fleurs_$lang $D/f2_$lang.jsonl --keep $K/keep_${lang}_100.json --enc fast8f 2>&1 | f
  python3 /work/tools/cmp_ids.py $D/f_$lang.jsonl $D/f2_$lang.jsonl
done
python3 - $G <<'PY'
import json, statistics as st, sys
D = "/work/cer_debug/"
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for lang in ("ja", "en"):
    for tag in ("f2", sys.argv[1]):
        rows = [json.loads(l) for l in open(f"{D}{tag}_{lang}.jsonl")]
        g = lambda r, k: r[k] if k in r else r["m"][k]
        med = lambda k: st.median(g(r, k) for r in rows)
        w = [g(r, "wall_ms") for r in rows]
        tok = sum(g(r, "tokens") for r in rows); loop = sum(g(r, "loop_ms") for r in rows)
        print(f"AB {lang} {tag}: wall p50 {st.median(w):.2f} mean {st.mean(w):.2f} p95 {q(w, 0.95):.2f} p99 {q(w, 0.99):.2f} max {max(w):.1f} | feat {med('feat_ms'):.2f} enc {med('enc_ms'):.2f} "
              f"reload {med('reload_ms'):.2f} prefix {med('prefix_ms'):.2f} loop {med('loop_ms'):.2f} | {loop / tok * 1000:.1f} us/token over {tok} tokens")
PY
