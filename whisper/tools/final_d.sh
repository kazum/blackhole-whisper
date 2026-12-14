#!/bin/bash
# decoder change: sources $2 (file tag $1) against the six-set run $4 (same ids expected); stress; timing against the
# sources $3 (file tag r) in the same session. Encoder variant: the default of both.
G=$1; SRC=$2; OLD=$3; REF=$4
K=/work/vocab; D=/work/cer_debug
# keep lists (see val6_env.sh): English default keep_en_script (reference prefix g28) since 2026-12-14
KJ=$K/${KEEP_JA:-keep_ja_100}.json; KE=$K/${KEEP_EN:-keep_en_script}.json
kf() { [ "$1" = en ] && echo $KE || echo $KJ; }
f() { grep -E '^(DONE|ERR)|Error|Traceback|clash|TT_FATAL|TT_THROW' | cut -c1-330; }
for lang in ja en; do
  echo "== $lang new"; timeout 900 python3 $SRC/sram_whisper.py $lang /work/fleurs_$lang $D/${G}_$lang.jsonl --keep $(kf $lang) 2>&1 | f
  python3 /work/tools/cmp_ids.py $D/${REF}_$lang.jsonl $D/${G}_$lang.jsonl
done
W="python3 $SRC/sram_whisper.py"
echo "== ja forced loop"; timeout 900 $W ja /work/fleurs_ja $D/${G}_fl.jsonl --keep $KJ --limit 30 --debug-force-loop 11 12 2>&1 | f
echo "== ja sampled";     timeout 900 $W ja /work/fleurs_ja $D/${G}_sm.jsonl --keep $KJ --limit 30 --debug-sample 0.4 2>&1 | f
echo "== mix";            timeout 1200 $W ja /work/fleurs_ja $D/${G}_mix.jsonl --keep $KJ --limit 100 --lang2 en --keep2 $KE --clips2 /work/fleurs_en 2>&1 | f
echo "== old sources again, same session (timing reference)"
for lang in ja en; do
  timeout 900 python3 $OLD/sram_whisper.py $lang /work/fleurs_$lang $D/r_$lang.jsonl --keep $(kf $lang) 2>&1 | f
  python3 /work/tools/cmp_ids.py $D/${REF}_$lang.jsonl $D/r_$lang.jsonl
done
echo "== new once more (repeatability)"
for lang in ja en; do
  timeout 900 python3 $SRC/sram_whisper.py $lang /work/fleurs_$lang $D/${G}b_$lang.jsonl --keep $(kf $lang) 2>&1 | f
  python3 /work/tools/cmp_ids.py $D/${REF}_$lang.jsonl $D/${G}b_$lang.jsonl
done
python3 - $G <<'PY'
import json, statistics as st, sys
D = "/work/cer_debug/"
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for lang in ("ja", "en"):
    for tag in ("r", sys.argv[1], sys.argv[1] + "b"):
        rows = [json.loads(l) for l in open(f"{D}{tag}_{lang}.jsonl")]
        g = lambda r, k: r[k] if k in r else r["m"][k]
        med = lambda k: st.median(g(r, k) for r in rows)
        w = [g(r, "wall_ms") for r in rows]
        tok = sum(g(r, "tokens") for r in rows); loop = sum(g(r, "loop_ms") for r in rows)
        print(f"AB {lang} {tag}: wall p50 {st.median(w):.2f} mean {st.mean(w):.2f} p95 {q(w, 0.95):.2f} p99 {q(w, 0.99):.2f} max {max(w):.1f} | "
              f"feat {med('feat_ms'):.2f} enc {med('enc_ms'):.2f} loop {med('loop_ms'):.2f} ms | {loop / tok * 1e3:.1f} us/token ({tok} tokens) | "
              f"features to first token {st.median(sum(g(r, k) for k in ('enc_ms', 'kv_ms', 'reload_ms', 'prefix_ms')) for r in rows):.3f}")
PY
