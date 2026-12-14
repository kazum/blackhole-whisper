import json, sys, statistics as st
for f in sys.argv[1:]:
    r = [json.loads(l) for l in open(f)]
    ks = [k for k in ('feat_ms', 'enc_ms', 'reload_ms', 'prefix_ms', 'loop_ms', 'wall_ms', 'total_ms') if k in r[0]]
    print(f.split('/')[-1].ljust(22), len(r), ' '.join(f'{k[:-3]} {st.median(x[k] for x in r):.3f}' for k in ks))
