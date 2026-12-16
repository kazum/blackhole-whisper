"""cmp_ids.py REF NEW [--subset N] [--lang L] [--key K]     token ids of a run against a reference file (jsonl).

Default (strict): NEW must hold exactly the records of REF - same number, same clips (file, and lang when present) in
the same order, no duplicate, none missing or extra, no record with an "error" key, at least one record - and every
record's ids (--key, default "ids") must equal the reference's. Exit status 0 only then; 1 on any difference; 2 when a
file cannot be read. One line "CMP ... ids identical on S/N clips" (as before) and one verdict line "CMP OK" or
"CMP FAIL: <reasons>".
--subset N: a deliberate part of the reference (for example a run with --limit N): NEW must hold exactly the FIRST N
            records of REF, in order; everything else is checked as above.
--lang L:   only the records of NEW whose "lang" is L are compared (two-language runs); with --subset, N counts those.
"""
import json, sys


def load(p):
    out = []
    for n, l in enumerate(open(p, encoding="utf-8"), 1):
        if l.strip():
            try:
                out.append(json.loads(l))
            except ValueError:
                raise SystemExit(f"CMP FAIL: {p}:{n} is not JSON")
    return out


def main():
    a = sys.argv[1:]
    opt, pos = {"--subset": None, "--lang": None, "--key": "ids"}, []
    while a:
        x = a.pop(0)
        if x in opt and a:
            opt[x] = a.pop(0)
        elif x.startswith("--"):
            print(__doc__); return 2
        else:
            pos.append(x)
    if len(pos) != 2:
        print(__doc__); return 2
    try:
        ref, new = load(pos[0]), load(pos[1])
    except OSError as e:
        print(f"CMP FAIL: cannot read {e.filename}"); return 2
    key, bad = opt["--key"], []
    if opt["--lang"] is not None:
        new = [r for r in new if r.get("lang") == opt["--lang"]]
        ref = [r for r in ref if r.get("lang", opt["--lang"]) == opt["--lang"]]
    if opt["--subset"] is not None:
        n = int(opt["--subset"])
        if n < 1 or n > len(ref):
            bad.append(f"--subset {n} but the reference has {len(ref)} records")
        ref = ref[:n]
    if opt["--lang"] is not None:
        name = lambda r: r.get("file")                    # the reference may be a one-language file without "lang"
    else:
        name = lambda r: f"{r['lang']}/{r.get('file')}" if "lang" in r else r.get("file")
    for what, rs in (("reference", ref), ("new", new)):
        if not rs:
            bad.append(f"{what} file has no records")
        if any("file" not in r or key not in r or r[key] is None for r in rs):
            bad.append(f"{what}: {sum('file' not in r or key not in r or r[key] is None for r in rs)} records without file or {key!r}")
        if len({name(r) for r in rs}) != len(rs):
            bad.append(f"{what}: {len(rs) - len({name(r) for r in rs})} duplicate records")
        if any("error" in r for r in rs):
            bad.append(f"{what}: {sum('error' in r for r in rs)} error records")
    rn, nn = [name(r) for r in ref], [name(r) for r in new]
    if len(new) != len(ref):
        bad.append(f"{len(new)} records, expected {len(ref)}")
    if set(rn) - set(nn):
        bad.append(f"missing {len(set(rn) - set(nn))} (first {sorted(set(rn) - set(nn), key=str)[0]})")
    if set(nn) - set(rn):
        bad.append(f"extra {len(set(nn) - set(rn))} (first {sorted(set(nn) - set(rn), key=str)[0]})")
    if not bad and rn != nn:
        bad.append("records in a different order")
    rd = {name(r): r.get(key) for r in ref}
    same = sum(r.get(key) == rd.get(name(r)) for r in new if name(r) in rd)
    diff = [name(r) for r in new if name(r) in rd and r.get(key) != rd[name(r)]]
    if diff:
        bad.append(f"{key} differ on {len(diff)} (first {diff[0]})")
    tag = f" [{opt['--lang']}]" if opt["--lang"] else ""
    print(f"CMP {pos[0].split('/')[-1]} vs {pos[1].split('/')[-1]}{tag}: ids identical on {same}/{len(ref)} clips")
    print("CMP OK" if not bad else "CMP FAIL: " + "; ".join(bad), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
