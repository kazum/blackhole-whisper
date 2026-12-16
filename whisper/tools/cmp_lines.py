"""cmp_lines.py REF NEW [--key K] [--subset N] [--require-escape]     a run against a stored output, line by line.

Default (strict): the same number of lines, line i of NEW names the same clip (file, and lang when present) as line i of
REF, no duplicate clip, no record with an "error" key, at least one line, and the compared field equal on every line.
The field is --key K, default the first of "ids", "tokens", "hyp_ids" that the reference has; it must be present (and
not null) in every line of both files. Exit status 0 only then; 1 on any difference; 2 when a file cannot be read.
One line "CMPL ... '<key>' identical on S" (as before) and one verdict line "CMPL OK" or "CMPL FAIL: <reasons>".
--key sample_ids       the sampling stress run: compare what the sampling pass produced, not the greedy ids.
--require-escape       the forced-loop stress run: every line of NEW must show that the loop escape acted (rewinds > 0
                       or fallback > 0), and rewinds, rewind_at and fallback must equal the reference's.
--subset N             a deliberate part of the reference: NEW must hold exactly its first N lines.
"""
import json, sys

ESCAPE = ("rewinds", "rewind_at", "fallback")


def load(p):
    out = []
    for n, l in enumerate(open(p, encoding="utf-8"), 1):
        if l.strip():
            try:
                out.append(json.loads(l))
            except ValueError:
                raise SystemExit(f"CMPL FAIL: {p}:{n} is not JSON")
    return out


def main():
    a = sys.argv[1:]
    opt, pos = {"--key": None, "--subset": None, "--require-escape": False}, []
    while a:
        x = a.pop(0)
        if x == "--require-escape":
            opt[x] = True
        elif x in ("--key", "--subset") and a:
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
        print(f"CMPL FAIL: cannot read {e.filename}"); return 2
    bad = []
    if opt["--subset"] is not None:
        n = int(opt["--subset"])
        if n < 1 or n > len(ref):
            bad.append(f"--subset {n} but the reference has {len(ref)} lines")
        ref = ref[:n]
    k = opt["--key"] or next((k for k in ("ids", "tokens", "hyp_ids") if ref and k in ref[0]), "ids")
    name = lambda r: (r.get("lang"), r.get("file"))
    for what, rs in (("reference", ref), ("new", new)):
        if not rs:
            bad.append(f"{what} file has no lines")
        miss = sum("file" not in r or r.get(k) is None for r in rs)
        if miss:
            bad.append(f"{what}: {miss} lines without file or {k!r}")
        if len({name(r) for r in rs}) != len(rs):
            bad.append(f"{what}: {len(rs) - len({name(r) for r in rs})} duplicate clips")
        if any("error" in r for r in rs):
            bad.append(f"{what}: {sum('error' in r for r in rs)} error lines")
    if len(new) != len(ref):
        bad.append(f"{len(new)} lines, expected {len(ref)}")
    order = [i for i, (x, y) in enumerate(zip(ref, new)) if name(x) != name(y)]
    if order:
        bad.append(f"{len(order)} lines name another clip than the reference (first line {order[0] + 1})")
    same = sum(x.get(k) == y.get(k) for x, y in zip(ref, new) if name(x) == name(y))
    diff = [i for i, (x, y) in enumerate(zip(ref, new)) if name(x) == name(y) and x.get(k) != y.get(k)]
    if diff:
        bad.append(f"{k!r} differs on {len(diff)} lines (first line {diff[0] + 1})")
    if opt["--require-escape"]:
        none = [i for i, y in enumerate(new) if not ((y.get("rewinds") or 0) > 0 or (y.get("fallback") or 0) > 0)]
        if none:
            bad.append(f"no rewind or fallback on {len(none)} lines (first line {none[0] + 1}): the loop escape did not act")
        esc = [i for i, (x, y) in enumerate(zip(ref, new)) if any(x.get(f) != y.get(f) for f in ESCAPE)]
        if esc:
            bad.append(f"rewinds / rewind_at / fallback differ from the reference on {len(esc)} lines (first line {esc[0] + 1})")
    print(f"CMPL {pos[0].split('/')[-1]} vs {pos[1].split('/')[-1]}: {len(ref)} / {len(new)} lines, '{k}' identical on {same}, "
          f"errors {sum('error' in x for x in ref)} / {sum('error' in x for x in new)}")
    print("CMPL OK" if not bad else "CMPL FAIL: " + "; ".join(bad), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
