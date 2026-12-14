"""Host only: packed sizes (LOAD segments) of the kernels a run used, from generated/inspector/kernels.yaml.
  python3 elfsz.py [yaml] [source-substring]"""
import re, subprocess, sys, os, glob
y = sys.argv[1] if len(sys.argv) > 1 else "/tt/generated/inspector/kernels.yaml"
sub = sys.argv[2] if len(sys.argv) > 2 else "/work/kernels/"
txt = open(y).read()
seen = set()
for m in re.finditer(r"name: (\S+)\n\s+path: (\S+)\n\s+source: (\S+)\n\s+program_id: (\d+)", txt):
    name, path, src, pid = m.groups()
    if sub not in src or path in seen:
        continue
    seen.add(path)
    tot = []
    for e in sorted(glob.glob(path + "*/*.xip.elf")):
        out = subprocess.run(["readelf", "-lW", e], capture_output=True, text=True).stdout
        s = sum(int(l.split()[4], 16) for l in out.splitlines() if l.strip().startswith("LOAD"))
        tot.append((os.path.basename(e).split(".")[0], s))
    print(f"ELF prog {pid} {name} {path.rstrip('/').split('/')[-1]} " + " ".join(f"{a}={b}" for a, b in tot) + f" sum={sum(b for _, b in tot)}")
