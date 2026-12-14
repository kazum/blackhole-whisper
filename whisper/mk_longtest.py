"""Long test audio from the clips of a public set (FLEURS or a held-out set of wt/ho/), deterministic:

  python3 mk_longtest.py <lang> <clips dir> <out wav> <out json> [--minutes 15] [--seed 1] [--offset 0] [--gain-lo -20]

Concatenates clips of <clips dir> (meta.json order: file, dur_s, ref; the first --offset clips skipped, so that a second
file from the same split uses other clips) with random gaps of 0.2 - 3 s, inserts silences of 20 - 60 s after 4 random
clips, scales each clip by a random gain of --gain-lo .. 0 dB, until the file is about --minutes long.
Writes a float32 16 kHz mono WAV and a JSON list of the clips: {"file", "start", "end", "gain_db", "text"} (times in s).
The random generator is numpy's default_rng(seed + crc32(lang)), so the same call gives the same file.
"""
import argparse, json, os, zlib
import numpy as np
import soundfile as sf

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang"); ap.add_argument("clips"); ap.add_argument("out_wav"); ap.add_argument("out_json")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gain-lo", type=float, default=-20.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed + zlib.crc32(a.lang.encode()))
    meta = json.load(open(os.path.join(a.clips, "meta.json")))[a.offset:]
    target = int(a.minutes * 60 * SR)
    # pick clips in meta order until the speech alone is about 75 % of the target
    picked, tot = [], 0
    for m in meta:
        if tot >= 0.75 * target:
            break
        picked.append(m)
        tot += int(m["dur_s"] * SR)
    long_after = set(rng.choice(np.arange(1, len(picked) - 1), size=4, replace=False).tolist())
    parts, refs, pos = [], [], 0
    for i, m in enumerate(picked):
        x, sr = sf.read(os.path.join(a.clips, m["file"]), dtype="float32")
        assert sr == SR and x.ndim == 1, m["file"]
        g = float(rng.uniform(a.gain_lo, 0.0))
        parts.append((x * np.float32(10 ** (g / 20))).astype(np.float32))
        refs.append(dict(file=m["file"], start=pos / SR, end=(pos + len(x)) / SR, gain_db=round(g, 2), text=m["ref"]))
        pos += len(x)
        gap = rng.uniform(20.0, 60.0) if i in long_after else rng.uniform(0.2, 3.0)
        n = int(gap * SR)
        parts.append(np.zeros(n, np.float32))
        pos += n
    y = np.concatenate(parts)
    sf.write(a.out_wav, y, SR, subtype="FLOAT")
    json.dump(refs, open(a.out_json, "w"), ensure_ascii=False, indent=0)
    print(f"{a.out_wav}: {len(y) / SR:.1f} s, {len(refs)} clips ({tot / SR:.1f} s speech), long silences after clips "
          f"{sorted(long_after)}")


if __name__ == "__main__":
    main()
