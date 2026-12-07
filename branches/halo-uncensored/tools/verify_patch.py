#!/usr/bin/env python3
"""Check a patch_inplace.py output against its source: every differing byte must lie inside a patched tensor.

  verify_patch.py --src DIR --out DIR

Reads patch-manifest.json from --out, compares each shard with its source in 64 MiB chunks, and reports the bytes that
differ inside and outside the patched ranges. Exit 1 if any byte outside them differs, a size differs, or a patched
tensor's sha256 does not match the manifest.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

CHUNK = 64 << 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    man = json.loads((out / "patch-manifest.json").read_text())
    ranges = {}
    for t in man["tensors"]:
        ranges.setdefault(t["shard"], []).append((t["offset"], t["offset"] + t["bytes"], t))
    bad = 0
    for src in sorted(Path(a.src).glob("*.gguf")):
        dst = out / src.name
        if src.stat().st_size != dst.stat().st_size:
            print(f"{src.name}: size differs"); bad += 1; continue
        rs = sorted(ranges.get(src.name, []), key=lambda r: r[0])
        inside = outside = 0
        with open(src, "rb") as fs, open(dst, "rb") as fd:
            pos = 0
            while True:
                bs, bd = fs.read(CHUNK), fd.read(CHUNK)
                if not bs:
                    break
                diff = np.nonzero(np.frombuffer(bs, np.uint8) != np.frombuffer(bd, np.uint8))[0]
                if diff.size:
                    absd = diff + pos
                    mask = np.zeros(absd.size, bool)
                    for lo, hi, _ in rs:
                        if hi <= pos or lo >= pos + len(bs):
                            continue
                        mask |= (absd >= lo) & (absd < hi)
                    inside += int(mask.sum()); outside += int((~mask).sum())
                pos += len(bs)
            for lo, hi, t in rs:
                fd.seek(lo)
                if hashlib.sha256(fd.read(hi - lo)).hexdigest() != t["sha256_after"]:
                    print(f"{src.name} {t['name']}: sha256 differs from manifest"); bad += 1
        print(f"{src.name}: {len(rs)} patched tensors, {inside:,} bytes differ inside them, {outside:,} outside")
        bad += outside > 0
    print("OK" if not bad else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
