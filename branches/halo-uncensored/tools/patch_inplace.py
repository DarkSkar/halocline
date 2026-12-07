#!/usr/bin/env python3
"""Apply huihui-ai's Qwen3.8-Flash-Next abliteration patch to Unsloth GGUF shards in place.

huihui-ai ships the abliterated tensors as an XOR-scrambled GGUF ("patch-all") with a key file, and a script that
rewrites every shard through gguf-py's GGUFWriter. This tool applies the same transform without rewriting anything else:
copy each shard, then overwrite only the target tensors' bytes at their stored offsets. Every target must have a patch
tensor named `<name>_<ggml type>` with the same type and shape, or the tool stops before writing anything, so the
header, every other tensor and the file layout stay identical to the source. All layers are patched (huihui's
--start-layer/--end-layer have no equivalent here).

Targets (huihui's --ablate-experts 2): blk.N.ssm_out.weight, blk.N.attn_output.weight, blk.N.ffn_down_shexp.weight.

  patch_inplace.py --src DIR --patch PATCH.gguf --key PATCH.gguf.key --out DIR [--dry-run]

Writes DIR/<shard> for every *.gguf in --src and DIR/patch-manifest.json (per tensor: shard, offset, bytes, type,
sha256 before and after).
"""
import argparse, hashlib, json, re, shutil, struct, sys
from pathlib import Path

TARGET = re.compile(r"blk\.(\d+)\.(ssm_out|attn_output|ffn_down_shexp)\.weight$")
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit("truncated GGUF header")
        return b

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def s(self): return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)]
        fmt = SCALAR[t]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]


def header(path):
    """Return (kv, {name: (type, dims, absolute_offset, slot_bytes)}, data_start, file_size).

    slot_bytes runs to the next tensor's offset (or the end of the file), so it includes alignment padding."""
    with open(path, "rb") as f:
        r = Reader(f)
        if r.take(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF")
        r.u32()
        nt, nk = r.u64(), r.u64()
        kv = {}
        for _ in range(nk):
            k = r.s()
            kv[k] = r.value(r.u32())
        infos = []
        for _ in range(nt):
            name = r.s()
            dims = [r.u64() for _ in range(r.u32())]
            infos.append((name, r.u32(), dims, r.u64()))
        al = kv.get("general.alignment", 32)
        start = (f.tell() + al - 1) // al * al
    size = Path(path).stat().st_size
    ordered = sorted(infos, key=lambda x: x[3])
    tensors = {}
    for i, (name, typ, dims, off) in enumerate(ordered):
        end = ordered[i + 1][3] if i + 1 < len(ordered) else size - start
        tensors[name] = (typ, dims, start + off, end - off)
    return kv, tensors, start, size


def _xor_np(buf, key):
    import numpy as np
    u8 = np.frombuffer(bytes(buf), dtype=np.uint8).copy()
    key_u8 = np.frombuffer(key, dtype=np.uint8)
    n, k = u8.size, key_u8.size
    m, r = divmod(n, k)
    if m:
        u8[: m * k].reshape(m, k)[:] ^= key_u8
    if r:
        u8[m * k:] ^= key_u8[:r]
    return u8.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    key = Path(a.key).read_text(encoding="utf-8").strip().encode("utf-8")
    _, ptens, _, _ = header(a.patch)
    shards = sorted(Path(a.src).glob("*.gguf"))
    if not shards:
        raise SystemExit(f"no .gguf in {a.src}")
    out = Path(a.out)
    plan, missing = [], []
    for sh in shards:
        _, tens, _, _ = header(sh)
        for name, (typ, dims, off, slot) in tens.items():
            if not TARGET.search(name):
                continue
            pname = f"{name}_{typ}"
            if pname not in ptens:
                missing.append(pname)
                continue
            ptyp, pdims, poff, pslot = ptens[pname]
            if ptyp != typ or pdims != dims:
                raise SystemExit(f"{pname}: patch type/shape {ptyp}/{pdims} != source {typ}/{dims}")
            n = tensor_bytes(typ, dims, type_sizes())
            if n > slot or n > pslot:
                raise SystemExit(f"{name}: {n} bytes do not fit its slot ({slot} in the source, {pslot} in the patch)")
            plan.append((sh.name, name, typ, dims, off, poff))
    if missing:
        raise SystemExit(f"{len(missing)} targets have no same-type patch tensor, e.g. {missing[:3]}")
    print(f"{len(plan)} tensors to patch across {len(shards)} shards")
    if a.dry_run:
        return

    # Byte length from the ggml block table, checked above against both slots.
    sizes = type_sizes()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": Path(a.src).name, "patch": Path(a.patch).name,
                "key_sha256": hashlib.sha256(key).hexdigest(), "tensors": []}
    for sh in shards:
        dst = out / sh.name
        print(f"copy {sh.name}", flush=True)
        shutil.copyfile(sh, dst)
    with open(a.patch, "rb") as pf:
        for shard, name, typ, dims, off, poff in plan:
            n = tensor_bytes(typ, dims, sizes)
            pf.seek(poff)
            new = _xor_np(pf.read(n), key)
            with open(out / shard, "r+b") as f:
                f.seek(off)
                old = f.read(n)
                f.seek(off)
                f.write(new)
            manifest["tensors"].append({"shard": shard, "name": name, "type": typ, "offset": off, "bytes": n,
                                        "sha256_before": hashlib.sha256(old).hexdigest(),
                                        "sha256_after": hashlib.sha256(new).hexdigest()})
    (out / "patch-manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"patched {len(plan)} tensors -> {out}")


def type_sizes():
    """ggml type -> (block elements, block bytes) for the types the targets use."""
    return {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}


def tensor_bytes(typ, dims, sizes):
    if typ not in sizes:
        raise SystemExit(f"type {typ} not in the size table")
    be, bb = sizes[typ]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % be:
        raise SystemExit(f"row of {dims[0]} not a multiple of block {be}")
    return n // be * bb


if __name__ == "__main__":
    sys.exit(main())
