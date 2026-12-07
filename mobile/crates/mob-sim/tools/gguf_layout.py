#!/usr/bin/env python3
"""Read a GGUF header (works on a partially downloaded file as long as the header is present)
and print/emit per-tensor qtype, shape and byte size. Stdlib only. Run with python -I.

usage: python -I gguf_layout.py FILE [--json out.json] [--total-size BYTES]
Byte sizes come from the ggml block table and are cross-checked against offset deltas."""
import struct, sys, json

# ggml type id -> (name, block_elems, block_bytes)
T = {0:("F32",1,4),1:("F16",1,2),2:("Q4_0",32,18),3:("Q4_1",32,20),6:("Q5_0",32,22),7:("Q5_1",32,24),
     8:("Q8_0",32,34),9:("Q8_1",32,36),10:("Q2_K",256,84),11:("Q3_K",256,110),12:("Q4_K",256,144),
     13:("Q5_K",256,176),14:("Q6_K",256,210),15:("Q8_K",256,292),16:("IQ2_XXS",256,66),17:("IQ2_XS",256,74),
     18:("IQ3_XXS",256,98),19:("IQ1_S",256,50),20:("IQ4_NL",32,18),21:("IQ3_S",256,110),22:("IQ2_S",256,82),
     23:("IQ4_XS",256,136),24:("I8",1,1),25:("I16",1,2),26:("I32",1,4),27:("I64",1,8),28:("F64",1,8),
     29:("IQ1_M",256,56),30:("BF16",1,2),34:("TQ1_0",256,54),35:("TQ2_0",256,66),39:("MXFP4",32,17)}

class R:
    def __init__(s, f): s.f = f
    def rd(s, n):
        b = s.f.read(n)
        if len(b) < n: raise EOFError("header truncated (file not downloaded far enough)")
        return b
    def u32(s): return struct.unpack("<I", s.rd(4))[0]
    def u64(s): return struct.unpack("<Q", s.rd(8))[0]
    def str(s): return s.rd(s.u64()).decode("utf-8", "replace")
    def val(s, t):
        fm = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
        if t in fm:
            sz = struct.calcsize(fm[t]); return struct.unpack(fm[t], s.rd(sz))[0]
        if t == 8: return s.str()
        if t == 9:
            et = s.u32(); n = s.u64()
            arr = [s.val(et) for _ in range(n)]
            return arr if n <= 64 else {"array_len": n, "head": arr[:8]}
        raise ValueError(f"bad kv type {t}")

def parse(path):
    with open(path, "rb") as f:
        r = R(f)
        assert r.rd(4) == b"GGUF", "not a GGUF"
        ver = r.u32(); nt = r.u64(); nkv = r.u64()
        kv = {}
        for _ in range(nkv):
            k = r.str(); t = r.u32(); kv[k] = r.val(t)
        ts = []
        for _ in range(nt):
            name = r.str(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
            typ = r.u32(); off = r.u64()
            ts.append({"name": name, "dims": dims, "type_id": typ, "offset": off})
        align = kv.get("general.alignment", 32)
        hdr_end = f.tell()
        data_start = (hdr_end + align - 1) // align * align
    for t in ts:
        n = 1
        for d in t["dims"]: n *= d
        name, be, bb = T.get(t["type_id"], (f"T{t['type_id']}", None, None))
        t["type"] = name; t["n_elem"] = n
        t["bytes"] = (n // be) * bb if be else None
    return {"version": ver, "kv": kv, "tensors": ts, "data_start": data_start}

if __name__ == "__main__":
    a = sys.argv[1:]
    g = parse(a[0])
    total = None
    if "--total-size" in a: total = int(a[a.index("--total-size") + 1])
    ts = sorted(g["tensors"], key=lambda t: t["offset"])
    # cross-check with offset deltas
    for i, t in enumerate(ts):
        nxt = ts[i + 1]["offset"] if i + 1 < len(ts) else (total - g["data_start"] if total else None)
        if nxt is not None and t["bytes"] is not None and abs((nxt - t["offset"]) - t["bytes"]) > 64:
            t["delta_mismatch"] = nxt - t["offset"]
    if "--json" in a:
        out = a[a.index("--json") + 1]
        json.dump({"version": g["version"], "kv": {k: v for k, v in g["kv"].items() if not k.startswith("tokenizer.")},
                   "data_start": g["data_start"], "tensors": ts}, open(out, "w"), indent=0)
    else:
        for k, v in g["kv"].items():
            if not k.startswith("tokenizer."): print("KV", k, v)
        for t in ts: print(t["name"], t["type"], t["dims"], t["bytes"], t.get("delta_mismatch", ""))
