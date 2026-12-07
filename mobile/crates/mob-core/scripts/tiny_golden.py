"""Compare mob logits dump against the HF golden of the tiny model.
usage: python -I tiny_golden.py TINY_DIR export OUTDIR      -> writes prompt.txt
       python -I tiny_golden.py TINY_DIR compare LOGITS.bin [key]
"""
import sys, json, struct
import numpy as np
def load(path):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; o = {}
    for k, m in h.items():
        if k == "__metadata__": continue
        s, e = m["data_offsets"]; f.seek(base + s); raw = f.read(e - s)
        dt = {"F32": np.float32, "I64": np.int64, "I32": np.int32, "BF16": np.uint16}[m["dtype"]]
        a = np.frombuffer(raw, dt)
        if m["dtype"] == "BF16": a = (a.astype(np.uint32) << 16).view(np.float32)
        o[k] = a.reshape(m["shape"])
    return o
G = load(sys.argv[1] + "/golden.safetensors")
if sys.argv[2] == "keys":
    for k, v in G.items(): print(k, v.shape, v.dtype)
elif sys.argv[2] == "export":
    p = G["prompt"].reshape(-1)
    open(sys.argv[3] + "/prompt.txt", "w").write(",".join(str(int(x)) for x in p))
    print("prompt", p.tolist())
else:
    key = sys.argv[4] if len(sys.argv) > 4 else "logits"
    ref = G[key].reshape(-1, G[key].shape[-1]).astype(np.float64)
    got = np.fromfile(sys.argv[3], np.float32).reshape(-1, ref.shape[-1]).astype(np.float64)
    n = min(len(ref), len(got)); ref = ref[-n:] if len(ref) != n else ref; got = got[:n]
    if key == "mtp_chain_logits": print("golden chain tokens", G["mtp_chain_tokens"].tolist())
    rel = np.abs(got - ref).max(1) / np.abs(ref).max(1)
    agree = (got.argmax(1) == ref.argmax(1)).mean()
    def lsm(x): x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))
    pr, pg = lsm(ref), lsm(got); kl = (np.exp(pr) * (pr - pg)).sum(1)
    print(f"{key}: rows {n} max rel err {rel.max():.3e} mean {rel.mean():.3e} | top1 agree {agree*100:.1f}% | KL max {kl.max():.3e} mean {kl.mean():.3e}")
    print("per-row rel:", " ".join(f"{r:.1e}" for r in rel))
