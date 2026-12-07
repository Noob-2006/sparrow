"""GGUF Q6_K / Q5_K vs MLX affine quantization on real Qwen4-35B-A3B weights (agent MC).

Sources of truth:
  * the FP8 checkpoint ($MOE_MODEL_DIR): routed experts are FP8 E4M3 with 128x128 block scales,
    dense weights are BF16 (exact source);
  * the real UD-Q6_K GGUF bytes of the same experts, fetched with an HTTP range request from Hugging Face
    (public file, no login), dequantized with gguf-py.

Comparisons (relative RMSE vs the source, bits per weight incl. scales):
  1. real unsloth Q6_K / Q5_K expert (imatrix-quantized) vs FP8 source
  2. ggml reference Q6_K quantizer (port of quantize_row_q6_K_ref, no imatrix) vs MLX affine 6/5/4/8-bit (g32/g64),
     on the same source (FP8 expert and BF16 dense)
Run (WSL venv):  python -I quant_compare.py
"""
import json, os, struct, sys, urllib.request
import numpy as np

CKPT = os.environ.get("MOB_CKPT") or os.environ.get("MOE_MODEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "models", "Qwen4-35B-A3B-FP8")
HDR = os.environ.get("MOB_GGUF_HEAD", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models", "headers", "q6k_head.bin"))
CACHE = os.path.dirname(HDR)
URL = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}


# ------------------------------------------------------------------ GGUF header -> tensor offsets
def gguf_tensors(path):
    d = open(path, "rb").read()
    o = [4]

    def rd(f):
        v = struct.unpack_from("<" + f, d, o[0]); o[0] += struct.calcsize("<" + f); return v[0]

    def rs():
        n = rd("Q"); s = d[o[0]:o[0] + n]; o[0] += n; return s.decode("utf-8", "replace")

    def rv(t):
        fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fm: return rd(fm[t])
        if t == 8: return rs()
        at = rd("I"); n = rd("Q"); return [rv(at) for _ in range(n)]

    rd("I"); nt = rd("Q"); nkv = rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rs(); kv[k] = rv(rd("I"))
    ts = {}
    for _ in range(nt):
        name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; t = rd("I"); off = rd("Q")
        ts[name] = (dims, t, off)
    align = kv.get("general.alignment", 32)
    data0 = (o[0] + align - 1) // align * align
    return ts, data0


def fetch(off, n, tag):
    p = os.path.join(CACHE, tag)
    if os.path.exists(p) and os.path.getsize(p) == n:
        return open(p, "rb").read()
    req = urllib.request.Request(URL, headers={"Range": f"bytes={off}-{off + n - 1}", "User-Agent": "mob-apple-quant-compare"})
    b = urllib.request.urlopen(req, timeout=120).read()
    assert len(b) == n, (len(b), n)
    open(p, "wb").write(b)
    return b


# ------------------------------------------------------------------ safetensors (FP8 block / BF16)
E4M3 = np.zeros(256, np.float32)
for i in range(256):
    s, e, m = i >> 7, (i >> 3) & 15, i & 7
    v = (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
    E4M3[i] = np.nan if (i & 0x7F) == 0x7F else (-v if s else v)


def st_tensor(name):
    idx = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    f = open(os.path.join(CKPT, idx[name]), "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    meta = h[name]
    a, b = meta["data_offsets"]
    f.seek(8 + n + a)
    raw = f.read(b - a)
    dt, shape = meta["dtype"], meta["shape"]
    if dt == "F8_E4M3":
        return E4M3[np.frombuffer(raw, np.uint8)].reshape(shape)
    if dt == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dt == "F32":
        return np.frombuffer(raw, np.float32).reshape(shape)
    raise ValueError(dt)


def fp8_expert(layer, e, proj):
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}_proj."
    w = st_tensor(p + "weight").astype(np.float32)
    s = st_tensor(p + "weight_scale_inv")
    return w * np.repeat(np.repeat(s, 128, 0), 128, 1)[: w.shape[0], : w.shape[1]]


# ------------------------------------------------------------------ ggml reference Q6_K quantizer (numpy port)
def nearest_int(x):
    return np.rint(x).astype(np.int64)  # ggml nearest_int = round-half-even via the 12582912 trick


def make_qx_quants(x, nmax):
    """x: (nsub, 16) -> (scale (nsub,), L (nsub,16) in [0, 2*nmax)) ; rmse_type=1, no imatrix"""
    amax_i = np.argmax(np.abs(x), axis=1)
    mx = x[np.arange(len(x)), amax_i]
    zero = np.abs(mx) < 1e-15
    mx = np.where(zero, 1.0, mx)
    w = x * x

    def trial(iscale):
        l = np.clip(nearest_int(iscale[:, None] * x), -nmax, nmax - 1)
        sumlx = (w * x * l).sum(1); suml2 = (w * l * l).sum(1)
        return l, sumlx, suml2

    l, sumlx, suml2 = trial(-nmax / mx)
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, 1), 0.0)
    best = scale * sumlx
    L = l.copy()
    for is_ in range(-9, 10):
        if is_ == 0: continue
        l2, sx, s2 = trial(-(nmax + 0.1 * is_) / mx)
        better = (s2 > 0) & (sx * sx > best * s2)
        L[better] = l2[better]
        sc = np.where(s2 > 0, sx / np.where(s2 > 0, s2, 1), 0.0)
        scale = np.where(better, sc, scale); best = np.where(better, sc * sx, best)
    scale = np.where(zero, 0.0, scale)
    return scale, L + nmax


def q6k_ref_qdq(w):
    x = w.reshape(-1, 16, 16).astype(np.float32)  # blocks of 256 = 16 sub-blocks of 16
    nb = x.shape[0]
    sc, _ = make_qx_quants(x.reshape(-1, 16), 32)
    sc = sc.reshape(nb, 16)
    ia = np.argmax(np.abs(sc), axis=1)
    max_scale = sc[np.arange(nb), ia]
    ok = np.abs(max_scale) > 1e-15
    iscale = np.where(ok, -128.0 / np.where(ok, max_scale, 1), 0)
    d = np.where(ok, 1.0 / np.where(ok, iscale, 1), 0).astype(np.float16).astype(np.float32)
    qs = np.minimum(127, nearest_int(iscale[:, None] * sc))
    dd = d[:, None] * qs  # (nb, 16)
    safe = np.where(dd == 0, 1, dd)
    l = np.clip(nearest_int(x / safe[:, :, None]), -32, 31)
    y = np.where(dd[:, :, None] == 0, 0.0, dd[:, :, None] * l)
    return y.reshape(w.shape)


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def mlx_qdq(w, bits, gs):
    import mlx.core as mx
    W = mx.array(w.astype(np.float32))
    q, s, bb = mx.quantize(W, group_size=gs, bits=bits)
    r = mx.dequantize(q, s, bb, group_size=gs, bits=bits)
    return np.array(r), q.nbytes + s.nbytes + bb.nbytes


def main():
    import gguf.quants as gq
    import mlx.core as mx
    print(f"mlx {mx.__version__} device {mx.default_device()}")
    ts, data0 = gguf_tensors(HDR)
    out = []
    print("\n== 1. real UD-Q6_K GGUF expert bytes (HF range read) vs FP8 checkpoint expert")
    for layer, proj, gname in [(20, "gate", "ffn_gate_exps"), (20, "down", "ffn_down_exps"), (5, "up", "ffn_up_exps"), (5, "down", "ffn_down_exps")]:
        dims, t, off = ts[f"blk.{layer}.{gname}.weight"]
        tn, bs, sz = GGML[t]
        rows, cols = dims[1], dims[0]
        eb = rows * cols // bs * sz
        for e in (0, 1):
            raw = fetch(data0 + off + e * eb, eb, f"blk{layer}_{gname}_e{e}.bin")
            q = gq.dequantize(np.frombuffer(raw, np.uint8).reshape(rows, cols // bs * sz), {13: gq.GGMLQuantizationType.Q5_K, 14: gq.GGMLQuantizationType.Q6_K}[t]).reshape(rows, cols)
            src = fp8_expert(layer, e, proj)
            r = rel(q, src)
            print(f"  blk.{layer}.{gname}[{e}] {tn} {rows}x{cols}: rel RMSE vs FP8 source {r:.4f}")
            out.append(("gguf", layer, gname, e, tn, r))
    print("\n== 2. same source, ggml-ref Q6_K vs MLX affine (bits/weight incl. scales+biases)")
    srcs = [("FP8 expert blk.20 gate e0", fp8_expert(20, 0, "gate")),
            ("BF16 dense blk.20 shared_expert.gate_proj", st_tensor("model.language_model.layers.20.mlp.shared_expert.gate_proj.weight").astype(np.float32)),
            ("BF16 dense blk.3 self_attn.o_proj", st_tensor("model.language_model.layers.3.self_attn.o_proj.weight").astype(np.float32))]
    for name, w in srcs:
        print(f"  {name} {w.shape}")
        y = q6k_ref_qdq(w)
        print(f"    ggml Q6_K (ref quantizer, no imatrix)  6.5625 bpw  rel RMSE {rel(y, w):.4f}")
        for bits, gs in [(8, 64), (6, 32), (6, 64), (5, 32), (5, 64), (4, 32), (4, 64)]:
            yq, nbytes = mlx_qdq(w, bits, gs)
            bpw = nbytes * 8 / w.size
            print(f"    MLX affine {bits}-bit g{gs:<3}            {bpw:.4f} bpw  rel RMSE {rel(yq, w):.4f}")
    # gather_qmm (MLX MoE kernel) vs numpy on 6-bit experts
    print("\n== 3. mx.gather_qmm 6-bit g64 (SwitchGLU path) vs numpy on the dequantized weights")
    rng = np.random.default_rng(0)
    E, H, I = 8, 2048, 512
    Wg = rng.standard_normal((E, I, H)).astype(np.float32) * 0.02
    q, s, b = mx.quantize(mx.array(Wg), group_size=64, bits=6)
    Wd = np.array(mx.dequantize(q, s, b, group_size=64, bits=6))
    x = rng.standard_normal((1, H)).astype(np.float32)
    idx = np.array([1, 3, 6], np.uint32)
    y = mx.gather_qmm(mx.array(x)[None], q, s, b, rhs_indices=mx.array(idx)[None], transpose=True, group_size=64, bits=6)
    y = np.array(y).reshape(len(idx), I)
    ref = np.stack([Wd[i] @ x[0] for i in idx])
    print(f"  gather_qmm 3 experts {I}x{H}: rel err vs numpy {rel(y, ref):.2e}")
    json.dump(out, open(os.path.join(CACHE, "quant_compare.json"), "w"))


if __name__ == "__main__":
    main()
