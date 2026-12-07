"""Verify GGUF fused-tensor layouts against the HF BF16/FP8 checkpoint.
usage: python -I tools_verify_layout.py GGUF CKPT_DIR [blk]"""
import sys, json, struct, re
import numpy as np
from gguf import quants as Q
from gguf.constants import GGMLQuantizationType as GT

gpath, ck = sys.argv[1], sys.argv[2]
blk = int(sys.argv[3]) if len(sys.argv) > 3 else 40

def read_gguf_index(path):
    f = open(path, 'rb')
    def rd(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def rs():
        return f.read(rd('Q')).decode('utf8', 'replace')
    F = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et = rd('I'); n = rd('Q')
            return [rv(et) for _ in range(n)]
        return rd(F[t])
    assert f.read(4) == b'GGUF'; rd('I'); nt = rd('Q'); nkv = rd('Q')
    for _ in range(nkv):
        rs(); rv(rd('I'))
    ts = {}
    for _ in range(nt):
        n = rs(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); off = rd('Q')
        ts[n] = (dims, ty, off)
    base = (f.tell() + 31) // 32 * 32
    return f, ts, base

f, ts, base = read_gguf_index(gpath)
def G(name):
    dims, ty, off = ts[name]
    n = int(np.prod(dims))
    qt = GT(ty)
    bs, tsz = Q.GGML_QUANT_SIZES[qt]
    f.seek(base + off)
    raw = np.frombuffer(f.read(n // bs * tsz), dtype=np.uint8)
    if qt == GT.F32: a = raw.view(np.float32)
    elif qt == GT.F16: a = raw.view(np.float16).astype(np.float32)
    else: a = Q.dequantize(raw, qt)
    return a.reshape(list(reversed(dims))).astype(np.float32)

idx = json.load(open(ck + '/model.safetensors.index.json'))['weight_map']
_hdr = {}
def H(name):
    fn = ck + '/' + idx[name]
    if fn not in _hdr:
        fh = open(fn, 'rb'); n = struct.unpack('<Q', fh.read(8))[0]
        _hdr[fn] = (json.loads(fh.read(n)), 8 + n)
    h, b = _hdr[fn]
    m = h[name]; s, e = m['data_offsets']
    with open(fn, 'rb') as fh:
        fh.seek(b + s); raw = np.frombuffer(fh.read(e - s), dtype=np.uint8)
    if m['dtype'] == 'BF16': a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif m['dtype'] == 'F32': a = raw.view(np.float32)
    elif m['dtype'] == 'F8_E4M3':
        # decode e4m3fn
        u = raw.astype(np.int32); sgn = np.where(u & 0x80, -1.0, 1.0); ex = (u >> 3) & 0xF; mt = u & 7
        a = np.where(ex == 0, mt / 8.0 * 2.0 ** -6, (1 + mt / 8.0) * 2.0 ** (ex - 7.0)) * sgn
        a = a.astype(np.float32)
    elif m['dtype'] == 'I64': a = raw.view(np.int64)
    else: raise Exception(m['dtype'])
    return a.reshape(m['shape'])

def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

def report(label, g, cands):
    best = min(cands.items(), key=lambda kv: rel(g, kv[1]) if kv[1].shape == g.shape else 9e9)
    out = {k: (rel(g, v) if v.shape == g.shape else None) for k, v in cands.items()}
    print(f"{label:40s} best={best[0]:22s} " + "  ".join(f"{k}={v:.4f}" if v is not None else f"{k}=shape" for k, v in out.items()))

L = f"blk.{blk}."
if blk == 40:
    P = "mtp.layers.0."
else:
    P = f"model.language_model.layers.{blk}."

def tryn(name):
    return name in ts

# attention
if tryn(L + "attn_q.weight"):
    g = G(L + "attn_q.weight"); h = H(P + "self_attn.q_proj.weight")
    hq = h.reshape(16, 2, 256, -1)
    report("attn_q", g, {"identity": h, "q_then_gate": np.concatenate([hq[:, 0].reshape(-1, h.shape[1]), hq[:, 1].reshape(-1, h.shape[1])])})
    for a, b in [("attn_k.weight", "self_attn.k_proj.weight"), ("attn_v.weight", "self_attn.v_proj.weight"), ("attn_output.weight", "self_attn.o_proj.weight")]:
        report(a, G(L + a), {"identity": H(P + b)})
    for a, b in [("attn_q_norm.weight", "self_attn.q_norm.weight"), ("attn_k_norm.weight", "self_attn.k_norm.weight"),
                 ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"), ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight")]:
        h = H(P + b); report(a, G(L + a), {"w": h, "1+w": 1 + h})
    h = H(P + "self_attn.indexer.index_qk_proj.weight")
    report("indexer.q_proj", G(L + "indexer.q_proj.weight"), {"rows0:512": h[:512]})
    report("indexer.k_proj", G(L + "indexer.k_proj.weight"), {"rows512:640": h[512:]})
for hc, hn in [("hc_attn", "attn_hyper_connection."), ("hc_ffn", "mlp_hyper_connection.")]:
    g = G(L + hc + "_down_inject.weight"); d = H(P + hn + "input_mix_weight_down.weight"); i = H(P + hn + "block_inject_weight.weight")
    report(hc + "_down_inject", g, {"down,inject": np.concatenate([d, i]), "inject,down": np.concatenate([i, d])})
    report(hc + "_up", G(L + hc + "_up.weight"), {"identity": H(P + hn + "input_mix_weight_up.weight")})
    h = H(P + hn + "hc_norm.weight"); report(hc + "_norm", G(L + hc + "_norm.weight"), {"w": h, "1+w": 1 + h})
report("ffn_gate_inp", G(L + "ffn_gate_inp.weight"), {"identity": H(P + "mlp.gate.weight")})
report("ffn_gate_inp_shexp", G(L + "ffn_gate_inp_shexp.weight"), {"identity": H(P + "mlp.shared_expert_gate.weight").reshape(-1)})
for a, b in [("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"), ("ffn_down_shexp", "down_proj")]:
    report(a, G(L + a + ".weight"), {"identity": H(P + "mlp.shared_expert." + b + ".weight")})
# expert 3 gate (fp8 * block scale)
for a, b in [("ffn_gate_exps", "gate_proj"), ("ffn_down_exps", "down_proj")]:
    g = G(L + a + ".weight")[3]
    q = H(P + f"mlp.experts.3.{b}.weight"); s = H(P + f"mlp.experts.3.{b}.weight_scale_inv")
    deq = q * np.kron(s, np.ones((128, 128), np.float32))[:q.shape[0], :q.shape[1]]
    report(a + "[3]", g, {"identity": deq})
if blk == 40:
    e = H("mtp.fc_embedding.weight"); hh = H("mtp.fc_hidden.weight")
    report("nextn.eh_proj", G(L + "nextn.eh_proj.weight"), {"[emb|hid]": np.concatenate([e, hh], 1), "[hid|emb]": np.concatenate([hh, e], 1)})
    for a, b in [("nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"), ("nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
                 ("nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight")]:
        h = H(b); report(a, G(L + a), {"w": h, "1+w": 1 + h})
    report("nextn.hc_head_down", G(L + "nextn.hc_head_down.weight"), {"identity": H("mtp.hyper_connection_mixer.input_mix_weight_down.weight")})
    report("nextn.hc_head_up", G(L + "nextn.hc_head_up.weight"), {"identity": H("mtp.hyper_connection_mixer.input_mix_weight_up.weight")})
if tryn(L + "attn_qkv_gate.weight"):
    g = G(L + "attn_qkv_gate.weight"); qkv = H(P + "linear_attn.in_proj_qkv.weight"); z = H(P + "linear_attn.in_proj_z.weight")
    report("attn_qkv_gate", g, {"qkv,z": np.concatenate([qkv, z]), "z,qkv": np.concatenate([z, qkv])})
    g = G(L + "ssm_beta_alpha.weight"); b = H(P + "linear_attn.in_proj_b.weight"); a = H(P + "linear_attn.in_proj_a.weight")
    inter = np.stack([b, a], 1).reshape(64, -1)
    report("ssm_beta_alpha", g, {"b,a": np.concatenate([b, a]), "a,b": np.concatenate([a, b]), "interleave(b,a)": inter})
    al = H(P + "linear_attn.A_log"); report("ssm_a", G(L + "ssm_a"), {"A_log": al, "-exp(A_log)": -np.exp(al)})
    report("ssm_dt.bias", G(L + "ssm_dt.bias"), {"identity": H(P + "linear_attn.dt_bias")})
    c = H(P + "linear_attn.conv1d.weight"); report("ssm_conv1d", G(L + "ssm_conv1d.weight"), {"[ch,k]": c.reshape(c.shape[0], -1)})
    n = H(P + "linear_attn.norm.weight"); report("ssm_norm", G(L + "ssm_norm.weight"), {"w": n, "1+w": 1 + n})
    report("ssm_out", G(L + "ssm_out.weight"), {"identity": H(P + "linear_attn.out_proj.weight")})
if tryn(L + "ple_key.weight"):
    pp = P + "ple."
    report("ple_key", G(L + "ple_key.weight"), {"identity": H(pp + "key_proj.weight")})
    report("ple_value", G(L + "ple_value.weight"), {"identity": H(pp + "value_proj.weight")})
    c = H(pp + "conv1d.weight"); report("ple_conv1d", G(L + "ple_conv1d.weight"), {"[ch,k]": c.reshape(c.shape[0], -1)})
    for a in ["norm_conv", "norm_key", "norm_query"]:
        h = H(pp + a + ".weight"); report("ple_" + a, G(L + "ple_" + a + ".weight"), {"w": h, "1+w": 1 + h})
