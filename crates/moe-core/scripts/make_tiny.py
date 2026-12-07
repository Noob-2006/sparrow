"""Build a tiny random-weight qwen4_moe checkpoint (same architecture, scaled dims, real tensor names,
FP8 128x128-block routed experts + FP8 n-gram table) and golden outputs from a float32 torch reference that is
a line-by-line transcription of HF `modeling_qwen4_moe.py` (full-sequence, no cache; dense attention == QSA
while every token is selected).  MTP: assumed Qwen3-Next-style block (see NOTES.md).

usage: python make_tiny.py OUT_DIR
writes OUT_DIR/config.json, OUT_DIR/model.safetensors, OUT_DIR/golden.safetensors
If `transformers` with qwen4_moe is importable, also cross-checks the reference against HF and exits 1 when
logits rel err > 1e-3 or any argmax differs (MTP is not covered: HF ignores mtp.* weights).
"""
import json, math, os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

V = 512
EOS = 500
H = 256
S = 4
NL = 4  # lin, lin, lin, full
cfg = dict(
    hidden_size=H, num_hidden_layers=NL, full_attention_interval=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    vocab_size=V, rms_norm_eps=1e-6, max_position_embeddings=4096,
    num_attention_heads=4, num_key_value_heads=2, head_dim=64, partial_rotary_factor=0.25,
    rope_parameters=dict(rope_theta=10000000, rope_type="default", partial_rotary_factor=0.25,
                         mrope_section=[3, 3, 2], mrope_interleaved=True),
    output_gate_type="sigmoid", hidden_act="silu", attention_bias=False,
    indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=32, indexer_kv_heads=1, indexer_n_heads=4,
    linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_value_head_dim=32, mamba_ssm_dtype="float32",
    num_experts=16, num_experts_per_tok=4, moe_intermediate_size=128, shared_expert_intermediate_size=128,
    hc_count=S, hc_lowrank=32,
    ngram_size=3, ngram_vocab_size_base=1000, heads_per_ngram=2, split_ngram_parts=4,
    make_ngram_vocab_size_divisible_by=64, ple_embed_dim=256, ple_layer_ids=[2], ple_conv_kernel_size=4,
    mtp=dict(num_hidden_layers=1, layer_types=["full_attention"], hybrid=True), mtp_num_hidden_layers=1,
    bos_token_id=EOS, eos_token_id=EOS, model_type="qwen4_moe_text", tie_word_embeddings=False,
)
c = type("C", (), cfg)
full_cfg = dict(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe", text_config=cfg,
                quantization_config=dict(quant_method="fp8", weight_block_size=[128, 128], activation_scheme="dynamic",
                                         modules_to_not_convert=[]), tie_word_embeddings=False)
json.dump(full_cfg, open(os.path.join(OUT, "config.json"), "w"), indent=1)

P = "model.language_model."
W = {}  # name -> float32 tensor (values exactly representable in the stored dtype)


def bf(t):
    return t.to(torch.bfloat16).float()


def rnd(*shape, std=0.05):
    return bf(torch.randn(*shape) * std)


def lin(name, out_f, in_f, std=None):
    std = std or (1.0 / math.sqrt(in_f))
    W[name] = rnd(out_f, in_f, std=std)


def quant_fp8_block(w):
    r, cc = w.shape
    q = torch.empty(r, cc, dtype=torch.float8_e4m3fn)
    s = torch.empty((r + 127) // 128, (cc + 127) // 128)
    for i in range(0, r, 128):
        for j in range(0, cc, 128):
            blk = w[i:i + 128, j:j + 128]
            sc = blk.abs().max().clamp_min(1e-12) / 448.0
            s[i // 128, j // 128] = sc
            q[i:i + 128, j:j + 128] = (blk / sc).to(torch.float8_e4m3fn)
    return q, s


def dequant(q, s):
    r, cc = q.shape
    out = q.float()
    for i in range(0, r, 128):
        for j in range(0, cc, 128):
            out[i:i + 128, j:j + 128] *= s[i // 128, j // 128]
    return out


FP8 = {}  # name -> (q, scale) for routed experts


def hc(prefix, inject=True):
    W[prefix + "hc_norm.weight"] = rnd(S * H, std=0.1)
    lin(prefix + "input_mix_weight_down.weight", c.hc_lowrank, S * H)
    lin(prefix + "input_mix_weight_up.weight", S * H, c.hc_lowrank)
    if inject:
        lin(prefix + "block_inject_weight.weight", S, S * H)


def moe(prefix):
    lin(prefix + "mlp.gate.weight", c.num_experts, H, std=0.2)
    I = c.moe_intermediate_size
    for e in range(c.num_experts):
        for nm, (o, i) in dict(gate=(I, H), up=(I, H), down=(H, I)).items():
            w = torch.randn(o, i) / math.sqrt(i)
            q, s = quant_fp8_block(w)
            n = f"{prefix}mlp.experts.{e}.{nm}_proj.weight"
            FP8[n] = (q, s)
            W[n] = dequant(q, s)
    Is = c.shared_expert_intermediate_size
    lin(prefix + "mlp.shared_expert.gate_proj.weight", Is, H)
    lin(prefix + "mlp.shared_expert.up_proj.weight", Is, H)
    lin(prefix + "mlp.shared_expert.down_proj.weight", H, Is)
    lin(prefix + "mlp.shared_expert_gate.weight", 1, H)


def attn(prefix):
    hd, nh, nkv = c.head_dim, c.num_attention_heads, c.num_key_value_heads
    lin(prefix + "self_attn.q_proj.weight", nh * hd * 2, H)
    lin(prefix + "self_attn.k_proj.weight", nkv * hd, H)
    lin(prefix + "self_attn.v_proj.weight", nkv * hd, H)
    lin(prefix + "self_attn.o_proj.weight", H, nh * hd)
    W[prefix + "self_attn.q_norm.weight"] = rnd(hd, std=0.1)
    W[prefix + "self_attn.k_norm.weight"] = rnd(hd, std=0.1)
    ih = c.indexer_head_dim
    lin(prefix + "self_attn.indexer.index_qk_proj.weight", (c.indexer_n_heads + c.indexer_kv_heads) * ih, H)
    W[prefix + "self_attn.indexer.q_layernorm.weight"] = rnd(ih, std=0.1)
    W[prefix + "self_attn.indexer.k_layernorm.weight"] = rnd(ih, std=0.1)


KD = c.linear_num_key_heads * c.linear_key_head_dim
VD = c.linear_num_value_heads * c.linear_value_head_dim
CD = 2 * KD + VD


def deltanet(prefix):
    p = prefix + "linear_attn."
    lin(p + "in_proj_qkv.weight", CD, H)
    lin(p + "in_proj_z.weight", VD, H)
    lin(p + "in_proj_b.weight", c.linear_num_value_heads, H)
    lin(p + "in_proj_a.weight", c.linear_num_value_heads, H)
    W[p + "conv1d.weight"] = rnd(CD, 1, c.linear_conv_kernel_dim, std=0.5)
    W[p + "A_log"] = bf(torch.empty(c.linear_num_value_heads).uniform_(1, 16).log())
    W[p + "dt_bias"] = bf(torch.rand(c.linear_num_value_heads) + 0.5)
    W[p + "norm.weight"] = bf(1.0 + torch.randn(c.linear_value_head_dim) * 0.1)
    lin(p + "out_proj.weight", H, VD)


# ---- n-gram hashing (verbatim port) ----
MASK64 = (1 << 64) - 1
GAMMA, M1, M2, PR1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def layer_mults(vocab, n, idx, seed=1234):
    mmax = ((1 << 63) - 1) // max(vocab, 1)
    half = max(1, mmax // 2)
    base = seed + PR1 * idx
    return [2 * (splitmix64((base + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(n)]


def is_prime(v):
    if v < 2: return False
    if v % 2 == 0: return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0: return False
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p): p += 1
    return p


NH_NG = (c.ngram_size - 1) * c.heads_per_ngram
HD_NG = c.ple_embed_dim // NH_NG
sizes, offs, tot = [], [], 0
for h in range(NH_NG):
    sz = nth_prime_after(c.ngram_vocab_size_base - 1, h + 1)
    sizes.append(sz); offs.append(tot); tot += sz
padded = math.ceil(tot / c.make_ngram_vocab_size_divisible_by) * c.make_ngram_vocab_size_divisible_by
MULTS = layer_mults(V, c.ngram_size, 0)

# ---- weights ----
W[P + "embed_tokens.weight"] = rnd(V, H, std=1.0)
W["lm_head.weight"] = rnd(V, H, std=1.0 / math.sqrt(H))
hc(P + "hyper_connection_mixer.", inject=False)
for l in range(NL):
    lp = f"{P}layers.{l}."
    hc(lp + "attn_hyper_connection.")
    hc(lp + "mlp_hyper_connection.")
    moe(lp)
    if cfg["layer_types"][l] == "linear_attention":
        deltanet(lp)
    else:
        attn(lp)
    if (l + 1) in cfg["ple_layer_ids"]:
        pp = lp + "ple."
        lin(pp + "key_proj.weight", S * H, c.ple_embed_dim)
        lin(pp + "value_proj.weight", H, c.ple_embed_dim)
        for nm in ("norm_key", "norm_query", "norm_conv"):
            W[pp + nm + ".weight"] = rnd(S * H, std=0.1)
        W[pp + "conv1d.weight"] = rnd(S * H, 1, c.ple_conv_kernel_size, std=0.3)
        table = torch.randn(padded, HD_NG) * 0.5
        scale = torch.tensor(0.01).to(torch.bfloat16)
        tq = (table / scale.float()).to(torch.float8_e4m3fn)
        PLE_TABLE = tq.float() * scale.float()
        PLE_LAYER = l
        rows_per = padded // c.split_ngram_parts
        PLE_SHARDS = [tq[i * rows_per:(i + 1) * rows_per].contiguous() for i in range(c.split_ngram_parts)]
        PLE_SCALE = scale
# MTP
hc("mtp.hyper_connection_mixer.", inject=False)
lin("mtp.fc_embedding.weight", H, H)
lin("mtp.fc_hidden.weight", H, H)
W["mtp.pre_fc_norm_embedding.weight"] = rnd(H, std=0.1)
W["mtp.pre_fc_norm_hidden.weight"] = rnd(S * H, std=0.1)
hc("mtp.layers.0.attn_hyper_connection.")
hc("mtp.layers.0.mlp_hyper_connection.")
moe("mtp.layers.0.")
attn("mtp.layers.0.")

# ---- save checkpoint ----
tensors = {}
for n, t in W.items():
    if n in FP8:
        q, s = FP8[n]
        tensors[n] = q
        tensors[n + "_scale_inv"] = s.float().contiguous()
    else:
        tensors[n] = t.to(torch.bfloat16).contiguous()
pe = f"{P}layers.{PLE_LAYER}.ple.ple_embedding."
for i, sh in enumerate(PLE_SHARDS):
    tensors[f"{pe}ngram_embedding.shard_{i}.weight"] = sh
tensors[pe + "ngram_embedding.weight_scale"] = PLE_SCALE.reshape(1)
tensors[pe + "layer_multipliers"] = torch.tensor(MULTS, dtype=torch.long)
tensors[pe + "ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.long)
tensors[pe + "ngram_heads_offsets"] = torch.tensor(offs, dtype=torch.long)
save_file(tensors, os.path.join(OUT, "model.safetensors"))

# =================== float32 reference forward (transcribed from HF) ===================
def w(n): return W[n]


def rmsnorm(x, weight, group=None, eps=1e-6):
    sh = x.shape
    if group is not None:
        x = x.reshape(*sh[:-1], -1, group)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return out * (1.0 + weight)


def gated_res(prefix, X, inject=True):
    xn = rmsnorm(X, w(prefix + "hc_norm.weight"), group=H)
    m = F.silu(xn @ w(prefix + "input_mix_weight_down.weight").T / S)
    m = torch.sigmoid(m @ w(prefix + "input_mix_weight_up.weight").T)
    mixed = (m.unflatten(-1, (S, H)) * xn.unflatten(-1, (S, H))).mean(-2)
    if not inject:
        return mixed
    inj = 2 * torch.sigmoid(xn @ w(prefix + "block_inject_weight.weight").T / S)
    return mixed, X, inj


def moe_fwd(prefix, x):
    logits = x @ w(prefix + "mlp.gate.weight").T
    probs = F.softmax(logits, dim=-1)
    tv, ti = torch.topk(probs, c.num_experts_per_tok, dim=-1)
    tv = tv / tv.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(c.num_experts_per_tok):
            e = int(ti[t, j])
            g = x[t] @ w(f"{prefix}mlp.experts.{e}.gate_proj.weight").T
            u = x[t] @ w(f"{prefix}mlp.experts.{e}.up_proj.weight").T
            out[t] += tv[t, j] * ((F.silu(g) * u) @ w(f"{prefix}mlp.experts.{e}.down_proj.weight").T)
    sh = (F.silu(x @ w(prefix + "mlp.shared_expert.gate_proj.weight").T) * (x @ w(prefix + "mlp.shared_expert.up_proj.weight").T)) @ w(prefix + "mlp.shared_expert.down_proj.weight").T
    sh = torch.sigmoid(x @ w(prefix + "mlp.shared_expert_gate.weight").T) * sh
    return out + sh, ti


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def deltanet_fwd(prefix, x):
    p = prefix + "linear_attn."
    T = x.shape[0]
    qkv = x @ w(p + "in_proj_qkv.weight").T  # [T, CD]
    z = (x @ w(p + "in_proj_z.weight").T).reshape(T, -1, c.linear_value_head_dim)
    b = x @ w(p + "in_proj_b.weight").T
    a = x @ w(p + "in_proj_a.weight").T
    K = c.linear_conv_kernel_dim
    conv = F.conv1d(qkv.T.unsqueeze(0), w(p + "conv1d.weight"), padding=K - 1, groups=CD)[0, :, :T]
    qkv = F.silu(conv).T
    q, k, v = torch.split(qkv, [KD, KD, VD], dim=-1)
    q = q.reshape(T, -1, c.linear_key_head_dim)
    k = k.reshape(T, -1, c.linear_key_head_dim)
    v = v.reshape(T, -1, c.linear_value_head_dim)
    beta = b.sigmoid()
    g = -w(p + "A_log").exp() * F.softplus(a + w(p + "dt_bias"))
    rep = c.linear_num_value_heads // c.linear_num_key_heads
    q = l2norm(q.repeat_interleave(rep, dim=1)) / math.sqrt(c.linear_key_head_dim)
    k = l2norm(k.repeat_interleave(rep, dim=1))
    S_ = torch.zeros(c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim)
    out = torch.zeros(T, c.linear_num_value_heads, c.linear_value_head_dim)
    for t in range(T):
        S_ = S_ * g[t].exp()[:, None, None]
        kv = (S_ * k[t][:, :, None]).sum(-2)
        delta = (v[t] - kv) * beta[t][:, None]
        S_ = S_ + k[t][:, :, None] * delta[:, None, :]
        out[t] = (S_ * q[t][:, :, None]).sum(-2)
    o = out.reshape(-1, c.linear_value_head_dim)
    zz = z.reshape(-1, c.linear_value_head_dim)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)
    # RMSNormGated activation = config.output_gate_type or hidden_act ("sigmoid" in the real config)
    gate_act = torch.sigmoid if (cfg.get("output_gate_type") or cfg["hidden_act"]) == "sigmoid" else F.silu
    o = w(p + "norm.weight") * o * gate_act(zz)
    return o.reshape(T, -1) @ w(p + "out_proj.weight").T


hd = c.head_dim
ROT = int(hd * 0.25)
INV = 1.0 / (10000000 ** (torch.arange(0, ROT, 2, dtype=torch.float) / ROT))


def rope(x, pos):  # x [T, heads, hd]
    fr = pos[:, None].float() * INV[None, :]
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    xr, xp = x[..., :ROT], x[..., ROT:]
    x1, x2 = xr[..., :ROT // 2], xr[..., ROT // 2:]
    rot = torch.cat([-x2, x1], -1)
    return torch.cat([xr * cos + rot * sin, xp], -1)


def attn_fwd(prefix, x, pos):
    p = prefix + "self_attn."
    T = x.shape[0]
    nh, nkv = c.num_attention_heads, c.num_key_value_heads
    qg = (x @ w(p + "q_proj.weight").T).view(T, nh, hd * 2)
    q, gate = qg[..., :hd], qg[..., hd:].reshape(T, -1)
    q = rmsnorm(q, w(p + "q_norm.weight"))
    k = rmsnorm((x @ w(p + "k_proj.weight").T).view(T, nkv, hd), w(p + "k_norm.weight"))
    v = (x @ w(p + "v_proj.weight").T).view(T, nkv, hd)
    q, k = rope(q, pos), rope(k, pos)
    rep = nh // nkv
    k = k.repeat_interleave(rep, 1)
    v = v.repeat_interleave(rep, 1)
    sc = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    sc = sc.masked_fill(mask, float("-inf"))
    pr = F.softmax(sc, -1)
    o = torch.einsum("hts,shd->thd", pr, v).reshape(T, -1)
    o = o * torch.sigmoid(gate)
    return o @ w(p + "o_proj.weight").T


def ngram_ids(ids):
    hist = [EOS, EOS] + list(ids)
    def shifted(s):
        out = []
        last = -1
        peos = []
        for pp, t in enumerate(hist):
            peos.append(last)
            if t == EOS: last = pp
        for pp in range(len(hist)):
            seg = peos[pp] + 1
            valid = (pp - seg) >= s and pp - s >= 0
            out.append(hist[max(pp - s, 0)] if valid else EOS)
        return out
    sh = [shifted(s) for s in range(c.ngram_size)]
    rows = []
    for pp in range(2, len(hist)):
        r = []
        for n in range(2, c.ngram_size + 1):
            m = sh[0][pp] * MULTS[0]
            for q in range(1, n): m ^= sh[q][pp] * MULTS[q]
            st = (n - 2) * c.heads_per_ngram
            r += [m % sizes[j] + offs[j] for j in range(st, st + c.heads_per_ngram)]
        rows.append(r)
    return torch.tensor(rows)


def ple_fwd(prefix, X, ids):
    p = prefix + "ple."
    T = X.shape[0]
    emb = PLE_TABLE[ngram_ids(ids)].flatten(-2)  # [T, P]
    key = rmsnorm(emb @ w(p + "key_proj.weight").T, w(p + "norm_key.weight"), group=H).unflatten(-1, (S, H))
    val = emb @ w(p + "value_proj.weight").T
    qn = rmsnorm(X, w(p + "norm_query.weight"), group=H).unflatten(-1, (S, H))
    gate = (key * qn).sum(-1, keepdim=True) / math.sqrt(H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
    gvn = rmsnorm(gv.flatten(-2), w(p + "norm_conv.weight"), group=H)
    gv = gv.flatten(-2)
    K, dil = c.ple_conv_kernel_size, c.ngram_size
    conv = F.conv1d(gvn.T.unsqueeze(0), w(p + "conv1d.weight"), padding=(K - 1) * dil, groups=S * H, dilation=dil)[0, :, :T]
    return gv + F.silu(conv).T


def layer_fwd(prefix, l, X, ids, pos, kind):
    if l is not None and (l + 1) in cfg["ple_layer_ids"]:
        X = X + ple_fwd(prefix, X, ids)
    mixed, X0, inj = gated_res(prefix + "attn_hyper_connection.", X)
    a = deltanet_fwd(prefix, mixed) if kind == "linear_attention" else attn_fwd(prefix, mixed, pos)
    X = X0 + (a.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    mixed, X0, inj = gated_res(prefix + "mlp_hyper_connection.", X)
    m, ti = moe_fwd(prefix, mixed)
    X = X0 + (m.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    return X, ti


def model_fwd(ids):
    T = len(ids)
    pos = torch.arange(T)
    X = w(P + "embed_tokens.weight")[torch.tensor(ids)].repeat(1, S)
    outs, routes = [], []
    for l in range(NL):
        X, ti = layer_fwd(f"{P}layers.{l}.", l, X, ids, pos, cfg["layer_types"][l])
        outs.append(X.clone()); routes.append(ti)
    mixed = gated_res(P + "hyper_connection_mixer.", X, inject=False)
    return mixed @ w("lm_head.weight").T, X, outs, routes


def mtp_fwd(hidden, next_ids, pos):
    # vLLM Qwen4 MTP (ref/upstream/vllm_nvidia_mtp.py): x_s = fc_hidden(norm_h(h))_s + fc_embedding(norm_e(embed(next)))
    # (unit-weight injection of the fc_embedding output into every stream), mtp.layers.0, final mixer -> lm_head.
    # Returns (logits, multi_hidden = pre-final-mixer streams, fed to the next chained draft step).
    e = rmsnorm(w(P + "embed_tokens.weight")[torch.tensor(next_ids)], w("mtp.pre_fc_norm_embedding.weight"))
    # vLLM fused_pre_fc_norms_split: ONE Gemma RMSNorm over the full S*H multi-stream vector
    hn = rmsnorm(hidden, w("mtp.pre_fc_norm_hidden.weight")).unflatten(-1, (S, H))
    X = (hn @ w("mtp.fc_hidden.weight").T + (e @ w("mtp.fc_embedding.weight").T).unsqueeze(-2)).flatten(-2)
    X, _ = layer_fwd("mtp.layers.0.", None, X, None, pos, "full_attention")
    mixed = gated_res("mtp.hyper_connection_mixer.", X, inject=False)
    return mixed @ w("lm_head.weight").T, X


prompt = [7, 99, 23, 401, 55, 3, EOS, 12, 12, 12, 87, 300, 256, 1, 499, 42, 17, 210, 111, 64, 5, 8, 300, 77]
with torch.no_grad():
    logits, Xf, outs, routes = model_fwd(prompt)
    T = len(prompt)
    # MTP pairs (h_t, tok_{t+1}) at positions t = 0..T-2
    mtp_logits, mtp_X = mtp_fwd(Xf[:-1], prompt[1:], torch.arange(T - 1))
    # chained drafts after the full prompt is known up to T-1 tokens: step 0 = pair (h_{T-2}, tok_{T-1}) at
    # position T-2 (== mtp_logits[T-2]); step k feeds step k-1's multi_hidden and its argmax token at T-2+k,
    # attending to the main-pair MTP KV 0..T-3 plus the earlier chained entries.
    rows, toks, chain_tok, chain_logits = Xf[:-1], list(prompt[1:]), [], []
    last_X, last_l = mtp_X[-1:], mtp_logits[-1]
    for k in range(1, 3):
        d = int(last_l.argmax())
        chain_tok.append(d)
        rows = torch.cat([rows, last_X], 0)
        toks = toks + [d]
        lg, Xc = mtp_fwd(rows, toks, torch.arange(len(toks)))
        last_X, last_l = Xc[-1:], lg[-1]
        chain_logits.append(lg[-1])
gold = {"prompt": torch.tensor(prompt, dtype=torch.int32), "logits": logits.contiguous(), "hidden": Xf.contiguous(),
        "mtp_logits": mtp_logits.contiguous(), "mtp_hidden": mtp_X.contiguous(),
        "mtp_chain_tokens": torch.tensor(chain_tok, dtype=torch.int32), "mtp_chain_logits": torch.stack(chain_logits).contiguous()}
for l, (o, r) in enumerate(zip(outs, routes)):
    gold[f"layer{l}.out"] = o.contiguous()
    gold[f"layer{l}.topk"] = r.to(torch.int32).contiguous()
save_file(gold, os.path.join(OUT, "golden.safetensors"))
print("wrote", OUT, "greedy next:", int(logits[-1].argmax()), "ntensors", len(tensors))

# ---------- optional cross-check against HF transformers ----------
try:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm, configuration_qwen4_moe as hfc
except Exception as ex:  # noqa
    print("transformers qwen4_moe not available, HF cross-check skipped:", ex)
    sys.exit(0)
hcfg = hfc.Qwen4MoeTextConfig(**{k: v for k, v in cfg.items() if k not in ("model_type",)})
hcfg._attn_implementation = "eager"
m = hfm.Qwen4MoeForCausalLM(hcfg).float().eval()
sd = {}
for n, t in W.items():
    if ".mlp.experts." in n or n.startswith("mtp."):
        continue
    sd[n.replace("model.language_model.", "model.")] = t
for l in range(NL):
    pre = f"model.language_model.layers.{l}.mlp.experts."
    gu = torch.stack([torch.cat([W[f"{pre}{e}.gate_proj.weight"], W[f"{pre}{e}.up_proj.weight"]], 0) for e in range(c.num_experts)])
    dn = torch.stack([W[f"{pre}{e}.down_proj.weight"] for e in range(c.num_experts)])
    sd[f"model.layers.{l}.mlp.experts.gate_up_proj"] = gu
    sd[f"model.layers.{l}.mlp.experts.down_proj"] = dn
emb = m.model.layers[PLE_LAYER].ple.ple_embedding
sd[f"model.layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.weight"] = PLE_TABLE[: emb.ngram_embedding.weight.shape[0]]
missing, unexpected = m.load_state_dict(sd, strict=False)
missing = [k for k in missing if "layer_multipliers" not in k and "heads_" not in k]
print("HF missing:", missing, "unexpected:", unexpected)
layer_out = {}
for _l, _layer in enumerate(m.model.layers):
    _layer.register_forward_hook(lambda mod, inp, out, _l=_l: layer_out.__setitem__(_l, (out[0] if isinstance(out, tuple) else out).detach()))
with torch.no_grad():
    hl = m(input_ids=torch.tensor([prompt]), use_cache=False).logits[0]
for _l in range(NL):
    _a, _b = layer_out[_l][0].reshape(len(prompt), -1), outs[_l]
    print(f"  HF vs transcription layer {_l}: rel err {((_a - _b).norm() / _b.norm()).item():.3e}")
err = ((hl - logits).norm() / logits.norm()).item()
agree = (hl.argmax(-1) == logits.argmax(-1)).float().mean().item()
print(f"HF vs transcription: rel err {err:.3e}, argmax agree {agree:.3f}")
# hard gate: the goldens are only trusted if the transcription reproduces HF (fp32)
if missing or unexpected or err > 1e-3 or agree < 1.0:
    print("FAIL: transcription does not match HF modeling_qwen4_moe.py")
    sys.exit(1)
print("HF cross-check PASSED")
