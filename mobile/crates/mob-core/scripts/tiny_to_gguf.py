"""Convert the PC engine's HF-verified tiny qwen4_moe checkpoint (crates/moe-core/tests/tiny) into a GGUF with
the same tensor layout as unsloth's `qwen4exp` GGUFs, so mob-core can be checked against the fp32 goldens.

usage: python -I tiny_to_gguf.py TINY_DIR OUT.gguf [--q8]
Layout transforms (verified on the real checkpoint for the MTP/attention/hc tensors, see
mob-gguf/tools_verify_layout.py): norms -> 1+w, hc down_inject = [down; inject], indexer q/k split,
eh_proj = [fc_embedding | fc_hidden] (columns), attn_qkv_gate = [qkv; z], ssm_beta_alpha = [b; a], ssm_a = -exp(A_log),
DeltaNet v-heads reordered grouped -> tiled (llama.cpp convert; verified on the unsloth Q6_K blk 0/1/2/4 tensors).
--q8: store 2-D matrices with >= 32 columns as Q8_0 (exercises the quantized path).
"""
import sys, json, struct
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType as GT, GGUFValueType as VT
from gguf import quants as Q

tiny, out = sys.argv[1], sys.argv[2]
q8 = "--q8" in sys.argv
cfg = json.load(open(tiny + "/config.json"))["text_config"]


def load_st(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for k, m in h.items():
        if k == "__metadata__":
            continue
        s, e = m["data_offsets"]
        f.seek(base + s)
        raw = np.frombuffer(f.read(e - s), dtype=np.uint8)
        dt = m["dtype"]
        if dt == "BF16":
            a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            a = raw.view(np.float32)
        elif dt == "F8_E4M3":
            u = raw.astype(np.int32)
            sg = np.where(u & 0x80, -1.0, 1.0)
            ex = (u >> 3) & 0xF
            mt = u & 7
            a = (np.where(ex == 0, mt / 8.0 * 2.0 ** -6, (1 + mt / 8.0) * 2.0 ** (ex - 7.0)) * sg).astype(np.float32)
        elif dt == "I64":
            a = raw.view(np.int64)
        elif dt == "I32":
            a = raw.view(np.int32)
        else:
            raise Exception(dt)
        out[k] = a.reshape(m["shape"])
    return out


W = load_st(tiny + "/model.safetensors")
P = "model.language_model."
H = cfg["hidden_size"]
NL = cfg["num_hidden_layers"]


def fp8deq(name):
    q = W[name]
    s = W[name + "_scale_inv"]
    return (q * np.kron(s, np.ones((128, 128), np.float32))[: q.shape[0], : q.shape[1]]).astype(np.float32)


w = GGUFWriter(out, "qwen4exp")
A = "qwen4exp."
w.add_uint32(A + "block_count", NL + 1)
w.add_uint32(A + "context_length", 4096)
w.add_uint32(A + "embedding_length", H)
w.add_uint32(A + "attention.head_count", cfg["num_attention_heads"])
w.add_uint32(A + "attention.head_count_kv", cfg["num_key_value_heads"])
w.add_float32(A + "rope.freq_base", float(cfg["rope_parameters"]["rope_theta"]))
w.add_float32(A + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
w.add_uint32(A + "expert_count", cfg["num_experts"])
w.add_uint32(A + "expert_used_count", cfg["num_experts_per_tok"])
w.add_uint32(A + "attention.key_length", cfg["head_dim"])
w.add_uint32(A + "attention.value_length", cfg["head_dim"])
w.add_uint32(A + "expert_feed_forward_length", cfg["moe_intermediate_size"])
w.add_uint32(A + "expert_shared_feed_forward_length", cfg["shared_expert_intermediate_size"])
w.add_uint32(A + "nextn_predict_layers", 1)
w.add_uint32(A + "ssm.conv_kernel", cfg["linear_conv_kernel_dim"])
w.add_uint32(A + "ssm.state_size", cfg["linear_key_head_dim"])
w.add_uint32(A + "ssm.group_count", cfg["linear_num_key_heads"])
w.add_uint32(A + "ssm.time_step_rank", cfg["linear_num_value_heads"])
w.add_uint32(A + "ssm.inner_size", cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"])
rec = [t == "linear_attention" for t in cfg["layer_types"]] + [False]
w.add_array(A + "attention.recurrent_layers", rec)
w.add_uint32(A + "full_attention_interval", 4)
w.add_uint32(A + "rope.dimension_count", int(cfg["head_dim"] * cfg["partial_rotary_factor"]))
w.add_uint32(A + "hyper_connection.count", cfg["hc_count"])
w.add_uint32(A + "hyper_connection.low_rank", cfg["hc_lowrank"])
w.add_uint32(A + "attention.indexer.head_count", cfg["indexer_n_heads"])
w.add_uint32(A + "attention.indexer.key_length", cfg["indexer_head_dim"])
w.add_uint32(A + "attention.indexer.top_k", cfg["indexer_budget"])
w.add_array(A + "attention.compress_ratios", [0 if r else cfg["indexer_compress_ratio"] for r in rec])
ple_layers = [i - 1 for i in cfg["ple_layer_ids"]]
w.add_array(A + "ple.layers", ple_layers)
w.add_uint32(A + "ple.ngram_size", cfg["ngram_size"])
w.add_uint32(A + "ple.heads_per_ngram", cfg["heads_per_ngram"])
w.add_uint32(A + "ple.conv_kernel", cfg["ple_conv_kernel_size"])
w.add_uint32(A + "ple.eos_token_id", cfg["eos_token_id"])
nheads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
w.add_uint32(A + "embedding_length_per_layer_input", cfg["ple_embed_dim"] // nheads)
pe = f"{P}layers.{ple_layers[0]}.ple.ple_embedding."
w.add_key_value(A + "ple.layer_multipliers", [int(v) for v in W[pe + "layer_multipliers"]], VT.ARRAY, VT.INT64)
w.add_key_value(A + "ple.head_offsets", [int(v) for v in W[pe + "ngram_heads_offsets"]], VT.ARRAY, VT.INT64)
w.add_key_value(A + "ple.head_vocab_sizes", [int(v) for v in W[pe + "ngram_heads_vocab_sizes"]], VT.ARRAY, VT.INT64)
w.add_uint32("tokenizer.ggml.eos_token_id", cfg["eos_token_id"])


def put(name, a):
    a = np.ascontiguousarray(a.astype(np.float32))
    if q8 and a.ndim >= 2 and a.shape[-1] % 32 == 0 and "norm" not in name and "conv1d" not in name and "ssm_" not in name.split(".")[-2]:
        qa = Q.quantize(a, GT.Q8_0)
        w.add_tensor(name, qa, raw_shape=qa.shape, raw_dtype=GT.Q8_0)
    else:
        w.add_tensor(name, a)


def hc(dst, src, inject=True):
    put(dst + "_norm.weight", 1.0 + W[src + "hc_norm.weight"])
    d = W[src + "input_mix_weight_down.weight"]
    if inject:
        put(dst + "_down_inject.weight", np.concatenate([d, W[src + "block_inject_weight.weight"]], 0))
    else:
        put(dst + "_down.weight", d)
    put(dst + "_up.weight", W[src + "input_mix_weight_up.weight"])


def moe(dst, src):
    put(dst + "ffn_gate_inp.weight", W[src + "mlp.gate.weight"])
    put(dst + "ffn_gate_inp_shexp.weight", W[src + "mlp.shared_expert_gate.weight"].reshape(-1))
    for a, b in [("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")]:
        put(dst + f"ffn_{a}_shexp.weight", W[src + f"mlp.shared_expert.{b}.weight"])
        st = np.stack([fp8deq(src + f"mlp.experts.{e}.{b}.weight") for e in range(cfg["num_experts"])])
        put(dst + f"ffn_{a}_exps.weight", st)


def attn(dst, src):
    s = src + "self_attn."
    put(dst + "attn_q.weight", W[s + "q_proj.weight"])
    put(dst + "attn_k.weight", W[s + "k_proj.weight"])
    put(dst + "attn_v.weight", W[s + "v_proj.weight"])
    put(dst + "attn_output.weight", W[s + "o_proj.weight"])
    put(dst + "attn_q_norm.weight", 1.0 + W[s + "q_norm.weight"])
    put(dst + "attn_k_norm.weight", 1.0 + W[s + "k_norm.weight"])
    qk = W[s + "indexer.index_qk_proj.weight"]
    nq = cfg["indexer_n_heads"] * cfg["indexer_head_dim"]
    put(dst + "indexer.q_proj.weight", qk[:nq])
    put(dst + "indexer.k_proj.weight", qk[nq:])
    put(dst + "indexer.q_norm.weight", 1.0 + W[s + "indexer.q_layernorm.weight"])
    put(dst + "indexer.k_norm.weight", 1.0 + W[s + "indexer.k_layernorm.weight"])


put("token_embd.weight", W[P + "embed_tokens.weight"])
put("output.weight", W["lm_head.weight"])
hc("output_hc", P + "hyper_connection_mixer.", inject=False)
for l in range(NL):
    src = f"{P}layers.{l}."
    dst = f"blk.{l}."
    hc(dst + "hc_attn", src + "attn_hyper_connection.")
    hc(dst + "hc_ffn", src + "mlp_hyper_connection.")
    moe(dst, src)
    if cfg["layer_types"][l] == "linear_attention":
        s = src + "linear_attn."
        # llama.cpp-convert v-head order (as in unsloth GGUFs): tiled j = r*nk + k  <-  HF grouped h = k*rep + r
        nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        rep, dk, dv = nv // nk, cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        inv = np.array([(j % nk) * rep + j // nk for j in range(nv)])  # tiled pos j -> HF head
        vrows = np.concatenate([inv[j] * dv + np.arange(dv) for j in range(nv)])
        def vperm_rows(m, off):  # permute the v-head blocks of rows starting at `off`
            return np.concatenate([m[:off], m[off:][vrows]], 0)
        qkv = vperm_rows(W[s + "in_proj_qkv.weight"], 2 * nk * dk)
        z = W[s + "in_proj_z.weight"][vrows]
        W[s + "in_proj_qkv.weight"] = qkv
        W[s + "in_proj_z.weight"] = z
        W[s + "in_proj_b.weight"] = W[s + "in_proj_b.weight"][inv]
        W[s + "in_proj_a.weight"] = W[s + "in_proj_a.weight"][inv]
        W[s + "A_log"] = W[s + "A_log"][inv]
        W[s + "dt_bias"] = W[s + "dt_bias"][inv]
        cw = W[s + "conv1d.weight"]
        W[s + "conv1d.weight"] = vperm_rows(cw.reshape(cw.shape[0], -1), 2 * nk * dk)
        W[s + "out_proj.weight"] = W[s + "out_proj.weight"][:, vrows]
        put(dst + "attn_qkv_gate.weight", np.concatenate([W[s + "in_proj_qkv.weight"], W[s + "in_proj_z.weight"]], 0))
        put(dst + "ssm_beta_alpha.weight", np.concatenate([W[s + "in_proj_b.weight"], W[s + "in_proj_a.weight"]], 0))
        c = W[s + "conv1d.weight"]
        put(dst + "ssm_conv1d.weight", c.reshape(c.shape[0], -1))
        put(dst + "ssm_a", -np.exp(W[s + "A_log"]))
        put(dst + "ssm_dt.bias", W[s + "dt_bias"])
        put(dst + "ssm_norm.weight", W[s + "norm.weight"])
        put(dst + "ssm_out.weight", W[s + "out_proj.weight"])
    else:
        attn(dst, src)
    if l in ple_layers:
        pp = src + "ple."
        put(dst + "ple_key.weight", W[pp + "key_proj.weight"])
        put(dst + "ple_value.weight", W[pp + "value_proj.weight"])
        c = W[pp + "conv1d.weight"]
        put(dst + "ple_conv1d.weight", c.reshape(c.shape[0], -1))
        for n in ("norm_conv", "norm_key", "norm_query"):
            put(dst + f"ple_{n}.weight", 1.0 + W[pp + n + ".weight"])
        shards = sorted([k for k in W if k.startswith(pe + "ngram_embedding.shard_")], key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        table = np.concatenate([W[k] for k in shards], 0) * W[pe + "ngram_embedding.weight_scale"].astype(np.float32)[0]
        put("per_layer_token_embd.weight", table)
# MTP = blk.NL
dst = f"blk.{NL}."
hc(dst + "hc_attn", "mtp.layers.0.attn_hyper_connection.")
hc(dst + "hc_ffn", "mtp.layers.0.mlp_hyper_connection.")
moe(dst, "mtp.layers.0.")
attn(dst, "mtp.layers.0.")
put(dst + "nextn.eh_proj.weight", np.concatenate([W["mtp.fc_embedding.weight"], W["mtp.fc_hidden.weight"]], 1))
put(dst + "nextn.enorm.weight", 1.0 + W["mtp.pre_fc_norm_embedding.weight"])
put(dst + "nextn.hnorm.weight", 1.0 + W["mtp.pre_fc_norm_hidden.weight"])
hc(dst + "nextn.hc_head", "mtp.hyper_connection_mixer.", inject=False)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out)
