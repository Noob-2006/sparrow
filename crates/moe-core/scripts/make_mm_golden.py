"""Multimodal golden for the tiny qwen4_moe model, computed by HF transformers itself (float32, eager).

usage: python -I make_mm_golden.py TINY_DIR      (TINY_DIR made by make_tiny.py; writes TINY_DIR/mm_golden.safetensors)

A 20-token prompt whose tokens 5..10 are an "image" (placeholder id 9): their input embeddings are replaced by
random vectors (bf16 values), and positions are 3-D MRoPE positions as HF get_rope_index builds them for a
(t, h, w) = (1, 2, 3) merged grid: text 0..4, image t=5, h=5+i, w=5+j, text resumes at 8 (delta = -3).
HF runs Qwen4MoeForCausalLM(inputs_embeds, ple_input_ids = the token ids incl. placeholders, position_ids [3,1,T]).
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe import configuration_qwen4_moe as hfc
from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm

D = sys.argv[1]
cfg = json.load(open(os.path.join(D, "config.json")))["text_config"]
st = load_file(os.path.join(D, "model.safetensors"))
NL, NE = cfg["num_hidden_layers"], cfg["num_experts"]


def dequant(q, s):
    out = q.float()
    r, c = out.shape
    for i in range(0, r, 128):
        for j in range(0, c, 128):
            out[i:i + 128, j:j + 128] *= s[i // 128, j // 128]
    return out


W = {}
for n, t in st.items():
    if n.endswith("_scale_inv") or ".ple_embedding." in n:
        continue
    if t.dtype == torch.float8_e4m3fn:
        W[n] = dequant(t, st[n + "_scale_inv"])
    else:
        W[n] = t.float()

hcfg = hfc.Qwen4MoeTextConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
hcfg._attn_implementation = "eager"
torch.manual_seed(0)
m = hfm.Qwen4MoeForCausalLM(hcfg).float().eval()
sd = {}
for n, t in W.items():
    if ".mlp.experts." in n or n.startswith("mtp."):
        continue
    sd[n.replace("model.language_model.", "model.")] = t
for l in range(NL):
    pre = f"model.language_model.layers.{l}.mlp.experts."
    sd[f"model.layers.{l}.mlp.experts.gate_up_proj"] = torch.stack(
        [torch.cat([W[f"{pre}{e}.gate_proj.weight"], W[f"{pre}{e}.up_proj.weight"]], 0) for e in range(NE)])
    sd[f"model.layers.{l}.mlp.experts.down_proj"] = torch.stack([W[f"{pre}{e}.down_proj.weight"] for e in range(NE)])
ple_l = cfg["ple_layer_ids"][0] - 1
pe = f"model.language_model.layers.{ple_l}.ple.ple_embedding."
shards = sorted([n for n in st if n.startswith(pe + "ngram_embedding.shard_")], key=lambda n: int(n.split("shard_")[1].split(".")[0]))
table = torch.cat([st[n].float() for n in shards], 0) * st[pe + "ngram_embedding.weight_scale"].float()
emb = m.model.layers[ple_l].ple.ple_embedding
sd[f"model.layers.{ple_l}.ple.ple_embedding.ngram_embedding.weight"] = table[: emb.ngram_embedding.weight.shape[0]]
missing, unexpected = m.load_state_dict(sd, strict=False)
missing = [k for k in missing if "layer_multipliers" not in k and "heads_" not in k]
if missing or unexpected:
    print("FAIL: state dict mismatch", missing, unexpected)
    sys.exit(1)

H = cfg["hidden_size"]
IMG = 9
prompt = [7, 99, 23, 401, 55] + [IMG] * 6 + [3, 12, 87, 300, 256, 1, 499, 42, 17]
T = len(prompt)
img0, gh, gw = 5, 2, 3
pos = []
for i in range(img0):
    pos.append([i, i, i])
for i in range(gh):
    for j in range(gw):
        pos.append([img0, img0 + i, img0 + j])
nxt = max(max(p) for p in pos) + 1
for k in range(T - len(pos)):
    pos.append([nxt + k] * 3)
pos = torch.tensor(pos, dtype=torch.long)  # [T, 3]
delta = int(pos.max()) + 1 - T

g = torch.Generator().manual_seed(5)
img_emb = (torch.randn(gh * gw, H, generator=g)).to(torch.bfloat16).float()
ids = torch.tensor([prompt])
E = m.model.embed_tokens(ids).detach().clone()
E[0, img0:img0 + gh * gw] = img_emb
with torch.no_grad():
    logits = m(inputs_embeds=E, ple_input_ids=ids, position_ids=pos.T[:, None, :], use_cache=False).logits[0]
    # sanity: text-only positions differ (the MRoPE path is exercised)
    lt = m(inputs_embeds=E, ple_input_ids=ids, use_cache=False).logits[0]
d = ((lt - logits).norm() / logits.norm()).item()
print(f"mm golden: T={T} delta={delta}; text-position logits differ by rel {d:.3e}")
save_file({"prompt": torch.tensor(prompt, dtype=torch.int32), "rope_pos": pos.to(torch.int64).contiguous(),
           "img_offset": torch.tensor([img0], dtype=torch.int32), "img_embeds": img_emb.contiguous(),
           "delta": torch.tensor([delta], dtype=torch.int64), "logits": logits.contiguous()},
          os.path.join(D, "mm_golden.safetensors"))
print("wrote", os.path.join(D, "mm_golden.safetensors"))
