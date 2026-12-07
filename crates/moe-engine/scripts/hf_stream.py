"""Layer-streamed HF reference for the REAL Qwen4-35B-A3B-FP8 checkpoint (no full-model RAM needed).

Runs the installed transformers `qwen4_moe` modules (Qwen4MoeTextDecoderLayer, rotary, compression masks,
hyper-connection mixer) one decoder layer at a time: each layer is built on the meta device, its weights
are read from the safetensors shards (routed experts FP8 -> dequantized with the 128x128 block scales,
everything else BF16), it runs over the whole token sequence (one prefill, no cache), and is freed.
The PLE n-gram table (20 GB) is never materialized: a gather module reads only the needed rows.

Usage:
  python -I hf_stream.py --model %MOE_MODEL_DIR% --ids ids.json --out ref [--device cuda]
         [--dtype bf16|f32] [--rows 64] [--sel-rows 1] [--layers 40]
ids.json: {"ids": [...]} or a plain list. Writes <out>.bin (f32 logits of the last --rows positions),
<out>.json (ids, rows, per-row top-5, indexer selections of the last --sel-rows rows per full-attn layer).
"""
import argparse, json, math, os, sys, time

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.models.qwen4_moe import configuration_qwen4_moe as cq
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

P = "model.language_model."

# indexer selections (token indices) captured from HF's own select_compression_indices
CAP = []
_orig_select = mq.select_compression_indices


def _select_capture(*args, **kw):
    r = _orig_select(*args, **kw)
    CAP.append(r)
    return r


mq.select_compression_indices = _select_capture


class Shards:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.d, f), framework="pt")
        return self.h[f].get_tensor(name)

    def slice(self, name):
        f = self.map[name]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.d, f), framework="pt")
        return self.h[f].get_slice(name)

    def has(self, name):
        return name in self.map


def dequant(w8, s):
    w = w8.float()
    s = s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[: w.shape[0], : w.shape[1]]
    return w * s


class RowGather(nn.Module):
    """Stands in for ngram_embedding (nn.Embedding over 128 FP8 shards): gathers only the rows asked for."""

    def __init__(self, sh, prefix, dtype):
        super().__init__()
        self.sh, self.prefix, self.dtype = sh, prefix, dtype
        self.slices = []
        i = 0
        while sh.has(f"{prefix}shard_{i}.weight"):
            self.slices.append(sh.slice(f"{prefix}shard_{i}.weight"))
            i += 1
        self.rows = self.slices[0].get_shape()[0]
        self.scale = sh.get(f"{prefix}weight_scale").float().reshape(-1)[0].item() if sh.has(f"{prefix}weight_scale") else 1.0
        self.weight = torch.empty(0, device="cpu")  # device probe used by HF

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().tolist()
        out = torch.empty(len(flat), 128, dtype=torch.float32)
        cache = {}
        for j, r in enumerate(flat):
            if r not in cache:
                s, o = divmod(r, self.rows)
                cache[r] = self.slices[s][o : o + 1].float()[0] * self.scale
            out[j] = cache[r]
        return out.to(self.dtype).reshape(*ids.shape, 128)


def load_layer(cfg, L, sh, dev, dtype):
    with torch.device("meta"):
        layer = mq.Qwen4MoeTextDecoderLayer(cfg, L)
    pre = f"{P}layers.{L}."
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = RowGather(sh, pre + "ple.ple_embedding.ngram_embedding.", dtype)
    sd = {}
    for name, p in list(layer.named_parameters()) + list(layer.named_buffers()):
        if name.startswith("ple.ple_embedding.ngram_embedding"):
            continue
        if name == "mlp.experts.gate_up_proj":
            E = cfg.num_experts
            t = torch.empty(E, 2 * cfg.moe_intermediate_size, cfg.hidden_size, dtype=dtype)
            for e in range(E):
                g = dequant(sh.get(f"{pre}mlp.experts.{e}.gate_proj.weight"), sh.get(f"{pre}mlp.experts.{e}.gate_proj.weight_scale_inv"))
                u = dequant(sh.get(f"{pre}mlp.experts.{e}.up_proj.weight"), sh.get(f"{pre}mlp.experts.{e}.up_proj.weight_scale_inv"))
                t[e] = torch.cat([g, u], 0).to(dtype)
            sd[name] = t
        elif name == "mlp.experts.down_proj":
            E = cfg.num_experts
            t = torch.empty(E, cfg.hidden_size, cfg.moe_intermediate_size, dtype=dtype)
            for e in range(E):
                t[e] = dequant(sh.get(f"{pre}mlp.experts.{e}.down_proj.weight"), sh.get(f"{pre}mlp.experts.{e}.down_proj.weight_scale_inv")).to(dtype)
            sd[name] = t
        else:
            x = sh.get(pre + name)
            sd[name] = x if x.dtype in (torch.int64, torch.int32) else x.to(dtype)
    layer = layer.to_empty(device=dev).to(dtype)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = RowGather(sh, pre + "ple.ple_embedding.ngram_embedding.", dtype)
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("ple.ple_embedding.ngram_embedding")]
    if missing or unexpected:
        raise RuntimeError(f"layer {L}: missing {missing} unexpected {unexpected}")
    # float32 state for A_log / dt_bias like HF (mamba_ssm_dtype only affects the state)
    return layer.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MOE_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models", "Qwen4-35B-A3B-FP8")))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--sel-rows", type=int, default=1)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    dev = torch.device(a.device)
    raw = json.load(open(os.path.join(a.model, "config.json")))["text_config"]
    cfg = cq.Qwen4MoeTextConfig(**raw)
    cfg._attn_implementation = "eager"
    j = json.load(open(a.ids))
    ids = j["ids"] if isinstance(j, dict) else j
    T = len(ids)
    sh = Shards(a.model)
    t0 = time.time()
    input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    emb = sh.slice(P + "embed_tokens.weight")
    x = torch.stack([emb[i : i + 1][0] for i in ids]).to(dtype).unsqueeze(0).to(dev)
    with torch.no_grad():
        pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 1, -1)
        rot = mq.Qwen4MoeTextRotaryEmbedding(config=cfg).to(dev)
        pe = rot(x, pos)
        mk = {"config": cfg, "inputs_embeds": x, "attention_mask": None, "cache": None}
        amask = create_compression_mask(**mk)
        cmask = create_recurrent_attention_mask(**mk)
        ple_ids = input_ids
        if cmask is not None:
            ple_ids = torch.where(cmask.bool(), input_ids, cfg.eos_token_id if not isinstance(cfg.eos_token_id, list) else cfg.eos_token_id[0])
        h = x.repeat(1, 1, cfg.hc_count)
        sels = {}
        nl = a.layers or cfg.num_hidden_layers
        for L in range(nl):
            tl = time.time()
            layer = load_layer(cfg, L, sh, dev, dtype)
            tload = time.time() - tl
            CAP.clear()
            h = layer(h, position_embeddings=pe, attention_mask=amask, conv_mask=cmask, cache=None, ple_input_ids=ple_ids)
            if CAP:
                sels[L] = CAP[-1][0, -a.sel_rows :].cpu().tolist()
            del layer
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            print(f"layer {L}: load {tload:.1f}s run {time.time() - tl - tload:.1f}s |h| {h.float().norm().item():.1f}", flush=True)
        with torch.device("meta"):
            mixer = mq.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        msd = {n: sh.get(P + "hyper_connection_mixer." + n).to(dtype) for n, _ in mixer.named_parameters()}
        mixer = mixer.to_empty(device=dev).to(dtype)
        mixer.load_state_dict(msd)
        hl = mixer(h[:, -a.rows :])
        W = sh.get("lm_head.weight").to(dtype).to(dev)
        logits = (hl @ W.T).float()[0].cpu()
    logits.numpy().tofile(a.out + ".bin")
    top = []
    for r in range(logits.shape[0]):
        v, i = logits[r].topk(5)
        top.append([[int(k), round(float(s), 3)] for s, k in zip(v, i)])
    json.dump({"ids": ids, "rows": logits.shape[0], "vocab": logits.shape[1], "top5": top, "sel": {str(k): v for k, v in sels.items()}, "seconds": time.time() - t0, "dtype": a.dtype, "device": a.device}, open(a.out + ".json", "w"))
    print(f"done in {time.time() - t0:.0f}s; last-row top5 {top[-1]}")


if __name__ == "__main__":
    main()
