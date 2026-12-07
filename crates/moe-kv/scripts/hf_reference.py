"""Run the REAL HuggingFace Qwen4MoeTextAttention (+ Qwen4MoeTextQSAIndexer, DynamicCache, compression
mask, rotary embedding) on random weights and dump everything the Rust parity test needs.

Usage (venv with transformers qwen4_moe + torch):
    python scripts/hf_reference.py --out bundle.bin --n 1024 --decode 4 --budget 64 [--chunk 0] [--seed 1]
    python scripts/hf_reference.py --out yarn.bin --yarn-only

Bundle format: u64 LE header length, JSON header {"meta": {...}, "tensors": {name: {dtype, shape, offset}}},
then raw little-endian data (offsets relative to the start of the data section).
Weights use the checkpoint tensor names (model.language_model.layers.{L}.self_attn.*), BF16.
"""
import argparse, json, math, os, struct, sys, time

import torch
from transformers.models.qwen4_moe import configuration_qwen4_moe as cq
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
from transformers.masking_utils import create_compression_mask
from transformers.cache_utils import DynamicCache
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "..", "testdata", "config.json")


def text_config(budget=None, rope_parameters=None, max_pos=None):
    raw = json.load(open(CFG))["text_config"]
    if budget is not None:
        raw["indexer_budget"] = budget
    if rope_parameters is not None:
        raw["rope_parameters"] = rope_parameters
    if max_pos is not None:
        raw["max_position_embeddings"] = max_pos
    cfg = cq.Qwen4MoeTextConfig(**raw)
    cfg._attn_implementation = "eager"
    return cfg


class Bundle:
    def __init__(self):
        self.t, self.meta, self.blobs, self.off = {}, {}, [], 0

    def add(self, name, x):
        x = x.detach().contiguous().cpu()
        if x.dtype == torch.bfloat16:
            dt, b = "bf16", x.view(torch.int16).numpy().tobytes()
        elif x.dtype == torch.float32:
            dt, b = "f32", x.numpy().tobytes()
        elif x.dtype in (torch.int32, torch.int64):
            dt, b = "i32", x.to(torch.int32).numpy().tobytes()
        else:
            raise ValueError(x.dtype)
        self.t[name] = {"dtype": dt, "shape": list(x.shape), "offset": self.off}
        self.blobs.append(b)
        self.off += len(b)

    def write(self, path):
        h = json.dumps({"meta": self.meta, "tensors": self.t}).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h)))
            f.write(h)
            for b in self.blobs:
                f.write(b)


def rotary(cfg, x, pos):
    """pos: list of text positions, or a (3, len) LongTensor of MRoPE (t, h, w) positions."""
    rot = mq.Qwen4MoeTextRotaryEmbedding(cfg)
    if isinstance(pos, torch.Tensor) and pos.ndim == 2:
        p = pos.view(3, 1, -1)
    else:
        p = torch.as_tensor(pos, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    return rot(x, p)


def mrope_positions(T, seed):
    """(3, T) MRoPE positions for a text / image / text / image / text layout, built exactly like
    Qwen4MoeModel.get_rope_index: text runs advance by their length, an image of merged grid (1, H, W) gets
    HF's get_vision_position_ids(current_pos, grid) and advances current_pos by max(H, W)."""
    g = torch.Generator().manual_seed(seed)
    parts, cur, used = [], 0, 0
    plan = []
    # two images with non-square grids, placed so they straddle prefill-chunk and group boundaries
    for (txt, H, W) in [(T // 5 + 1, 18, 25), (T // 6 + 3, 31, 14)]:
        plan.append(("t", txt)); plan.append(("i", (H, W)))
    for kind, v in plan:
        if used >= T:
            break
        if kind == "t":
            n = min(v, T - used)
            parts.append(torch.arange(n).view(1, -1).expand(3, -1) + cur)
            cur += n; used += n
        else:
            H, W = v
            vp = mq.Qwen4MoeModel.get_vision_position_ids(None, cur, torch.tensor([1, H, W]))
            n = min(vp.shape[1], T - used)
            parts.append(vp[:, :n])
            cur += max(H, W); used += n
    if used < T:
        parts.append(torch.arange(T - used).view(1, -1).expand(3, -1) + cur)
    return torch.cat(parts, 1).long()


def run_attention(attn, cfg, x, n, ndec, chunk, rpos=None):
    """Prefill x[:n] (whole or in chunks) then decode x[n:n+ndec] one token at a time with HF's cache.
    Returns outputs [n+ndec, H] (f32) and per-row selected token indices [n+ndec, budget+3]."""
    sels = []
    hook = attn.indexer.register_forward_hook(lambda m, i, o: sels.append(o.detach().clone()))
    cache = DynamicCache(config=cfg)
    outs = []
    steps = []
    if chunk and chunk < n:
        steps += [(s, min(n, s + chunk)) for s in range(0, n, chunk)]
    else:
        steps.append((0, n))
    steps += [(p, p + 1) for p in range(n, n + ndec)]
    with torch.no_grad():
        for s, e in steps:
            xs = x[:, s:e]
            mask = create_compression_mask(config=cfg, inputs_embeds=xs, attention_mask=None, cache=cache)
            pe = rotary(cfg, xs, rpos[:, s:e] if rpos is not None else list(range(s, e)))
            o, _ = attn(xs, pe, attention_mask=mask, cache=cache)
            outs.append(o[0].float())
    hook.remove()
    sel = torch.cat([t.reshape(-1, t.shape[-1]) for t in sels], 0)
    return torch.cat(outs, 0), sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--decode", type=int, default=4)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=0, help="prefill chunk size (0 = whole prefill)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--f32", type=int, default=1, help="also run the module in float32")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--yarn-only", action="store_true")
    ap.add_argument("--mrope", action="store_true", help="multimodal (t,h,w) position_ids with two images")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    B = Bundle()
    B.meta["transformers"] = __import__("transformers").__version__
    B.meta["torch"] = torch.__version__

    # ---- YaRN: HF rope init + rotary forward (cos/sin as the attention sees them, bf16) ----
    yp = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1048576, "rope_theta": 10000000,
          "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": True}
    ycfg = text_config(rope_parameters=yp, max_pos=4 * 1048576)
    inv, scaling = ROPE_INIT_FUNCTIONS["yarn"](ycfg)
    B.add("yarn.inv_freq", inv.float())
    B.meta["yarn.attention_scaling"] = float(scaling)
    pos = [0, 1, 2, 3, 4, 100, 4095, 65537, 1048575, 1048576, 2000003, 4194303]
    B.add("yarn.pos", torch.tensor(pos, dtype=torch.int32))
    cs, sn = rotary(ycfg, torch.zeros(1, 1, 8, dtype=torch.bfloat16), pos)
    B.add("yarn.cos", cs[0])
    B.add("yarn.sin", sn[0])
    dcfg = text_config()
    inv0, sc0 = mq.Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(dcfg)
    B.add("default.inv_freq", inv0.float())
    cs, sn = rotary(dcfg, torch.zeros(1, 1, 8, dtype=torch.bfloat16), pos)
    B.add("default.cos", cs[0])
    B.add("default.sin", sn[0])
    if a.yarn_only:
        B.write(a.out)
        return

    # ---- attention layer with random weights ----
    cfg = text_config(budget=a.budget)
    assert cfg.layer_types[a.layer] == "indexed_attention", cfg.layer_types[a.layer]
    torch.manual_seed(a.seed)
    attn = mq.Qwen4MoeTextAttention(cfg, a.layer).eval()
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if p.ndim == 2:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[1]))
            else:  # (1 + w) RMSNorm weights
                p.copy_(torch.randn_like(p) * 0.2)
    attn = attn.to(torch.bfloat16)
    prefix = f"model.language_model.layers.{a.layer}.self_attn."
    for name, p in attn.named_parameters():
        B.add(prefix + name, p.data)
    T = a.n + a.decode
    x = torch.randn(1, T, cfg.hidden_size).to(torch.bfloat16)
    B.add("x", x[0])
    rpos = None
    if a.mrope:
        rpos = mrope_positions(T, a.seed)
        B.add("rope_pos", rpos.t().contiguous().to(torch.int32))
    B.meta.update({"n": a.n, "decode": a.decode, "budget": a.budget, "chunk": a.chunk, "layer": a.layer,
                   "seed": a.seed, "prefix": prefix})

    t0 = time.time()
    out, sel = run_attention(attn, cfg, x, a.n, a.decode, a.chunk, rpos)
    B.meta["secs_bf16"] = time.time() - t0
    B.add("out_bf16", out)
    B.add("sel_bf16", sel)
    if a.f32:
        attn32 = attn.float()
        t0 = time.time()
        out32, sel32 = run_attention(attn32, cfg, x.float(), a.n, a.decode, a.chunk, rpos)
        B.meta["secs_f32"] = time.time() - t0
        B.add("out_f32", out32)
        B.add("sel_f32", sel32)
    B.write(a.out)
    print(json.dumps(B.meta))


if __name__ == "__main__":
    main()
