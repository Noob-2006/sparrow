"""HF reference fixtures for moe-vision (preprocessing, vision tower, MRoPE layout).

Usage (project venv, isolated mode; the hfshim dir provides Pillow/torchvision stand-ins, see hfshim/README.txt):
    .venv\\Scripts\\python.exe -I crates\\moe-vision\\scripts\\hf_reference.py pre|vit|rope|all [MODEL_DIR]

Writes crates/moe-vision/tests/data/{pre.safetensors, smart_resize.json, vit.safetensors, rope.json}.
Everything runs the installed transformers code: Qwen2VLImageProcessor, Qwen3VLVideoProcessor,
Qwen4MoeVisionModel, Qwen4MoeModel.get_rope_index, and the checkpoint's processing_qwen4.Qwen4VLProcessor
replace_*_token / _expand_pad_ids / create_mm_token_type_ids (called unbound on a small namespace, because
the full ProcessorMixin needs the tiktoken-based tokenizer, which is not installed). Chat rendering uses the
checkpoint's encoding_qwen4.Qwen4ChatEncoder; tokenization uses tokenizer-compat/tokenizer.json via the
`tokenizers` library (the same file moe-serve's HfCodec loads).
"""
import importlib.util
import json
import math
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hfshim"))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

DATA = HERE.parent / "tests" / "data"
MODEL = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__import__("os").environ.get("MOE_MODEL_DIR", str(pathlib.Path(__file__).resolve().parents[3] / "models" / "Qwen4-35B-A3B-FP8")))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def processors():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    drop = ("processor_class", "image_processor_type", "video_processor_type", "auto_map")
    ic = {k: v for k, v in json.loads((MODEL / "preprocessor_config.json").read_text()).items() if k not in drop}
    vc = {k: v for k, v in json.loads((MODEL / "video_preprocessor_config.json").read_text()).items() if k not in drop}
    return Qwen2VLImageProcessor(**ic), Qwen3VLVideoProcessor(**vc)


def synth(frames, h, w, seed):
    """Deterministic test content: gradients + sinusoids + noise, uint8 [frames, h, w, 3]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    out = []
    for f in range(frames):
        r = 128 + 100 * np.sin(xx / (7.0 + seed) + f * 0.7) * np.cos(yy / 11.0)
        g = 255 * (xx + yy + 13 * f) / (h + w + 13 * frames)
        b = 128 + 120 * np.sin((xx * yy) / (50.0 + 10 * f))
        img = np.stack([r, g, b], -1) + rng.normal(0, 18, (h, w, 3))
        img[(rng.random((h, w)) < 0.01)] = 255  # some saturated speckles (bicubic overshoot)
        out.append(np.clip(np.round(img), 0, 255).astype(np.uint8))
    return np.stack(out)


def run_image(ip, img):
    out = ip(images=[img], return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"][0]


def run_video(vp, vid, fps=2.0):
    from transformers.video_utils import VideoMetadata

    md = VideoMetadata(total_num_frames=len(vid), fps=fps, width=vid.shape[2], height=vid.shape[1],
                       frames_indices=list(range(len(vid))))
    out = vp(videos=[vid], video_metadata=[md], do_sample_frames=False, return_metadata=True,
             cap_pixels_per_frame=False, return_tensors="pt")
    return out["pixel_values_videos"], out["video_grid_thw"][0], out["video_metadata"][0]


def resized_frames(proc, x, is_video):
    """The resized uint8 frames exactly as the processor computes them (its own resize method)."""
    from transformers.image_utils import SizeDict

    t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()  # [F, 3, H, W]
    size = proc.size if isinstance(proc.size, SizeDict) else SizeDict(**proc.size)
    if is_video:
        r = proc.resize(t[None], size=size, resample=proc.resample, factor=32, temporal_factor=2,
                        cap_pixels_per_frame=False)[0]
    else:
        r = proc.resize(t, size=size, resample=proc.resample, factor=32)
    return r.permute(0, 2, 3, 1).contiguous()


PRE_CASES = [
    # name, frames, h, w, is_video, store pixel values
    ("img_up", 1, 97, 131, False, True),
    ("img_down", 1, 470, 650, False, False),
    ("img_exact", 1, 256, 320, False, False),
    ("img_wide", 1, 33, 1800, False, False),
    ("img_tall", 1, 1500, 211, False, False),
    ("vid3", 3, 70, 90, True, True),
    ("vid5", 5, 200, 300, True, False),
]


def gen_pre():
    ip, vp = processors()
    tensors, meta = {}, []
    for i, (name, f, h, w, is_video, store_pv) in enumerate(PRE_CASES):
        x = synth(f, h, w, seed=i + 1)
        if is_video:
            pv, grid, _ = run_video(vp, x)
        else:
            pv, grid = run_image(ip, x[0])
        rs = resized_frames(vp if is_video else ip, x, is_video)
        tensors[f"{name}.in"] = torch.from_numpy(x)
        tensors[f"{name}.resized"] = rs
        tensors[f"{name}.grid"] = grid.to(torch.int64)
        # cheap fingerprint of the full pixel values (exact patch order check for every case)
        idx = torch.arange(pv.numel(), dtype=torch.float64).reshape(pv.shape) % 9973
        tensors[f"{name}.pv_sum"] = torch.tensor([pv.double().sum().item(), (pv.double() * idx).sum().item()],
                                                 dtype=torch.float64)
        if store_pv:
            tensors[f"{name}.pv"] = pv.contiguous()
        meta.append({"name": name, "frames": f, "h": h, "w": w, "video": is_video, "pv": store_pv})
        print(name, tuple(x.shape), "->", tuple(rs.shape), "grid", grid.tolist(), "pv", tuple(pv.shape))
    save_file(tensors, str(DATA / "pre.safetensors"), metadata={"cases": json.dumps(meta)})

    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as sr_img
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize as sr_vid

    img_sizes = [(1, 1), (5, 7), (31, 33), (64, 64), (97, 131), (255, 256), (256, 256), (240, 272), (1080, 1920),
                 (1920, 1080), (3000, 4000), (5000, 4000), (4097, 4097), (10, 1999), (2, 399), (8191, 2049),
                 (448, 448), (1024, 1024), (720, 1280), (333, 777), (48, 48), (16, 3000)]
    vid_sizes = [(2, 64, 64), (3, 70, 90), (4, 120, 160), (16, 448, 448), (16, 1080, 1920), (64, 1080, 1920),
                 (768, 720, 1280), (5, 200, 300), (2, 1, 1), (9, 31, 47), (100, 10, 2000), (2, 4000, 4000)]
    table = {"image": [], "video": []}
    for h, w in img_sizes:
        try:
            r = list(sr_img(h, w, factor=32, min_pixels=ip.size.shortest_edge, max_pixels=ip.size.longest_edge))
        except ValueError:
            r = None
        table["image"].append({"h": h, "w": w, "out": r})
    for t, h, w in vid_sizes:
        try:
            r = list(sr_vid(t, h, w, temporal_factor=2, factor=32, min_pixels=vp.size.shortest_edge,
                            max_pixels=vp.size.longest_edge))
        except ValueError:
            r = None
        table["video"].append({"t": t, "h": h, "w": w, "out": r})
    (DATA / "smart_resize.json").write_text(json.dumps(table, indent=1))


def vision_model(dtype):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    cfg = AutoConfig.from_pretrained(str(MODEL)).vision_config
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = Qwen4MoeVisionModel(cfg)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({v for k, v in index.items() if k.startswith("model.visual.")})
    sd = {}
    for s in shards:
        with safe_open(str(MODEL / s), "pt") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    sd[k[len("model.visual."):]] = f.get_tensor(k).to(dtype)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected
    assert all("inv_freq" in k for k in missing), missing
    m.rotary_emb.inv_freq = m.rotary_emb.compute_axial_rope_parameters(cfg)[0]
    m.rotary_emb.original_inv_freq = m.rotary_emb.inv_freq.clone()
    return m.eval()


def gen_vit():
    ip, vp = processors()
    img = synth(1, 97, 131, seed=1)[0]
    vid = synth(4, 128, 160, seed=7)
    pv_i, g_i = run_image(ip, img)
    pv_v, g_v, _ = run_video(vp, vid)
    big = synth(1, 500, 600, seed=11)[0]
    pv_b, g_b = run_image(ip, big)
    out = {"big.in": torch.from_numpy(big[None].copy()), "big.grid": g_b.to(torch.int64),
           "img.in": torch.from_numpy(img[None].copy()), "vid.in": torch.from_numpy(vid),
           "img.pv": pv_i, "vid.pv": pv_v, "img.grid": g_i.to(torch.int64), "vid.grid": g_v.to(torch.int64)}
    torch.manual_seed(0)
    for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        m = vision_model(dtype)
        caps = {}
        hooks = [m.blocks[0].register_forward_hook(lambda mod, a, o: caps.__setitem__("block0", o)),
                 m.blocks[0].register_forward_pre_hook(lambda mod, a, kw: caps.__setitem__("embed", a[0]), with_kwargs=True)]
        for name, pv, g in (("img", pv_i, g_i), ("vid", pv_v, g_v), ("big", pv_b, g_b)):
            if name == "big" and tag != "f32":
                continue
            caps.clear()
            with torch.no_grad():
                o = m(pv.to(dtype), grid_thw=g[None])
            out[f"{name}.pooler.{tag}"] = o.pooler_output.float().contiguous()
            if tag == "f32" and name != "big":
                out[f"{name}.last.{tag}"] = o.last_hidden_state.float().contiguous()
                out[f"{name}.embed.{tag}"] = caps["embed"].float().contiguous()
                out[f"{name}.block0.{tag}"] = caps["block0"].float().contiguous()
            print(tag, name, tuple(pv.shape), g.tolist(), "->", tuple(o.pooler_output.shape))
        for h in hooks:
            h.remove()
        del m
    a, b = out["img.pooler.bf16"], out["img.pooler.f32"]
    print("HF bf16 vs f32 rel err (img):", ((a - b).norm() / b.norm()).item())
    a, b = out["vid.pooler.bf16"], out["vid.pooler.f32"]
    print("HF bf16 vs f32 rel err (vid):", ((a - b).norm() / b.norm()).item())
    save_file(out, str(DATA / "vit.safetensors"))


class SegTok:
    """tokenize_segment over tokenizer-compat/tokenizer.json (full vs. data instance, like moe-serve HfCodec)."""

    def __init__(self, path):
        from tokenizers import Tokenizer

        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        self.full = Tokenizer.from_str(json.dumps(raw))
        self.added = {t["content"]: t["id"] for t in raw["added_tokens"]}
        raw["added_tokens"] = []
        self.data = Tokenizer.from_str(json.dumps(raw))

    def tokenize_segment(self, text, allow_special=False):
        if not text:
            return []
        return (self.full if allow_special else self.data).encode(text, add_special_tokens=False).ids

    def convert_tokens_to_ids(self, t):
        return self.added[t]

    def decode(self, ids, **kw):
        return self.full.decode(ids)


ROPE_CASES = [
    {"name": "text_only", "opts": {"add_generation_prompt": True},
     "messages": [{"role": "user", "content": "Hello there"}]},
    {"name": "one_image", "opts": {"add_generation_prompt": True},
     "messages": [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"},
                                               {"type": "image_url", "image_url": {"url": "img0"}, "size": [131, 97]}]}]},
    {"name": "mixed", "opts": {"add_generation_prompt": True, "reasoning_effort": "low"},
     "messages": [
         {"role": "system", "content": "You are a vision assistant."},
         {"role": "user", "content": [
             {"type": "image", "image": "img0", "size": [650, 470]},
             {"type": "text", "text": "Compare this with the clip:"},
             {"type": "video", "video": ["f0", "f1", "f2"], "size": [90, 70], "fps": 2.0},
             {"type": "text", "text": "and this one"},
             {"type": "image_url", "image_url": {"url": "img1"}, "size": [40, 30]}]},
         {"role": "assistant", "content": "They differ.", "reasoning_content": "look"},
         {"role": "user", "content": [
             {"type": "video", "video": ["f0", "f1", "f2", "f3", "f4", "f5"], "size": [300, 200], "fps": 1.5},
             {"type": "text", "text": "And now?"}]}]},
    {"name": "video_first", "opts": {"add_generation_prompt": True, "enable_thinking": False},
     "messages": [{"role": "user", "content": [
         {"type": "video", "video": ["a", "b", "c", "d"], "size": [160, 128], "fps": 4.0},
         {"type": "image", "image": "x", "size": [1024, 1024]},
         {"type": "text", "text": "describe"}]}]},
]


def gen_rope():
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel
    from transformers.processing_utils import ProcessorMixin

    enc_mod = load_module("encoding_qwen4_ref", MODEL / "encoding_qwen4.py")
    # processing_qwen4 imports `.encoding_qwen4`: expose it under a package name.
    pkg = types.ModuleType("qwen4ref")
    pkg.__path__ = []
    sys.modules["qwen4ref"] = pkg
    sys.modules["qwen4ref.encoding_qwen4"] = enc_mod
    spec = importlib.util.spec_from_file_location("qwen4ref.processing_qwen4", MODEL / "processing_qwen4.py")
    proc_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = proc_mod
    spec.loader.exec_module(proc_mod)
    P = proc_mod.Qwen4VLProcessor

    tok = SegTok(MODEL / "tokenizer-compat" / "tokenizer.json")
    enc = enc_mod.Qwen4ChatEncoder(tok)
    ip, vp = processors()
    cfg = AutoConfig.from_pretrained(str(MODEL))
    ns = types.SimpleNamespace(
        image_processor=ip, video_processor=vp, tokenizer=tok,
        image_token="<|image_pad|>", video_token="<|video_pad|>",
        vision_start_token="<|vision_start|>", vision_end_token="<|vision_end|>",
        image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tok.convert_tokens_to_ids("<|video_pad|>"),
    )
    ns.image_token_ids = [ns.image_token_id]
    ns.video_token_ids = [ns.video_token_id]
    ns.audio_token_ids = []
    ns._calculate_timestamps = types.MethodType(P._calculate_timestamps, ns)
    model_ns = types.SimpleNamespace(config=cfg)
    model_ns.get_vision_position_ids = types.MethodType(Qwen4MoeModel.get_vision_position_ids, model_ns)

    out = []
    for case in ROPE_CASES:
        segs = enc.encode(case["messages"], None, **case["opts"])
        base = enc.to_tokens(segs)
        img_pv, img_grids, vid_grids, img_repl, vid_repl, visuals = [], [], [], [], [], []
        for m in case["messages"]:
            if not isinstance(m["content"], list):
                continue
            for p in m["content"]:
                if p["type"] in ("image", "image_url"):
                    w, h = p["size"]
                    _, g = run_image(ip, synth(1, h, w, seed=3)[0])
                    img_grids.append(g.tolist())
                    img_repl.append(P.replace_image_token(ns, {"image_grid_thw": [g]}, 0))
                    visuals.append({"kind": "image", "grid": g.tolist()})
                elif p["type"] in ("video", "video_url"):
                    w, h = p["size"]
                    n = len(p["video"])
                    _, g, md = run_video(vp, synth(n, h, w, seed=4), fps=p["fps"])
                    vid_grids.append(g.tolist())
                    vid_repl.append(P.replace_video_token(ns, {"video_grid_thw": [g], "video_metadata": [md]}, 0))
                    visuals.append({"kind": "video", "grid": g.tolist(), "frames": n, "fps": p["fps"]})
        ids = P._expand_pad_ids(ns, base, iter(img_repl), iter(vid_repl))
        tt = ProcessorMixin.create_mm_token_type_ids(ns, [ids])[0]
        pos, delta = Qwen4MoeModel.get_rope_index(
            model_ns, torch.tensor([ids]), torch.tensor([tt]),
            image_grid_thw=torch.tensor(img_grids) if img_grids else None,
            video_grid_thw=torch.tensor(vid_grids) if vid_grids else None)
        out.append({"name": case["name"], "opts": case["opts"], "messages": case["messages"], "base_ids": base,
                    "ids": ids, "mm_token_type_ids": tt, "visuals": visuals, "replacements": img_repl + vid_repl,
                    "positions": pos[:, 0, :].tolist(), "delta": int(delta[0, 0])})
        print(case["name"], len(base), "->", len(ids), "delta", int(delta[0, 0]), visuals)
    (DATA / "rope.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("pre", "all"):
        gen_pre()
    if what in ("rope", "all"):
        gen_rope()
    if what in ("vit", "all"):
        gen_vit()
