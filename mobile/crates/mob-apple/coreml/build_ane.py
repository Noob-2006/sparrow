"""Core ML / ANE candidates for Qwen4-35B-A3B on M5 (agent MC). Builds .mlpackage files with the coremltools MIL
Builder (no torch) from the real BF16 weights of the FP8 checkpoint, then validates them structurally on Linux.

Which parts suit the ANE: fixed-shape dense matmuls with weights that are reused (or small enough to stay resident).
  A. shared expert, decode (S=1): gate/up 2048->512, SiLU*mul, down 512->2048, sigmoid(shared_expert_gate) scale.
     3.1 M params -> 6-bit LUT ~2.4 MB per layer; all 40 layers ~95 MB (fits the ANE's cached-weights budget).
  B. DeltaNet input projections for a prefill chunk (S=64, ANE layout (1, C, 1, S), 1x1 conv): in_proj_qkv 2048->8192,
     in_proj_z 2048->4096, out_proj 4096->2048 -> the 3 biggest dense matmuls of a linear-attention layer.
Not ANE-suitable: routed experts (data-dependent gather, 256 experts/layer, weights streamed from SSD), the DeltaNet
recurrence / QSA attention (dynamic lengths, state), top-k routing. Those stay on the Metal GPU.

Weights use 6-bit palettization (per_grouped_channel, group 16): the ANE has no block-affine int formats like Q6_K,
LUT is its native compressed format (iOS18/macOS15 constexpr_lut_to_dense).
What is checked here (Linux): MIL program builds, LUT compression, save/reload of the .mlpackage, spec I/O shapes and
dtypes, op inventory, weight-blob size, and the reconstruction error of the stored LUT weights vs the BF16 source
(computed from the stored indices + LUT). Predictions, ANE placement and latency need a Mac (see NOTES.md).

  python -I build_ane.py [--out DIR] [--layer 20] [--seq 64]
"""
import argparse, json, os, sys, glob

import numpy as np

sys.dont_write_bytecode = True  # keep the crate free of __pycache__
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mlx"))
from quant_compare import st_tensor, rel  # noqa: E402  (reads the BF16 tensors of the local checkpoint)

import coremltools as ct  # noqa: E402
from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.mil import types  # noqa: E402

TARGET = ct.target.macOS15


def w(name):
    return st_tensor(name).astype(np.float32)


def conv_w(m):  # [out, in] -> [out, in, 1, 1] for 1x1 conv in the ANE (1, C, 1, S) layout
    return m.reshape(m.shape[0], m.shape[1], 1, 1).astype(np.float16)


def build_shared_expert(L):
    p = f"model.language_model.layers.{L}.mlp."
    g, u, d = w(p + "shared_expert.gate_proj.weight"), w(p + "shared_expert.up_proj.weight"), w(p + "shared_expert.down_proj.weight")
    sg = w(p + "shared_expert_gate.weight")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 1), dtype=types.fp16)], opset_version=TARGET)
    def prog(x):
        a = mb.conv(x=x, weight=conv_w(g), name="gate_proj")
        b = mb.conv(x=x, weight=conv_w(u), name="up_proj")
        h = mb.mul(x=mb.silu(x=a), y=b)
        y = mb.conv(x=h, weight=conv_w(d), name="down_proj")
        s = mb.sigmoid(x=mb.conv(x=x, weight=conv_w(sg), name="shared_gate"))
        return mb.mul(x=y, y=s, name="y")

    return prog, {"gate_proj": g, "up_proj": u, "down_proj": d, "shared_gate": sg}


def build_dn_proj(L, S):
    p = f"model.language_model.layers.{L}.linear_attn."
    qkv, z, o = w(p + "in_proj_qkv.weight"), w(p + "in_proj_z.weight"), w(p + "out_proj.weight")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 2048, 1, S), dtype=types.fp16),
                             mb.TensorSpec(shape=(1, 4096, 1, S), dtype=types.fp16)], opset_version=TARGET)
    def prog(x, attn):
        a = mb.conv(x=x, weight=conv_w(qkv), name="in_proj_qkv")
        b = mb.conv(x=x, weight=conv_w(z), name="in_proj_z")
        c = mb.conv(x=attn, weight=conv_w(o), name="out_proj")
        return mb.identity(x=a, name="qkv"), mb.identity(x=b, name="z"), mb.identity(x=c, name="out")

    return prog, {"in_proj_qkv": qkv, "in_proj_z": z, "out_proj": o}


def lut_weights(prog):
    """Reconstruct every constexpr_lut_to_dense output from its stored indices + LUT (iOS18 semantics)."""
    out = {}
    for op in prog.functions["main"].operations:
        if op.op_type != "constexpr_lut_to_dense":
            continue
        idx, lut = op.indices.val.astype(np.int64), op.lut.val  # lut: [*grp_dims, 2^n, vec]
        shape = idx.shape
        # group extents per axis: indices axis size / lut axis size
        rep = [shape[i] // lut.shape[i] for i in range(len(shape))]
        lutx = lut[..., 0]  # vector size 1
        for ax, r in enumerate(rep):
            lutx = np.repeat(lutx, r, axis=ax)
        dense = np.take_along_axis(lutx, idx[..., None], axis=-1)[..., 0]
        # consumer conv name
        user = op.outputs[0].child_ops[0]
        out[user.name] = dense.astype(np.float32)
    return out


def spec_summary(path):
    spec = ct.utils.load_spec(path)
    ios = [(f.name, list(f.type.multiArrayType.shape), ct.proto.FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.Name(f.type.multiArrayType.dataType)) for f in spec.description.input]
    oos = [(f.name, list(f.type.multiArrayType.shape)) for f in spec.description.output]
    fn = spec.mlProgram.functions["main"]
    ops = {}
    for blk in fn.block_specializations.values():
        for op in blk.operations:
            ops[op.type] = ops.get(op.type, 0) + 1
    blob = sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "Data", "com.apple.CoreML", "weights", "*")))
    return dict(spec_version=spec.specificationVersion, opset=fn.opset, inputs=ios, outputs=oos, ops=ops, weight_bytes=blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "target", "coreml"))
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--seq", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpPalettizerConfig(
        mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16, weight_threshold=512))
    report = {}
    for tag, (prog, src) in {f"qwen4_shared_expert_L{a.layer}_s1": build_shared_expert(a.layer),
                             f"qwen4_dn_proj_L{a.layer}_s{a.seq}": build_dn_proj(a.layer, a.seq)}.items():
        m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=TARGET,
                       compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
        m = ct.optimize.coreml.palettize_weights(m, cfg)
        path = os.path.join(a.out, tag + ".mlpackage")
        m.save(path)
        rec = lut_weights(m._mil_program)
        errs = {k: round(rel(rec[k][:, :, 0, 0] if rec[k].ndim == 4 else rec[k], v), 5) for k, v in src.items() if k in rec}
        s = spec_summary(path)
        nparam = sum(v.size for v in src.values())
        s.update(params=nparam, bits_per_weight=round(s["weight_bytes"] * 8 / nparam, 3), lut6_rel_rmse_vs_bf16=errs,
                 not_palettized=[k for k in src if k not in rec])
        report[tag] = s
        print(f"== {tag}.mlpackage")
        for k, v in s.items():
            print(f"   {k}: {v}")
    json.dump(report, open(os.path.join(a.out, "coreml_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
