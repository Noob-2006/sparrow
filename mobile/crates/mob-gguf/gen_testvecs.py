"""Random-block test vectors dequantized by gguf-py (independent numpy reference of ggml's formats).
usage: python -I gen_testvecs.py OUTDIR    writes <TYPE>.q (raw blocks) and <TYPE>.f32 (dequantized)"""
import sys, os, numpy as np
from gguf import quants as Q
from gguf.constants import GGMLQuantizationType as GT
out = sys.argv[1]
rng = np.random.default_rng(1234)
F16 = {"Q8_0": [0], "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "IQ4_NL": [0], "Q2_K": [80, 82], "Q3_K": [108],
       "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208], "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0],
       "IQ1_S": [0], "IQ4_XS": [0]}
NB = 64
for name, offs in F16.items():
    qt = GT[name]
    bs, ts = Q.GGML_QUANT_SIZES[qt]
    raw = rng.integers(0, 256, size=(NB, ts), dtype=np.uint8)
    for o in offs:
        d = (rng.standard_normal(NB) * 0.01).astype(np.float16)
        raw[:, o:o + 2] = d.view(np.uint8).reshape(NB, 2)
    deq = Q.dequantize(raw.reshape(-1), qt).astype(np.float32)
    raw.tofile(os.path.join(out, name + ".q"))
    deq.tofile(os.path.join(out, name + ".f32"))
    print(name, raw.shape, deq.shape)
