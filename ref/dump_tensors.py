"""Dump tensor names / dtypes / shapes of the real checkpoint (from remote headers, no weights downloaded).

usage: .venv\\Scripts\\python.exe -I ref\\dump_tensors.py [repo_id] > ref\\tensors.txt
Writes ref/tensors.json too (name -> [dtype, shape, file]).
"""
import json
import os
import sys
from collections import defaultdict

from huggingface_hub import get_safetensors_metadata

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen4-35B-A3B-FP8"
meta = get_safetensors_metadata(repo)
out = {}
for fn, fm in meta.files_metadata.items():
    for name, t in fm.tensors.items():
        out[name] = [t.dtype, list(t.shape), fn]

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "tensors.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=0, sort_keys=True)

# Compact listing: collapse layer and expert indices.
import re

groups = defaultdict(list)
for name, (dt, shape, _) in out.items():
    key = re.sub(r"\.layers\.\d+\.", ".layers.{L}.", name)
    key = re.sub(r"\.experts\.\d+\.", ".experts.{E}.", key)
    groups[(key, dt, tuple(shape))].append(name)
for (key, dt, shape), names in sorted(groups.items()):
    print(f"{key:100s} {dt:8s} {list(shape)}  x{len(names)}")

sizes = defaultdict(int)
bpe = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1}
for name, (dt, shape, _) in out.items():
    n = 1
    for s in shape:
        n *= s
    k = ("visual" if "visual" in name else "mtp" if "mtp" in name else "ngram" if "ngram" in name
         else "experts" if ".experts." in name else "embed/lm_head" if ("embed_tokens" in name or "lm_head" in name)
         else "other")
    sizes[k] += n * bpe.get(dt, 2)
print("\n# bytes by part")
for k, v in sorted(sizes.items(), key=lambda x: -x[1]):
    print(f"{k:16s} {v/1e9:8.2f} GB")
