# Dump tensor names/shapes/dtypes of the real checkpoint (from HF metadata) into refsrc/tensor_names.txt
import sys, re, collections
from huggingface_hub import get_safetensors_metadata
md = get_safetensors_metadata('Qwen/Qwen4-35B-A3B-FP8')
rows = []
for fname, fm in md.files_metadata.items():
    for name, ti in fm.tensors.items():
        rows.append((name, ti.dtype, tuple(ti.shape), fname))
rows.sort()
with open(sys.argv[1], 'w') as f:
    for r in rows:
        f.write(f"{r[0]}\t{r[1]}\t{list(r[2])}\t{r[3]}\n")
print(len(rows))
