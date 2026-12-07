#!/usr/bin/env python3
"""Aggregate a GGUF header into the mob-sim model byte layout (JSON).
usage: python -I layout_summary.py MAIN.gguf[.incomplete] --quant NAME --engram-type IQ4_NL|Q8_0 --out layout.json
Engram row bytes are derived from the table type (128 values/row); the table file itself (part 2) need not be present."""
import sys, json, re, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_layout import parse, T

a = sys.argv[1:]
g = parse(a[0])
quant = a[a.index("--quant") + 1]
etype = a[a.index("--engram-type") + 1]
out = a[a.index("--out") + 1]
kv = g["kv"]
nl = kv[[k for k in kv if k.endswith(".block_count")][0]]
n_exp = kv[[k for k in kv if k.endswith(".expert_count")][0]]
layers = [{"experts_total": 0, "dense": 0, "dense_types": {}, "expert_types": {}} for _ in range(nl)]
glob = {"token_embd_total": 0, "token_embd_row": 0, "output": 0, "output_hc": 0, "other": 0}
for t in g["tensors"]:
    m = re.match(r"blk\.(\d+)\.(.*)", t["name"])
    if m:
        L = int(m.group(1)); rest = m.group(2)
        if "_exps" in rest:
            layers[L]["experts_total"] += t["bytes"]; layers[L]["expert_types"][rest] = t["type"]
        else:
            layers[L]["dense"] += t["bytes"]
            layers[L]["dense_types"][t["type"]] = layers[L]["dense_types"].get(t["type"], 0) + t["bytes"]
    elif t["name"].startswith("token_embd"):
        glob["token_embd_total"] = t["bytes"]; glob["token_embd_row"] = t["bytes"] // t["dims"][1]
    elif t["name"] == "output.weight":
        glob["output"] = t["bytes"]
    elif t["name"].startswith("output_hc"):
        glob["output_hc"] += t["bytes"]
    else:
        glob["other"] += t["bytes"]
for L in layers: L["expert_bytes"] = L["experts_total"] // n_exp
_, be, bb = [v for v in T.values() if v[0] == etype][0]
eng_row = 128 // be * bb
main_layers = layers[:nl - 1]; mtp = layers[nl - 1]
res = {
  "quant": quant, "source_file": os.path.basename(a[0]), "n_layers": nl - 1, "n_experts": n_exp, "top_k": kv[[k for k in kv if k.endswith('.expert_used_count')][0]],
  "expert_bytes_per_layer": [L["expert_bytes"] for L in main_layers],
  "expert_types_per_layer": [L["expert_types"] for L in main_layers],
  "dense_bytes_per_layer": [L["dense"] for L in main_layers],
  "dense_bytes_total_layers": sum(L["dense"] for L in main_layers),
  "token_embd_row_bytes": glob["token_embd_row"], "token_embd_total": glob["token_embd_total"],
  "lm_head_bytes": glob["output"], "output_hc_bytes": glob["output_hc"], "other_bytes": glob["other"],
  "mtp_dense_bytes": mtp["dense"], "mtp_expert_bytes": mtp["expert_bytes"],
  "engram_type": etype, "engram_row_bytes": eng_row, "engram_rows_per_token": 16,
  "engram_rows_total": 160003584,
  "all_experts_bytes": sum(L["experts_total"] for L in main_layers),
}
res["dense_per_token_bytes"] = res["dense_bytes_total_layers"] + res["lm_head_bytes"] + res["output_hc_bytes"] + res["token_embd_row_bytes"]
res["active_expert_bytes_per_token"] = res["top_k"] * sum(res["expert_bytes_per_layer"])
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    if not isinstance(v, list): print(k, v)
print("expert_bytes_per_layer min/max", min(res["expert_bytes_per_layer"]), max(res["expert_bytes_per_layer"]))
