"""Parity of mob vs llama.cpp (llama-server, greedy) on chat prompts.
usage: python -I llama_parity.py --server http://127.0.0.1:8090 --mob MOB.exe --tok TOKENIZE.exe --model GGUF
         --prompts FILE [--n 64] [--effort off] [--out DIR] [--mob-args "..."]
For each prompt: llama-server greedy continuation with top-10 logprobs (pre-sampling) -> mob teacher-forced on
prompt+continuation (--score, all logits) and mob free-running greedy. Reports top-1 agreement (teacher forced),
|Δ logprob| on llama's top-10, KL over llama's top-10 support (renormalised), and first free-run divergence.
"""
import argparse, json, os, subprocess, sys, urllib.request
import numpy as np

ap = argparse.ArgumentParser()
for k, d in [("--server", "http://127.0.0.1:8090"), ("--mob", None), ("--tok", None), ("--model", None), ("--prompts", None),
             ("--effort", "off"), ("--out", "parity_out"), ("--mob-args", "")]:
    ap.add_argument(k, default=d)
ap.add_argument("--n", type=int, default=64)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
V = 248320
ids_lines = subprocess.run([a.tok, a.model, a.prompts, "chat:" + a.effort], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout.split("\n")
prompts = [[int(x) for x in l.split(",")] for l in ids_lines if l and l[0].isdigit()]
tot = dict(pos=0, top1=0, dlp=[], kl=[], free_match=0, free_tot=0)
for pi, ids in enumerate(prompts):
    req = {"prompt": ids, "n_predict": a.n, "temperature": 0.0, "top_k": 1, "n_probs": 10, "cache_prompt": False,
           "return_tokens": True, "stream": False}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(a.server + "/completion", json.dumps(req).encode(),
                                                                  {"Content-Type": "application/json"}), timeout=3600).read())
    probs = r["completion_probabilities"]
    cont = [p["id"] for p in probs]
    f = os.path.join(a.out, f"p{pi}")
    open(f + ".ids", "w").write(",".join(map(str, ids + cont)))
    json.dump(r, open(f + ".llama.json", "w"))
    subprocess.run([a.mob, "-m", a.model, "--score", f + ".ids", "--dump-logits", f + ".logits"] + a.mob_args.split(),
                   capture_output=True, check=True)
    L = np.fromfile(f + ".logits", np.float32).reshape(-1, V)
    P = len(ids)
    for j, p in enumerate(probs):
        row = L[P - 1 + j].astype(np.float64)
        lse = row.max() + np.log(np.exp(row - row.max()).sum())
        lp = row - lse
        top = [(t["id"], t["logprob"]) for t in p["top_logprobs"]]
        tot["pos"] += 1
        tot["top1"] += int(np.argmax(row) == top[0][0])
        tot["dlp"] += [abs(lp[i] - l) for i, l in top[:5]]
        pl = np.array([l for _, l in top]); ql = np.array([lp[i] for i, _ in top])
        pl = np.exp(pl - np.logaddexp.reduce(pl)); ql = np.exp(ql - np.logaddexp.reduce(ql))
        tot["kl"].append(float((pl * (np.log(pl + 1e-30) - np.log(ql + 1e-30))).sum()))
    # free-running mob greedy
    out = subprocess.run([a.mob, "-m", a.model, "--prompt-ids", ",".join(map(str, ids)), "-n", str(a.n)] + a.mob_args.split(),
                         capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
    mine = [int(x) for x in [l for l in out.split("\n") if l.startswith("ids: ")][0][5:].split(",")]
    k = 0
    while k < min(len(mine), len(cont)) and mine[k] == cont[k]:
        k += 1
    tot["free_match"] += k; tot["free_tot"] += min(len(mine), len(cont))
    print(f"prompt {pi}: {len(ids)} tok | teacher-forced top-1 so far {tot['top1']}/{tot['pos']} | free-run identical prefix {k}/{min(len(mine), len(cont))}", flush=True)
d = np.array(tot["dlp"])
print(json.dumps({"positions": tot["pos"], "top1_agree": tot["top1"] / tot["pos"],
                  "abs_dlogprob_top5": {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())},
                  "kl_top10": {"mean": float(np.mean(tot["kl"])), "max": float(np.max(tot["kl"]))},
                  "free_run_identical_prefix": f"{tot['free_match']}/{tot['free_tot']}"}, indent=1))
