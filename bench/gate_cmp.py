"""Quality gate: top-1 agreement of a teacher-forced candidate run with the baseline.
usage: python -I gate_cmp.py BASE.json CANDIDATE.log
BASE.json from `moe --dump BASE` (plain greedy decode); CANDIDATE.log = stderr of `moe --force BASE.json --ids`
(generated[j] = the candidate's argmax after the baseline's tokens 0..j-1)."""
import json, re, sys
base = json.load(open(sys.argv[1]))["generated"]
txt = open(sys.argv[2], encoding="utf-8", errors="replace").read()
m = re.findall(r"\[moe\] ids: \[([0-9, ]*)\]", txt)
if not m:
    sys.exit("no '[moe] ids:' line in the candidate log")
cand = [int(x) for x in m[-1].split(",") if x.strip()]
n = min(len(base), len(cand))
agree = sum(1 for a, b in zip(base[:n], cand[:n]) if a == b)
first = next((i for i in range(n) if base[i] != cand[i]), None)
print(json.dumps({"rows": n, "agree": agree, "top1": round(agree / max(n, 1), 4), "first_mismatch": first}))
