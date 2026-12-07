"""Compare teacher-forced logits: a `moe --dump` (A) vs an hf_stream.py output (B) on the same tokens.

  python -I cmp_logits.py A_dump_base B_ref_base [--tok MODEL_DIR]
Row i of both predicts generated[i]. Prints per-row argmax of A/B, the generated token, B's top-5 with
logits, KL(B||A), and summary agreement.
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tok", default=os.environ.get("MOE_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models", "Qwen4-35B-A3B-FP8")))
    ap.add_argument("--rows", type=int, default=0)
    x = ap.parse_args()
    ja = json.load(open(x.a + ".json"))
    jb = json.load(open(x.b + ".json"))
    V = ja["vocab"]
    la = np.fromfile(x.a + ".bin", dtype=np.float32).reshape(-1, V)
    lb = np.fromfile(x.b + ".bin", dtype=np.float32).reshape(-1, V)
    gen = ja["generated"]
    n = min(len(la), len(lb), len(gen))
    if x.rows:
        n = min(n, x.rows)
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(x.tok, "tokenizer.json"))
        dec = lambda i: repr(tk.decode([int(i)]))
    except Exception:
        dec = lambda i: str(i)
    agree = 0
    kls = []
    for r in range(n):
        a, b = la[r].astype(np.float64), lb[r].astype(np.float64)
        pa = np.exp(a - a.max()); pa /= pa.sum()
        pb = np.exp(b - b.max()); pb /= pb.sum()
        kl = float(np.sum(pb * (np.log(pb + 1e-30) - np.log(pa + 1e-30))))
        kls.append(kl)
        ta, tb = int(a.argmax()), int(b.argmax())
        agree += ta == tb
        top = np.argsort(-b)[:4]
        print(f"{r:3d} gen {dec(gen[r]):>14} | A {dec(ta):>14} p={pa[ta]:.3f} | B {dec(tb):>14} p={pb[tb]:.3f} | B p(gen)={pb[gen[r]]:.3f} A p(gen)={pa[gen[r]]:.3f} | KL {kl:.4f} | B top {[dec(t) for t in top]}")
    print(f"rows {n}: argmax agree {agree}/{n}, KL(B||A) mean {np.mean(kls):.4f} max {np.max(kls):.4f}")


if __name__ == "__main__":
    main()
