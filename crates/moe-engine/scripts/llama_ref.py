"""Greedy continuation + top-k logprobs from a running llama-server for a prompt given as token ids.

  python -I llama_ref.py --ids ids.json --out llama_out [--n 48] [--port 8091] [--force gen.json]
ids.json: {"prompt": [...]} (moe --dump json) or {"ids": [...]} or a list.
--force: also score prompt+generated[:-1] of that dump: top-10 at every generated position (teacher forced,
via n_predict 1 requests of growing prefixes; slow, use small --n).
"""
import argparse, json, urllib.request


def post(port, req):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()
    j = json.load(open(a.ids))
    ids = j.get("prompt") or j.get("ids") if isinstance(j, dict) else j
    req = {"prompt": ids, "n_predict": a.n, "temperature": 0.0, "top_k": 1, "n_probs": 10, "cache_prompt": False, "return_tokens": True}
    res = post(a.port, req)
    probs = res.get("completion_probabilities", [])
    gen = [p.get("id") for p in probs]
    top = [[(t["id"], round(t["logprob"], 3)) for t in p["top_logprobs"]] for p in probs]
    json.dump({"prompt": ids, "generated": gen, "text": res.get("content"), "top": top}, open(a.out + ".json", "w"))
    print(res.get("content"))
    for i, t in enumerate(top[:12]):
        print(i, t[:4])


if __name__ == "__main__":
    main()
