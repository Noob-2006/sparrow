"""Prefill / decode benchmark against an OpenAI-compatible server (sparrow `moe serve` or Strata).
usage: python bench_pd.py PORT LABEL [ctx1,ctx2,...] [max_new]
Each run: a unique random header (defeats prompt caches) + repo source text as filler sized to ~ctx tokens,
then a question asking for a long answer. Streams; prefill tok/s = prompt_tokens / TTFT,
decode tok/s = (completion_tokens - 1) / (t_end - t_first).
"""
import json, os, random, sys, time, urllib.request, urllib.error, glob

port, label = int(sys.argv[1]), sys.argv[2]
ctxs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "4096,32768,262144").split(",")]
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 512
url = f"http://127.0.0.1:{port}/v1/chat/completions"

src = []
for p in sorted(glob.glob("C:/dev/moe-engine/crates/**/*.rs", recursive=True)):
    try:
        src.append(open(p, encoding="utf-8").read())
    except Exception:
        pass
corpus = "\n".join(src)
while len(corpus) < 4_000_000:
    corpus += corpus
QUESTION = ("\n\n---\nAbove is source code. Ignore it. Now write a long, detailed essay in English about the history "
            "of computing, from mechanical calculators to modern GPUs. Do not stop early.")


def run(nchars, max_tokens):
    hdr = f"Session {random.getrandbits(64):016x}. " * 4
    off = random.randrange(0, len(corpus) - nchars - 1)
    body = {"model": "x", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 0, "messages": [{"role": "user", "content": hdr + corpus[off:off + nchars] + QUESTION}],
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); tf = None; chunks = 0; usage = None; extra = {}
    try:
        r0 = urllib.request.urlopen(req, timeout=7200)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8','replace')[:800]}", flush=True)
        raise
    with r0 as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            for k in ("timings", "strata"):
                if k in j:
                    extra[k] = j[k]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    if tf is None:
                        tf = time.perf_counter()
                    chunks += 1
    te = time.perf_counter()
    return t0, tf, te, chunks, usage, extra


# calibrate chars/token on this corpus
_, _, _, _, u, _ = run(40000, 1)
cpt = 40000 / u["prompt_tokens"] if u and u.get("prompt_tokens") else 3.0
if len(sys.argv) > 5:
    cpt = float(sys.argv[5])
print(f"[{label}] chars/token ~ {cpt:.2f}", flush=True)
for ctx in ctxs:
    nchars = int((ctx - 120) * cpt)
    t0, tf, te, chunks, u, extra = run(nchars, max_new)
    pt = (u or {}).get("prompt_tokens"); ct = (u or {}).get("completion_tokens") or chunks
    ttft = tf - t0
    dec = (ct - 1) / (te - tf) if te > tf and ct > 1 else 0
    print(json.dumps({"engine": label, "ctx_target": ctx, "prompt_tokens": pt, "ttft_s": round(ttft, 2),
                      "prefill_tok_s": round(pt / ttft, 1) if pt else None, "completion_tokens": ct, "chunks": chunks,
                      "decode_tok_s": round(dec, 1), "usage_reported": u is not None, "extra": extra}), flush=True)
