"""GPU timeline breakdown of a decode window from an nsys sqlite export.

  python -I nsys_gaps.py prof.sqlite [--tail-ms 3000] [--tokens N]
Takes the last --tail-ms of GPU activity, reports busy time (union of kernel + memcpy intervals), idle gaps
(histogram), top kernels by total time, and host API time (syncs, launches). --tokens divides by N tokens.
"""
import argparse, sqlite3, collections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--tail-ms", type=float, default=3000)
    ap.add_argument("--tokens", type=float, default=0)
    ap.add_argument("--marker", default="", help="kernel name starting each token (e.g. embed_streams): window = last --last tokens")
    ap.add_argument("--last", type=int, default=100)
    a = ap.parse_args()
    c = sqlite3.connect(a.db)
    names = dict(c.execute("select id, value from StringIds"))
    ev = []
    for s, e, n in c.execute("select start, end, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL"):
        ev.append((s, e, names.get(n, str(n))))
    try:
        for s, e, k in c.execute("select start, end, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
            ev.append((s, e, f"memcpy kind {k}"))
    except sqlite3.OperationalError:
        pass
    try:
        for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            ev.append((s, e, "memset"))
    except sqlite3.OperationalError:
        pass
    ev.sort()
    if a.marker:
        ms = [s for s, _, n in ev if n.startswith(a.marker)]
        t0, t_end = ms[-a.last - 1], ms[-1]
        a.tokens = a.last
    else:
        t_end = max(e for _, e, _ in ev)
        t0 = t_end - a.tail_ms * 1e6
    w = [(max(s, t0), min(e, t_end), n) for s, e, n in ev if e > t0 and s < t_end]
    span = t_end - t0
    busy, gaps = 0, []
    cur_s, cur_e = None, None
    for s, e, _ in w:
        if cur_e is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
    busy += cur_e - cur_s
    tok = a.tokens or 1
    print(f"window {span/1e6:.1f} ms: GPU busy {busy/1e6:.1f} ms ({100*busy/span:.1f}%), idle {(span-busy)/1e6:.1f} ms in {len(gaps)} gaps; per token: busy {busy/1e6/tok:.2f} ms, idle {(span-busy)/1e6/tok:.2f} ms, {len(w)/tok:.0f} GPU ops")
    hist = collections.Counter()
    gsum = collections.Counter()
    for g in gaps:
        b = "<5us" if g < 5e3 else "5-20us" if g < 2e4 else "20-50us" if g < 5e4 else "50-100us" if g < 1e5 else "100-300us" if g < 3e5 else ">300us"
        hist[b] += 1
        gsum[b] += g
    for b in ["<5us", "5-20us", "20-50us", "50-100us", "100-300us", ">300us"]:
        print(f"  gaps {b:>9}: {hist[b]/tok:7.1f}/tok  {gsum[b]/1e6/tok:6.2f} ms/tok")
    by = collections.defaultdict(lambda: [0, 0])
    for s, e, n in w:
        k = n.split("(")[0][:70]
        by[k][0] += e - s
        by[k][1] += 1
    print("top GPU ops (ms/tok, count/tok):")
    for k, (d, n) in sorted(by.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {d/1e6/tok:7.3f} ms {n/tok:7.1f}  {k}")
    try:
        api = collections.defaultdict(lambda: [0, 0])
        for s, e, n in c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where end > ? and start < ?", (t0, t_end)):
            k = names.get(n, str(n))
            api[k][0] += min(e, t_end) - max(s, t0)
            api[k][1] += 1
        print("host CUDA API (ms/tok, calls/tok):")
        for k, (d, n) in sorted(api.items(), key=lambda x: -x[1][0])[:15]:
            print(f"  {d/1e6/tok:7.3f} ms {n/tok:7.1f}  {k}")
    except sqlite3.OperationalError as e:
        print("no runtime table", e)


if __name__ == "__main__":
    main()
