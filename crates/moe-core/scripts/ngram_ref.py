# Pure-python port of Qwen4MoeTextNGramEmbedding id computation (full-sequence, no cache) for test vectors.
import json, sys
eos=248044; mult=[23703573157769, 20109073645365, 8052911324071]
offs=[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
vs=[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
def shift(ids, s):
    out=[]; prev_eos=-1
    # previous_eos[p] = max eos position < p
    peos=[]
    last=-1
    for p,t in enumerate(ids):
        peos.append(last)
        if t==eos: last=p
    for p in range(len(ids)):
        seg=peos[p]+1; pis=p-seg; src=p-s
        valid = pis>=s and src>=0
        out.append(ids[max(src,0)] if valid else eos)
    return out
hist=[eos,eos]+[int(x) for x in sys.argv[1:]]
sh=[shift(hist,s) for s in range(3)]
rows=[]
for p in range(2,len(hist)):
    r=[]
    for n in (2,3):
        m=sh[0][p]*mult[0]
        for q in range(1,n): m ^= sh[q][p]*mult[q]
        st=(n-2)*8
        r += [m % vs[j] + offs[j] for j in range(st,st+8)]
    rows.append(r)
print(json.dumps(rows))
