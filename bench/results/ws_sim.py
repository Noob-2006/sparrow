import sys, collections
from collections import OrderedDict
rows=collections.defaultdict(list)
for line in open(sys.argv[1]):
    a=line.split(); li=int(a[0])
    if li==0: continue
    rows[li].append((int(a[1]), [int(x) for x in a[2:] if int(x)>=0]))
L=sorted(rows); ctx=rows[L[0]][0][0]
print('layers',L,'steps',len(rows[L[0]]),'ctx',ctx)
for unit in (4,16,64):
    for frac in (0.05,0.1,0.2,0.3,0.5):
        cap=int(ctx/unit*frac)
        tot=0; miss=0; need=0
        for li in L:
            c=OrderedDict()
            # warm: assume cache starts with the first step's selection (prefill-warm analog)
            for k,(ln,g) in enumerate(rows[li]):
                u=sorted(set(x*4//unit for x in g))
                for x in u:
                    if x in c: c.move_to_end(x)
                    else:
                        if k>0: miss+=1
                        c[x]=1
                        if len(c)>cap: c.popitem(last=False)
                if k>0: need+=len(u)
        steps=len(rows[L[0]])-1
        mb=miss*unit*1024/1e6/steps   # 1 KB per token per layer (fp8 K+V, 2 heads x 256)
        print(f"unit {unit:2d} tok cache {frac*100:3.0f}% ctx ({cap*unit*len(L)*1024/1e9:.2f} GB for {len(L)} layers): unit hit {100-100*miss/need:5.1f}%  miss {mb:6.2f} MB/step (all layers)  distinct units/step/layer {need/steps/len(L):.0f}")
