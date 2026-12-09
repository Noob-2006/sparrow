import sqlite3,sys
from collections import defaultdict
c=sqlite3.connect(sys.argv[1])
K=c.execute("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
M=c.execute("select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
t0,t1=K[0][0],K[-1][1]; W=t1-t0
busy=sum(k[1]-k[0] for k in K)
# union of kernel intervals (multi-stream overlap)
u=0; ce=0
for a,b,_ in K:
    if b<=ce: continue
    u+=b-max(a,ce); ce=b
mb=sum(b-a for a,b,_ in M); mg=sum(x for _,_,x in M)
print(f'window {W/1e9:.2f}s kernel-sum {busy/1e9:.2f}s union {u/1e9:.2f}s ({100*u/W:.0f}%) copy {100*mb/W:.0f}% {mg/1e9/(W/1e9):.1f} GB/s')
d=defaultdict(lambda:[0,0])
for a,b,n in K: d[n][0]+=b-a; d[n][1]+=1
for n,(t,c_) in sorted(d.items(),key=lambda x:-x[1][0])[:18]: print(f"{t/1e9:7.3f}s {100*t/busy:5.1f}% {c_:6d} {n}")
