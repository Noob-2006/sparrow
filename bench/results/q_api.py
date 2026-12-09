import sqlite3,sys
c=sqlite3.connect(sys.argv[1])
K=c.execute("select k.start,k.end,s.value,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
idx=[i for i,r in enumerate(K) if r[2]=='gemv_kernel']
lm=[i for i in range(len(K)) if K[i][2]=='gemv_kernel' and 0]
# find verify lm_head by duration > 1500us
lmi=[i for i,r in enumerate(K) if r[2]=='gemv_kernel' and r[1]-r[0]>1500e3]
n=int(sys.argv[2]) if len(sys.argv)>2 else 20
a=lmi[n]
# gaps > 20us in the following 300 kernels
R=c.execute("select r.start,r.end,s.value,r.globalTid,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId order by r.start").fetchall()
import bisect
rs=[r[0] for r in R]
for i in range(a, a+400):
    g=K[i+1][0]-K[i][1]
    if g>20e3:
        t0,t1=K[i][1],K[i+1][0]
        print(f"gap {g/1e3:.1f}us after {K[i][2]} before {K[i+1][2]}")
        j=bisect.bisect_left(rs,t0-200e3)
        while j<len(R) and R[j][0]<t1:
            r=R[j]
            if r[1]>t0-50e3: print(f"    api {(r[0]-t0)/1e3:8.1f} dur {(r[1]-r[0])/1e3:7.1f} {r[2][:40]} tid {r[3]%100000}")
            j+=1
