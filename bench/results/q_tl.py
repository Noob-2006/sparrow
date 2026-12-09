import sqlite3,sys
c=sqlite3.connect(sys.argv[1]); n=int(sys.argv[2]); lo=float(sys.argv[3]) if len(sys.argv)>3 else -500; hi=float(sys.argv[4]) if len(sys.argv)>4 else 4500
K=c.execute("select k.start,k.end,s.value,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
lmi=[i for i,r in enumerate(K) if r[2]=='gemv_kernel' and r[1]-r[0]>1500e3]
a=lmi[n]; t0=K[a][0]
R=c.execute("select r.start,r.end,s.value,r.globalTid%100000,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start>=? and r.start<=? order by r.start",(t0+lo*1e3,t0+hi*1e3)).fetchall()
main=max(set(r[3] for r in R), key=lambda t: sum(1 for r in R if r[3]==t))
corr={r[3]:r[2] for r in K}
ev=[]
for r in R:
    if r[3]==main and 'GetName' not in r[2]:
        d=(r[1]-r[0])/1e3
        if 'Launch' in r[2] and d<15: continue
        ev.append((r[0],'API',f"{r[2][:24]} dur {d:.1f} {corr.get(r[4],'')[:24]}"))
prev=None
for k in K:
    if k[0]<t0+lo*1e3 or k[0]>t0+hi*1e3: continue
    g=(k[0]-prev)/1e3 if prev else 0
    if g>8: ev.append((k[0],'GPU',f"{k[2][:28]} dur {(k[1]-k[0])/1e3:.1f}  <-- idle {g:.0f}"))
    elif (k[1]-k[0])>200e3: ev.append((k[0],'GPU',f"{k[2][:28]} dur {(k[1]-k[0])/1e3:.1f}"))
    prev=k[1]
ev.sort()
for e in ev: print(f"{(e[0]-t0)/1e3:9.1f} {e[1]} {e[2]}")
