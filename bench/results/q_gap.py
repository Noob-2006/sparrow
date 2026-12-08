import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1])
rows=c.execute("select k.start,k.end,s.value,k.gridX from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
steps=sum(1 for r in rows if r[2]=='gemv_kernel' and r[3]==31040)
gaps=collections.defaultdict(lambda:[0,0.0])
tot=0
for a,b in zip(rows,rows[1:]):
    g=b[0]-a[1]
    if g>3000:
        key=(a[2][:28]+'/'+str(a[3]),b[2][:28]+'/'+str(b[3]))
        gaps[key][0]+=1; gaps[key][1]+=g; tot+=g
print("gaps>3us total ms/step %.2f"%(tot/1e6/steps))
for k,v in sorted(gaps.items(),key=lambda x:-x[1][1])[:20]:
    print("%6.3f ms/step n/step %5.1f avg %6.1fus  %s -> %s"%(v[1]/1e6/steps,v[0]/steps,v[1]/v[0]/1e3,k[0],k[1]))
