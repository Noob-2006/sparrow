import sqlite3,sys
c=sqlite3.connect(sys.argv[1])
rows=c.execute("select k.start,k.end,s.value,k.gridX,k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
# find lm_head verify (gemv_kernel grid 31040) indices
idx=[i for i,r in enumerate(rows) if r[2]=='gemv_kernel' and r[3]==31040]
a,b=idx[int(sys.argv[2]) if len(sys.argv)>2 else 10],idx[(int(sys.argv[2]) if len(sys.argv)>2 else 10)+1]
t0=rows[a][1]; prev=t0
for r in rows[a+1:b+1]:
    print(f"{(r[0]-t0)/1e3:8.1f} gap{(r[0]-prev)/1e3:5.1f} dur{(r[1]-r[0])/1e3:7.1f} {r[2][:34]:34s} {r[3]}x{r[4]}")
    prev=r[1]
print("total",(rows[b][1]-t0)/1e3, "n",b-a)
