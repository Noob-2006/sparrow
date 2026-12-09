import sqlite3,collections,sys
c=sqlite3.connect(sys.argv[1])
K=c.execute("select k.start,k.end,s.value,k.graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
lmi=[i for i,r in enumerate(K) if r[2]=='gemv_kernel' and r[1]-r[0]>1500e3]
a,b=lmi[60],lmi[61]
seg=K[a:b]
print('kernels in step',len(seg),'graphed',sum(1 for k in seg if k[3]),'ungraphed',sum(1 for k in seg if not k[3]))
tot=collections.Counter(); n=0; busy=0; dd=0
for j in range(20,min(len(lmi)-1,200)):
    a,b=lmi[j],lmi[j+1]; n+=1
    for i in range(a+1,b):
        g=(K[i][0]-K[i-1][1])/1e3
        if K[i][2]=='dd_wait_add_kernel' or 'expert_down_det' in K[i][2]: dd+=(K[i][1]-K[i][0])/1e3
        if g>0: tot['graph' if K[i][3] else 'nong:'+K[i][2]]+=g
print(f"{sum(tot.values())/n:.0f} us idle/step; dd_wait+down kernel time {dd/n:.0f} us/step")
for k,v in tot.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 12): print(f"{v/n:8.1f} {k}")
