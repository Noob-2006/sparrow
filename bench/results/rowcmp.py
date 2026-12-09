import sys, json, numpy as np
a,b=sys.argv[1],sys.argv[2]
v=json.load(open(a+'.json'))['vocab']
A=np.fromfile(a+'.bin',dtype=np.float32).reshape(-1,v); B=np.fromfile(b+'.bin',dtype=np.float32).reshape(-1,v)
for r in range(min(len(A),len(B))):
    d=np.linalg.norm(A[r]-B[r])/np.linalg.norm(A[r]); print(r, f"{d:.2e}", A[r].argmax()==B[r].argmax())
