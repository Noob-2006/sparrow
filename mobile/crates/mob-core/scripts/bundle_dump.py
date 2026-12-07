import sys, json, struct, os
import numpy as np
p, outd = sys.argv[1], sys.argv[2]
os.makedirs(outd, exist_ok=True)
b = open(p, 'rb').read(); hl = struct.unpack('<Q', b[:8])[0]; h = json.loads(b[8:8+hl]); data = b[8+hl:]
meta = h['meta']; man = {}
for k, v in h['tensors'].items():
    n = int(np.prod(v['shape'])) if v['shape'] else 1
    es = 2 if v['dtype'] == 'bf16' else 4
    raw = np.frombuffer(data[v['offset']:v['offset']+n*es], dtype=np.uint8)
    if v['dtype'] == 'bf16': a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif v['dtype'] == 'f32': a = raw.view(np.float32)
    else: a = raw.view(np.int32).astype(np.float32)
    nm = k.replace(meta.get('prefix', '@@'), '')
    if nm.startswith('yarn') or nm.startswith('default'): continue
    a.astype(np.float32).tofile(os.path.join(outd, nm + '.f32'))
    man[nm] = v['shape']
    print(nm, v['dtype'], v['shape'])
json.dump({'meta': meta, 'shapes': man}, open(os.path.join(outd, 'manifest.json'), 'w'))
