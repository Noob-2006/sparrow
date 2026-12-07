# Fetch the tiny PLE hash buffers (I64) of the real checkpoint via HTTP range requests.
import struct, json
from huggingface_hub import get_safetensors_metadata, hf_hub_url, get_session
repo='Qwen/Qwen4-35B-A3B-FP8'; f='model-00033-of-00033.safetensors'
url=hf_hub_url(repo, f); s=get_session()
n=struct.unpack('<Q', s.get(url, headers={'Range':'bytes=0-7'}).content)[0]
hdr=json.loads(s.get(url, headers={'Range':f'bytes=8-{8+n-1}'}).content)
out={}
for k in ['layer_multipliers','ngram_heads_offsets','ngram_heads_vocab_sizes']:
    name=f'model.language_model.layers.1.ple.ple_embedding.{k}'
    a,b=hdr[name]['data_offsets']
    raw=s.get(url, headers={'Range':f'bytes={8+n+a}-{8+n+b-1}'}).content
    out[k]=list(struct.unpack(f'<{len(raw)//8}q', raw))
print(json.dumps(out))
