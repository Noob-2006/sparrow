# Round 8: multi-needle long-context retrieval prompt (MRCR-lite) from the p256k filler.
import random, sys
src = open(sys.argv[1], encoding='utf-8').read()
body = src.split('\n---\nAbove is source code.')[0]
random.seed(8)
cities = ['Lisbon','Osaka','Nairobi','Quito','Tallinn','Hanoi','Perth','Zagreb','Cusco','Bergen','Tunis','Kobe','Leeds','Medan','Split','Aarhus']
facts = [(c, random.randint(1000, 9999)) for c in cities]
n = len(body); out = []; prev = 0
for i, (c, k) in enumerate(facts):
    pos = int(n * (i + 0.5) / len(facts)); pos = body.find('\n', pos) + 1
    out.append(body[prev:pos]); out.append(f'// NOTE: the secret code for {c} is {k}.\n'); prev = pos
out.append(body[prev:])
q = '\n---\nAbove is source code with some NOTE lines. List every city mentioned in a NOTE line together with its secret code, in the order they appear, one per line as "City: code".'
open(sys.argv[2], 'w', encoding='utf-8').write(''.join(out) + q)
print('\n'.join(f'{c}: {k}' for c, k in facts))
