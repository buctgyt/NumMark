"""Independent read-only recomputation from the recorded carriers and native bits."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
cfg=json.loads((out/'config.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p,h in cfg['input_sha256'].items():assert sha(root/p)==h,p
meta=json.loads((root/'reports/rp1_robustness_20261115_v1/datasets/htru2/metadata.json').read_text())
keep=sorted(sorted(range(3580),key=lambda n:hashlib.sha256(f'20261112/htru2/delete/{n}'.encode()).digest())[:1790])
expected_ids=np.asarray([f'htru2/{meta["ids"][n]}' for n in keep])
truth=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest(),dtype='uint8'))
rows=list(csv.DictReader((out/'paired_results.csv').open()))
assert len(rows)==len({r['method'] for r in rows})==16
for spec in cfg['conditions']:
 m=spec['method'];p=out/m;result=json.loads((p/'result.json').read_text());native=json.loads((p/'native.json').read_text())
 assert np.array_equal(np.load(p/'ids.npy'),expected_ids)
 assert np.array_equal(np.load(p/'received.npy'),np.load((root/spec['noise']).parent/'attacked.npy')[keep])
 bits=np.asarray(native.get('final_information_bits',native.get('bits')))
 L=spec['bits'];assert len(bits)==L
 errors=int((truth[:L]!=bits).sum())
 row=next(r for r in rows if r['method']==m)
 assert errors==result['errors']==int(row['errors']) and errors/L==float(row['combined_BER'])
 assert int((bits==-1).sum())==result['erasures']
 for name,field in [('noise','noise_BER'),('deletion','deletion_BER')]:
  assert float(row[field])==json.loads((root/spec[name]).read_text())['recovery']['ber']
print('PASS: 16 saved inputs, IDs, bit vectors, denominators, erasure counts and 32 single-attack comparators; input hashes match.')
