"""Minimal stage replay of the three existing Shuttle/QIM credentials.

Only fill the missing pre-projection detection evidence. No new inputs, keys,
parameters, models or task evaluations; never overwrite historical products.
"""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_methods_v2 as n
from watermark.benchmark.numerical_adapters_v2 import make_method
from watermark.benchmark.runner import detect_case

out=ROOT/'reports/rp1_empirical_figures_v2'
out.mkdir(parents=True,exist_ok=True)
cfg=json.loads(n.CONFIG.read_text())
a,m,rep,idx,raw,ticks,represented,matrix,seq,ids,lo,hi,ints=n.context('D12','validation')
mask=(a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool))
fit=rep.encode(a['values'][mask]).reshape(-1,matrix.shape[-1])
root=hashlib.sha256(cfg['seed'].encode()).digest()
rows=[]
for r in range(3):
    directory=n.OUT/f'execution/D12/QIM/validation/r{r}'
    old=json.loads((directory/'record.json').read_text())
    obj=make_method('QIM',matrix,ids,a['field_names'],'D12/v2/validation',fit,
                    budget_ticks=cfg['budget_ticks'],sequence_length=seq)
    label=f'D12/validation/r{r}'
    key=hashlib.sha256(root+label.encode()+b'/key').digest()
    payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    proposal,side,diag=obj.embed(matrix,key,payload)
    rounded=np.rint(proposal)
    projected=rep.project(proposal.reshape(ticks.shape),ticks,cfg['budget_ticks'])
    if isinstance(projected,tuple):projected=projected[0]
    candidate=rep.decode(projected).astype(a['values'].dtype)
    with np.load(directory/'candidate.npz',allow_pickle=False) as f:
        same=np.array_equal(candidate,f['values']) and np.array_equal(idx,f['indices'])
    assert same, 'Replay does not reproduce saved candidate; do not attribute old failure'
    final=rep.encode(candidate).reshape(matrix.shape)
    stages=[detect_case(obj,matrix,z,side,key,payload) for z in [proposal,rounded,projected.reshape(matrix.shape),final]]
    assert abs(stages[-1]['message_ber']-old['positive']['message_ber'])<1e-12
    for name,result in zip(['native','rounded','budget_projected','saved_roundtrip'],stages):
        rows.append(dict(dataset='D12',method='QIM',repeat=r,stage=name,
                         ber=result['message_ber'],erased_bits=result.get('erased_bits',0),
                         information_bits=64,candidate_exactly_matches_saved=True,
                         projection_changed_cells=int(np.count_nonzero(projected.reshape(matrix.shape)!=rounded)),
                         integer_fields=json.dumps(np.asarray(ints).tolist()),
                         effective_budget_ticks=json.dumps(np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10)).tolist()),
                         source=str((directory/'record.json').relative_to(ROOT))))
with (out/'qim_shuttle_stage_replay.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({'replayed_existing_credentials':3,'new_input_or_parameter_configurations':0,
                  'saved_arrays_match':True,'stages':[{k:v for k,v in x.items() if k in ['repeat','stage','ber','projection_changed_cells','effective_budget_ticks']} for x in rows]},ensure_ascii=False))
