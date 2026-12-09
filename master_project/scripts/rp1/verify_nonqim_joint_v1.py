"""Targeted parent replay and effective-parameter checks for the new comparison."""
from pathlib import Path
import sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as ca
from scripts.rp1 import nonqim_utility_completion_v1 as comp
u,A,m=comp.u,comp.A,comp.m
checks=[]
parent='D21-AK-b015e35866'
old=A.read(ROOT/f'results/rp1_common_attacks_v1/execution/presence/{parent}/complete.json')
for i in range(3):
 path=f'results/rp1_domain_expansion_v5/execution/D21/AK/validation/r{i}/record.json'
 c,o,r,w,side,key,payload=comp.pres.build({'dataset':'D21','method':'AK'},path)
 for seed in (0,29):
  wrong=hashlib.sha256(f'common-record-attacks-v1/null/{parent}/{seed}'.encode()).digest()
  for attack in ca.ATTACKS:
   for level in (10,50,90):
    z=ca.forest.mapping(c,attack,level,seed);v=ca.forest.transform(c,w,z);cc=dict(c);cc['x']=c['x'][ca.flat_positions(c,z)]
    ro=ca.presence_receiver(o,c,z,'AK','D21');y=c['rep'].encode(v).reshape(-1,c['x'].shape[-1])
    saved=next(x for x in old['records'][i]['observations'] if x['attack']==attack and x['level']==level and x['seed']==seed)
    for k,credential in [('positive',key),('wrong_key',wrong)]:
     got=ca.p_eval('AK',cc,ro,y,side,credential,payload,r['detection_validation']['threshold']);assert got==saved[k],(i,attack,level,seed,k)
    checks.append(dict(kind='AK_parent_native_replay',repeat=i,attack=attack,level=level,seed=seed,positive_and_negative_exact=True))
# p.budget_ticks is unused inside current B2Mark embedding/detection; keep the exporter fixed.
for i in range(3):
 path=f'results/rp1_domain_expansion_v5/execution/D21/B2Mark/validation/r{i}/record.json'
 c,o,r,w,side,key,payload=comp.pres.build({'dataset':'D21','method':'B2Mark'},path)
 node=next(n for n in m.nodes(o) if 'coords' in n.__dict__)
 references=[]
 for budget in (5,10,20):
  node.p=dict(node.p,budget_ticks=budget)
  proposed,ss,_=o.embed(c['x'],key,payload);candidate=c['rep'].decode(c['rep'].project(proposed.reshape(c['raw'].shape),c['rep'].encode(c['raw']),10)).astype(c['raw'].dtype)
  score=comp.pres.evaluate('B2Mark',c,o,candidate,ss,key,payload,r['detection_validation']['threshold'])
  assert np.array_equal(candidate,w);references.append((A.fingerprint(proposed),score))
 assert all(x==references[0] for x in references)
 checks.append(dict(kind='B2Mark_unused_method_budget',repeat=i,tested_values=[5,10,20],proposal_saved_output_and_score_identical=True,export_projection_budget_fixed=10))
u.write(ROOT/'reports/rp1_nonqim_joint_v1/targeted_verification.json',dict(status='passed',checks=checks,
 sources={str(p.relative_to(ROOT)):A.sha(p) for p in [Path(__file__),ROOT/'src/watermark/benchmark/coverage2_methods.py',ROOT/'src/watermark/benchmark/methods.py']},
 note='B2Mark check varies method.p only. It does not claim that changing the external export projection budget would be ineffective.'))
print('PASSED',len(checks),'checks')
