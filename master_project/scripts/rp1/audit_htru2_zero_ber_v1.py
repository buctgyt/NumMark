"""Audit saved attacks and carrier positions. No embedding, decoding, or scoring run."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=ROOT/'reports/rp1_htru2_zero_ber_audit_20261115_v1';OUT.mkdir(exist_ok=True)
if (OUT/'delivery_manifest.json').exists():raise RuntimeError('Frozen audit')
FILES={};checks=0
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def track(p):
 p=Path(p);FILES[str(p.relative_to(ROOT))]=sha(p);return p
def read(p):return json.loads(track(p).read_text())
def array(p):return np.load(track(p),allow_pickle=False)
def dump(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def check(ok,label):
 global checks
 assert ok,label
 checks+=1
def csvdata(p):
 with track(p).open(newline='') as f:return np.array([[float(v) for v in r] for r in list(csv.reader(f))[1:]])
oldroot=ROOT/'reports/rp1_robustness_20261115_v1';current=read(ROOT/'reports/rp1_farfoura_robustness_20261115_v2/main_results.json')
methods=[]
for m in dict.fromkeys(r['method'] for r in current):
 if any(all(r['recovery']['ber']==0 for r in current if r['method']==m and r['attack']==a) for a in ['delete_random','noise','quantization']):methods.append(m)
check(len(methods)==10,'10 flagged methods')
sources={r['method']:r for r in read(oldroot/'sources.json') if r['dataset']=='htru2'}
meta=read(oldroot/'datasets/htru2/metadata.json');plans={r['id']:r for r in read(oldroot/'datasets/htru2/attacks.json')};noise=array(oldroot/'datasets/htru2/noise.npy');mask=array(oldroot/'datasets/htru2/attack_mask.npy');sd=np.array(meta['sd']);ids=np.asarray(meta['ids']);columns=meta['features'];key=hashlib.sha256(b'K1-utility-20261114/key').digest()
protected={}
for mp in ['run_manifest.json','result_manifest.json','delivery_manifest.json']:
 m=read(ROOT/'reports/rp1_farfoura_utility_20261115_v1'/mp)
 for p,h in m['files'].items():check(sha(ROOT/p)==h,p);protected[p]=h
# Position helpers only; no message bits are extracted from carriers.
from watermark.benchmark.classic_numeric_v1 import LiFingerprint
from watermark.benchmark.li2005_numeric_v1 import Li2005
from watermark.benchmark.image_payload_v2 import ImageMessage,ATBAM
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.image_payload_v4 import NumericalImageAdaptation,HU
from watermark.benchmark.literature_adapters_v8 import SelfIdentifying,digest
from watermark.benchmark.scpw_paper_v1 import Config,grouping
from watermark.benchmark.phimark_source_v1 import source_hash
from k1_phimark_adapter_v1 import keys
attack_checks=[];support=[];source_info=[];phi_detail={}
def placements(method,a,rawids,side):
 names=np.asarray(['htru2/'+str(i) for i in rawids]);n=len(names)
 if method.startswith('Li-T'):p=[(int(i),int(j),int(g)) for i,j,b,g,mask in LiFingerprint(names).positions(a,key)]
 elif method.startswith('Li2005'):p=[(int(i),int(j),int(g)) for i,j,b,g,mask in Li2005(names).positions(a,key)]
 elif method.startswith('ATBaM'):
  ii,jj,bb,kk=ImageMessage(ATBAM,names,fixed_column=0,gamma=1,epsilon=3,arnold_rounds=5).positions(a,key);p=list(zip(ii,jj,kk))
 elif method.startswith('Gort'):
  ii,jj,bb,kk,mm=CachedGort(names,gamma=1,attribute_fraction=1,lsb_range=3,msb_range=3).positions(a,key);p=list(zip(ii,jj,kk))
 elif method.startswith('Hu2009'):
  ii,jj,bb,kk,mm=NumericalImageAdaptation(HU,names)._row_positions(a.astype(np.int64),key);p=list(zip(ii,jj,kk))
 elif method.startswith('SelfID'):
  q,(u,inverse)=SelfIdentifying.components(a);g=np.array([int.from_bytes(digest('piece',int(s))[:4],'big')%32 for s in u])[inverse].reshape(a.shape);p=[(i,j,int(g[i,j])) for i in range(n) for j in range(a.shape[1])]
 elif method.startswith('SCPW'):
  cfg=Config(**side['config']);groups=grouping(np.asarray(rawids,dtype=np.int64),bytes.fromhex(side['key_hex']),64,cfg);p=[(i,0,g*cfg.bits_per_group+j) for i,g in enumerate(groups) if g>=0 for j in range(min(cfg.bits_per_group,64-g*cfg.bits_per_group))]
 else:raise ValueError(method)
 return {(str(names[int(i)]),int(j),int(g)) for i,j,g in p}
def occupancy(x,names,side):
 sk1,sk2=keys(key);out=[];sizes=[]
 for spec in side['attributes']:
  j=names.index(spec['column']);m=spec['m'];counts=np.zeros(m,int);bits=np.zeros((m,32),bool)
  for val in x[:,j]:
   token='0' if val==0 else format(float(val),'.17g');h=source_hash(token+sk1)
   if h%spec['e']:continue
   g=source_hash(sk1+str(h))%m;position=source_hash(sk2+str(source_hash(token+sk2)))%32;counts[g]+=1;bits[g,position]=True
  out.append(bits);sizes.append(counts)
 return np.concatenate(out),np.concatenate(sizes)
for method in methods:
 s=sources[method];base=ROOT/s['source'];br=read(base/'result.json');side={};sidepath=None
 for filename in ['extraction_side.json','side.json','receiver_certificate.json']:
  if (base/filename).exists():side=read(base/filename);sidepath=str((base/filename).relative_to(ROOT));break
 if method.startswith('PhiMark'):
  with array(base/'carrier.npz') as z:x=z['x'].copy()
 else:x=csvdata(base/'watermarked/carrier.csv')
 check(x.shape==(3580,8),'carrier shape')
 ix=[columns.index(c) for c in br.get('mutable_columns',[columns[i] for i in meta['cols']])]
 q=np.asarray(br.get('quantum',[]));a=x[:,ix] if method.startswith(('SCPW','PhiMark','CuiXu')) else np.rint(x[:,ix]/q)
 fullpos=None
 if not method.startswith(('QIM','PhiMark','CuiXu')):fullpos=placements(method,a,ids,side)
 if method.startswith('PhiMark'):fullmask,fullcount=occupancy(a,[columns[i] for i in ix],side)
 source_info.append(dict(method=method,source=s['source'],side_path=sidepath,side_fields=list(side),side_bytes=(base/Path(sidepath).name).stat().st_size if sidepath else 0,embedding=br.get('embedding',{}),baseline_bits=br['recovery']['information_bits'],baseline_ber=br['recovery']['ber']))
 rr=[r for r in current if r['method']==method and r['attack']!='baseline']
 for r in rr:
  aid=f'{r["attack"]}_{r["level"]:g}';plan=plans[aid];p=oldroot/'conditions'/s['id']/aid;orig=read(p/'result.json');attack=array(p/'attacked.npy');check(sha(p/'attacked.npy')==orig['attacked_sha256'],'attack hash')
  rows=np.asarray(plan['rows']);cc=np.asarray(plan['cols']);expected=x[np.ix_(rows,cc)].copy()
  if r['attack']=='noise':expected[mask]=x[mask]+r['level']*np.broadcast_to(sd,x.shape)[mask]*noise[mask]
  if r['attack']=='quantization':delta=r['level']*np.broadcast_to(sd,x.shape)[mask];expected[mask]=delta*np.rint(x[mask]/delta)
  check(np.array_equal(expected,attack),'saved attack equals frozen specification')
  actual=read(ROOT/r['source']);check(actual['recovery']==r['recovery'],'current score source')
  b=np.asarray(r['recovery']['extracted_bits']);truth=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:s['bits']//8],np.uint8));check(len(b)==s['bits'] and int((b!=truth).sum())==r['recovery']['errors'],'saved-bit arithmetic');check(r['recovery']['ber']==r['recovery']['errors']/s['bits'],'BER denominator')
  changed=int((attack!=x[np.ix_(rows,cc)]).sum());check(changed>0 if r['attack']!='delete_random' else len(rows)<len(x),'attack effective')
  attack_checks.append(dict(method=method,attack=r['attack'],level=r['level'],shape=list(attack.shape),changed_surviving_cells=changed,BER=r['recovery']['ber'],source=r['source'],attack_source=str((p/'attacked.npy').relative_to(ROOT)),checks='hash/formula/current-source/BER passed'))
  if r['attack']!='delete_random' or method.startswith('CuiXu'):continue
  if method.startswith('QIM'):
   n=read((ROOT/r['source']).parent/'native.json');counts=np.array(n['support_per_bit']);basis='saved receiver support; no receiver call';stable=True
  elif method.startswith('PhiMark'):
   pm,pc=occupancy(attack[:,ix],[columns[i] for i in ix],side);check(not np.any(pm&~fullmask),'deletion cannot introduce occupancy')
   lost=(pm!=fullmask).sum(0);phi_detail[str(r['level'])]=dict(partitions=len(pc),empty_partitions=int((pc==0).sum()),occupied_positions_lost_by_bit=lost.tolist(),maximum_lost_partitions_per_bit=int(lost.max()),majority_threshold=len(pc)/2,surviving_selected_values=int(pc.sum()),lost_fraction_max=float(lost.max()/len(pc)))
   continue
  else:
   ar=attack[:,ix] if method.startswith('SCPW') else np.rint(attack[:,ix]/q);pos=placements(method,ar,ids[rows],side);survivors=set('htru2/'+str(i) for i in ids[rows]);expectedpos={v for v in fullpos if v[0] in survivors};stable=pos==expectedpos;check(stable,'deletion position invariance');counts=np.bincount([g for _,_,g in pos],minlength=s['bits']);basis='position-only audit; no bit extraction'
  support.append(dict(method=method,deleted_fraction=r['level'],remaining_records=len(rows),support_total=int(counts.sum()),covered_bits=int((counts>0).sum()),information_bits=s['bits'],min_support=int(counts.min()),max_support=int(counts.max()),support_per_bit=counts.tolist(),mapping_stable=stable,basis=basis))
# PhiMark certificate-only arithmetic: neither an empty-input experiment nor receiver invocation.
ph=next(x for x in source_info if x['method'].startswith('PhiMark'));cert=read(ROOT/ph['side_path']);codes=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(v),np.uint8)) for a in cert['attributes'] for v in a['codes_hex']]);truth=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:4],np.uint8));candidate=(2*codes.sum(0)>=len(codes)).astype(int)
phi_detail['certificate_only_arithmetic']=dict(registered_partitions=len(codes),matched_positions=int((candidate==truth).sum()),message_bits=32,ties=int((2*codes.sum(0)==len(codes)).sum()),scope='algebra over saved certificate only; not a new attack or BER condition')
cui=read(ROOT/'reports/rp1_htru2_robustness_review_20261115_v3/feature_and_length_audit.json')['cuixu'];check(cui['mask_equals_payload'] and not any(cui['original_feature']),'Cui feature degeneracy confirmed')
for path in ['scripts/rp1/robustness_single_config_v1.py','scripts/rp1/qns_deletion_receivers_v4.py','scripts/rp1/k1_watermark_adapter.py','scripts/rp1/k1_message_extensions_v1.py','scripts/rp1/k1_message_extensions_v2.py','scripts/rp1/k1_remaining_adapters_v7.py','scripts/rp1/k1_scpw_adapter_v8.py','scripts/rp1/k1_phimark_adapter_v1.py','src/watermark/benchmark/classic_numeric_v1.py','src/watermark/benchmark/li2005_numeric_v1.py','src/watermark/benchmark/image_payload_v1.py','src/watermark/benchmark/image_payload_v2.py','src/watermark/benchmark/image_payload_v3.py','src/watermark/benchmark/image_payload_v4.py','src/watermark/benchmark/literature_adapters_v8.py','src/watermark/benchmark/scpw_paper_v1.py','src/watermark/benchmark/phimark_source_v1.py','src/watermark/benchmark/zero_numeric_v2.py']:
 track(ROOT/path)
track(Path(__file__))
for p,h in FILES.items():check(sha(ROOT/p)==h,p)
for p,h in protected.items():check(sha(ROOT/p)==h,p)
dump('attacks_checked.json',attack_checks);dump('deletion_support.json',support);dump('sources_reviewed.json',source_info);dump('phimark_structure.json',phi_detail);dump('cuixu_evidence.json',cui)
dump('source_manifest.json',dict(files=FILES,protected_files=protected))
dump('verification.json',dict(status='PASS',verification_status='ANALYZED: saved-artifact and code audit; no experiment rerun',checks=checks,methods=methods,attack_arrays_checked=len(attack_checks),saved_ber_scores_checked=len(attack_checks),new_embedding=0,new_extraction=0,new_attacks=0,new_training=0,new_predict=0,position_statistics_only=True,all_frozen_sources_unchanged=True))
print(json.dumps(read(OUT/'verification.json'),ensure_ascii=False))
for row in support:
 if row['deleted_fraction']==.9:print({k:v for k,v in row.items() if k!='support_per_bit'})
print('PhiMark90',phi_detail['0.9']);print('PhiMarkcert',phi_detail['certificate_only_arithmetic'])
