"""Complete seven skipped BC validation registrations without changing frozen history."""
from pathlib import Path
import csv,json,hashlib,sys,time,platform
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import classic_numeric_v1 as bc
from watermark.benchmark.classic_execution_v2 import zero_features as optimized
from watermark.benchmark.zero_numeric_v8 import content_hash,hash_json
REFERENCE=bc.zero_features
OUT=ROOT/'results/rp1_bc2009_completion_v1';CFG=ROOT/'configs/rp1/bc2009_completion_v1';REP=ROOT/'reports/rp1_bc2009_completion_v1'
IDS=['D03','D04','D09','D11','D13','D15','D21'];METHOD=bc.BC
for p in [OUT,CFG,REP]:p.mkdir(parents=True,exist_ok=True)
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seed(*parts):return hashlib.sha256('|'.join(map(str,('covertype-v1',)+parts)).encode()).digest()
mp=ROOT/'configs/rp1/coverage_scale_v1/mapping.json'
mapping={r['dataset']:r for r in json.loads(mp.read_text()) if r['phase']=='validation' and r['dataset'] in IDS}
files=[mp,Path(__file__),ROOT/'src/watermark/benchmark/classic_numeric_v1.py',ROOT/'src/watermark/benchmark/classic_execution_v2.py']
for did,m in mapping.items():
 files += [ROOT/m['metadata_path'],(ROOT/m['metadata_path']).parent/'prepared.npz']
 files += [ROOT/'results/rp1_coverage_scale_v1/zero'/did/'DCT2018-adapted/validation/r0'/f for f in ['certificate.json','record.json']]
protocol=dict(version='bc2009-pending-validation-v1',datasets=IDS,phase='validation',repeats=[0,1,2],wrong_key_families=list(range(9)),
 decision='Keep original signed-int64 MSB encoding and exact certificate verification. No threshold or encoding changes.',
 sample='Reuse frozen coverage-scale mapping, original train-fitted quantum and original key identities; no model runs.',
 tests=['same_data','different_values_same_ids','one_cell_change','wrong_key (9)','certificate_tampering','sign_flip_diagnostic'],
 criterion='Self acceptance is necessary but insufficient. Constant feature plus changed-content acceptance confirms encoding degeneracy.',
 input_policy='Raw floating-point data remain unchanged; integer conversion occurs only inside feature extraction.',
 sign_flip_policy='Synthetic mechanism control only, not a feasible-domain robustness attack.',
 repetitions='Three frozen credential identities match existing validation protocol; no new repetitions or tuning.',
 source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},python=platform.python_version(),numpy=np.__version__)
p=CFG/'protocol.json'
if p.exists():assert json.loads(p.read_text())==protocol,'Existing protocol differs; use a new version'
else:write(p,protocol)
summary=[];all_records=[]
master=list(csv.DictReader((ROOT/'reports/rp1_nonqim_joint_v1/results_master.csv').open(encoding='utf-8-sig')))
for did in IDS:
 t0=time.monotonic();m=mapping[did];folder=(ROOT/m['metadata_path']).parent
 with np.load(folder/'prepared.npz',allow_pickle=False) as a:
  values=a['values'];idx=np.asarray(m['support_indices']);neg=np.asarray(m['negative_indices'])
  raw=values[idx];other=values[neg].reshape(m['numeric_rows'],-1).copy();n=len(values)
  original=a['row_ids'][idx].astype(str) if 'row_ids' in a else idx.astype(str)
  x=raw.reshape(m['numeric_rows'],-1).copy()
 inner=tuple(raw.shape[1:-1]);ids=np.array([json.dumps([str(r),*co],separators=(',',':')) for r in original for co in np.ndindex(inner)]) if inner else original
 assert len(set(ids))==len(x) and not set(idx)&set(neg)
 refpath=ROOT/'results/rp1_coverage_scale_v1/zero'/did/'DCT2018-adapted/validation/r0'
 ref=json.loads((refpath/'record.json').read_text());refcert=json.loads((refpath/'certificate.json').read_text())
 q=np.array(refcert['quantum']);cols=refcert['columns'];datahash=content_hash(x,ids)
 assert datahash==ref['data_hash'] and hash_json(sorted(map(str,ids)))==refcert['row_id_set_hash']
 assert list(x.shape)==refcert['shape']
 changedhash=content_hash(other,ids);assert changedhash!=datahash
 ticks=np.rint(x/q);nticks=np.rint(other/q)
 assert np.isfinite(ticks).all() and np.isfinite(nticks).all() and max(abs(ticks).max(),abs(nticks).max())<2**62
 assert (ticks>=0).all() and (nticks>=0).all()
 edit=ref['integrity_edit'];altered=x.copy();altered[edit['row'],edit['column']]+=edit['amount']
 assert content_hash(altered,ids)!=datahash
 flipped=-np.maximum(np.abs(x),q)
 f=OUT/did;f.mkdir(exist_ok=True);np.savez_compressed(f/'inputs.npz',original=x,different=other,ids=ids,quantum=q,columns=np.array(cols),support_indices=idx,negative_indices=neg)
 rows=[]
 for repeat in range(3):
  key=seed('zero',did,'validation',repeat);keywrong=[seed('zero-wrong-key',did,'validation',repeat,k) for k in range(9)]
  # Independently compare the execution optimization with reference algorithm on actual input.
  expected_features=REFERENCE(METHOD,x,ids,key,q)
  assert optimized(METHOD,x,ids,key,q)==expected_features
  bc.zero_features=optimized
  cert=bc.register(METHOD,x,ids,key,cols,q);rpath=f/f'r{repeat}';write(rpath/'certificate.json',cert)
  frozen=json.loads((rpath/'certificate.json').read_text());expected=frozen['certificate_sha256']
  out=[]
  for case,candidate in [('same_data',x),('different_values_same_ids',other),('one_cell_change',altered),('sign_flip_diagnostic',flipped)]:
   out.append(dict(case=case,content_changed=content_hash(candidate,ids)!=datahash,**bc.verify(candidate,ids,key,frozen,expected,cols)))
  for k,kval in enumerate(keywrong):out.append(dict(case='wrong_key',family=k,**bc.verify(x,ids,kval,frozen,expected,cols)))
  out.append(dict(case='certificate_tampering',**bc.verify(x,ids,key,dict(frozen,owner='forged'),expected,cols)))
  bits=[b for bs in frozen['features'].values() for b in bs]
  degenerate=not any(bits) and any(z['accepted'] for z in out if z['case']=='different_values_same_ids')
  assert content_hash(x,ids)==datahash
  record=dict(dataset=did,method=METHOD,phase='validation',repeat=repeat,key_hex=key.hex(),status='encoding_degenerate' if degenerate else 'evaluated_including_failures',
    support_shape=list(raw.shape),numeric_shape=list(x.shape),columns=cols,quantum=q.tolist(),data_hash=datahash,different_content_hash=changedhash,
    positive_tick_range=[float(ticks.min()),float(ticks.max())],different_tick_range=[float(nticks.min()),float(nticks.max())],
    feature_bits=len(bits),feature_ones=sum(bits),modified_cells=0,integrity_edit=edit,outcomes=out,optimized_matches_reference=True,
    certificate_bytes=(rpath/'certificate.json').stat().st_size,certificate_sha256=sha(rpath/'certificate.json'),inputs_sha256=sha(f/'inputs.npz'),protocol_sha256=sha(CFG/'protocol.json'),
    history_status='known_encoding_degeneracy; skipped full validation',attack_sweep='not performed; this is missing validation completion')
  write(rpath/'record.json',record);rows.append(record);all_records.append(record)
 def counts(case):
  o=[o for r in rows for o in r['outcomes'] if o['case']==case];return sum(bool(x['accepted']) for x in o),len(o)
 name=next(x['dataset_name'] for x in master if x['dataset']==did)
 sr={'数据集编号':did,'数据集':name,'输入形状':'×'.join(map(str,raw.shape)),'核验表形状':'×'.join(map(str,x.shape)),'特征位数':rows[0]['feature_bits'],'特征1数量':rows[0]['feature_ones']}
 for case,label in [('same_data','原数据接受'),('different_values_same_ids','不同内容误接受'),('one_cell_change','单值修改后误接受'),('wrong_key','错误密钥误接受'),('certificate_tampering','篡改证书误接受'),('sign_flip_diagnostic','变号诊断接受')]:
  a,b=counts(case);sr[label+'次数']=a;sr[label+'核验次数']=b;sr[label+'率百分比']=100*a/b
 sr.update({'结论':'已实测编码退化' if all(r['status']=='encoding_degenerate' for r in rows) else '需复查','记录目录':str(f.relative_to(ROOT))})
 summary.append(sr);print(did,name,sr['结论'],'different=',counts('different_values_same_ids'),'wrong-key=',counts('wrong_key'),'seconds=',round(time.monotonic()-t0,2),flush=True)
for rel,digest in protocol['source_sha256'].items():assert sha(ROOT/rel)==digest,rel
with (REP/'七数据集核验结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
write(REP/'summary.json',summary)
write(REP/'verification.json',dict(status='VERIFIED',datasets=7,certificates=len(all_records),checks=sum(len(r['outcomes']) for r in all_records),
 unchanged_frozen_inputs_and_implementation=True,original_support_hashes_match=True,optimized_reference_exact=True,
 counts=dict(degenerate=sum(r['status']=='encoding_degenerate' for r in all_records)),protocol=str((CFG/'protocol.json').relative_to(ROOT))))
print('COMPLETE',REP,flush=True)
