"""Complete three unexecuted fixed-profile Farfoura conditions; no retries."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,csv,hashlib,argparse,shutil,warnings,time
import numpy as np
import joblib
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'scripts/rp1'),str(R/'src')]
from farfoura_rowwise_v2 import embed,extract,layout
from benchmark_contract_v1 import require_admission,native_information_bits,score_information_bits,budget_metrics
from k1_data_adapter import write_carrier,validate_watermark_input
from run_k1_baselines import make_model,scores
O=R/'reports/rp1_farfoura_classification_completion_20261117_v1';CFG=R/'configs/rp1/farfoura_classification_completion_20261117_v1.json';METHOD='Farfoura-rowwise64-k1-completion-v1'
def rd(p):return json.loads(Path(p).read_text())
def wr(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def claim(p):
 with Path(p).open('x') as f:f.write('{"automatic_retry":false}')
def rel(p):return str(Path(p).relative_to(R))
def records(p):return list(csv.DictReader(Path(p).open()))
def inp(d,s):
 b=R/'reports/rp1_k1_baselines_20261114'/d;tr=dict(np.load(b/'data/train.npz'));te=dict(np.load(b/'data/test.npz'));pa=tr if s=='S2' else te
 cols=[1,7,10,11,12,13,14,15] if d=='dry_bean' else [0,2,3,4,6,7];meta=rd(b/'data/preparation.json');sd=tr['x'].std(0);q=.01*sd[cols]/10.5;ids=np.array([d+'/'+str(i) for i in pa['row_id']]);control=R/'reports/rp1_k1_remaining_20261115_v7/shared_representation_controls'/d/'div10.5/a0.01'/s
 assert np.array_equal(sd,np.array(rd(control/'input_checks.json')['training_std']))
 conv=pa['x'].copy();conv[:,cols]=np.rint(conv[:,cols]/q)*q;assert np.array_equal(conv,np.load(control/'proposal.npy'))
 return b,tr,te,pa,cols,meta,sd,q,ids,control

def prepare():
 assert not (O/'run_manifest.json').exists()
 cfg=dict(method=METHOD,core='scripts/rp1/farfoura_rowwise_v2.py',authorization='用户要求修复分类未完/未测条件；未完无法在固定配置下修复的可排除。仅补齐Farfoura三个未执行条件。',conditions=[{'dataset':d,'stage':s} for d,s in [('dry_bean','S1'),('dry_bean','S2'),('htru2','S2')]],alpha=.01,gamma=1,budget_ticks=10,quantum='alpha*original training SD/10.5',bits=64,seed=20261114,repeats=1,automatic_retry=False,original_retraining=0,conversion='reuse exact div10.5 saved arrays, models and scores',no_attacks=True,output=rel(O))
 wr(CFG,cfg)
 # Same mechanism; verify the newly used eight-column path on synthetic data only.
 ids=[f'synthetic-completion/{i}' for i in range(4096)];cols=[f'f{i}' for i in range(8)];key=b'synthetic';x=np.full((4096,8),201.)
 for i,j,g,p in layout(ids,cols,key):x[i,j]=(-400 if i%2 else 300)+max(1,min(p,98))
 message=bytes.fromhex('0755701c4408ac04');y,side,diag=embed(x,ids,cols,key,message,np.ones(8));n=extract(y,ids,cols,key,np.ones(8),side)
 assert n['bits']==np.unpackbits(np.frombuffer(message,np.uint8)).tolist() and np.all((x!=y).sum(1)<=1)
 wr(O/'synthetic_check.json',dict(status='PASS',columns=8,rows=4096,ber=0,one_selected_attribute_per_record=True))
 paths=[CFG,Path(__file__),R/'scripts/rp1/farfoura_rowwise_v2.py',R/'scripts/rp1/benchmark_contract_v1.py',R/'scripts/rp1/k1_data_adapter.py',R/'scripts/rp1/run_k1_baselines.py']
 for c in cfg['conditions']:
  b,tr,te,pa,co,me,sd,q,ids,ct=inp(c['dataset'],c['stage'])
  paths+=list((b/'data').glob('*'))+[b/'selected_models.json',b/'raw_quality.json',b/'raw_predictions.csv']+list(ct.rglob('*'))
  for selected in rd(b/'selected_models.json')['selected'].values():paths.append(b/'candidates'/selected['id']/'model.joblib')
 registry=R/'configs/rp1/benchmark_registry_v1.json';(O/'before').mkdir(exist_ok=True);shutil.copy2(registry,O/'before'/registry.name)
 reg=rd(registry);assert not any(r['id']==METHOD for r in reg['methods'])
 entry=dict(id=METHOD,aliases=[],status='admitted',canonical_method='Farfoura-PEE',datasets=['dry_bean','htru2'],stages=['S1','S2'],reason='固定逐记录核心与原参数，补齐三个尚未执行条件；HTRU2 S1不重复。8字段合成检查通过。',information_bits=64,native_output={'field':'bits','reviewed':True},source=cfg['core'],runner=rel(Path(__file__)),approved_source_sha256={rel(p):sha(p) for p in paths[:6]},approval_scope=cfg['conditions'])
 reg['methods'].append(entry);wr(registry,reg);paths.append(registry)
 wr(O/'run_manifest.json',{'files':{rel(p):sha(p) for p in paths if p.is_file()},'protocol':cfg});print('PREPARED',flush=True)
def validate():
 for p,h in rd(O/'run_manifest.json')['files'].items():assert sha(R/p)==h,p

def run():
 validate();claim(O/'batch_started.json');out=[];rows=[]
 key=hashlib.sha256(b'K1-utility-20261114/key').digest();payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
 for c in rd(CFG)['conditions']:
  d,s=c['dataset'],c['stage'];require_admission(METHOD,d,s)
  dest=O/d/s;dest.mkdir(parents=True);claim(dest/'started.json')
  b,tr,te,pa,cols,meta,sd,q,ids,control=inp(d,s);features=meta['features'];columns=[features[j] for j in cols]
  mod,side,diag=embed(pa['x'][:,cols],ids,columns,key,payload,q,gamma=1,budget_ticks=10);candidate=pa['x'].copy();candidate[:,cols]=mod
  write_carrier(dest/'carrier.csv',features,candidate);wr(dest/'receiver.json',side);np.save(dest/'row_ids.npy',pa['row_id'])
  saved=validate_watermark_input(d,dest/'carrier.csv',features,pa['row_id'],np.load(dest/'row_ids.npy'),pa['x'],cols);np.save(dest/'watermarked.npy',saved)
  native=extract(saved[:,cols],ids,columns,key,q,rd(dest/'receiver.json'));wr(dest/'native.json',native)
  recovery=score_information_bits(native_information_bits(METHOD,native,64),payload);budget=budget_metrics(pa['x'],saved,sd,cols,.01,.01);gate=recovery['ber']==0 and budget['budget_pass'] and budget['immutable_and_constant_fields_unchanged'] if 'immutable_and_constant_fields_unchanged' in budget else recovery['ber']==0 and budget['budget_pass']
  result=dict(dataset=d,stage=s,method=METHOD,core_method='Farfoura-rowwise64-v2',alpha=.01,recovery=recovery,budget=budget,embedding=diag,gate_passed=bool(gate),source=rel(dest/'result.json'),results=[])
  wr(dest/'result.json',result);print(d,s,'BER',recovery['ber'],'gate',gate,flush=True)
  if gate:
   selected=rd(b/'selected_models.json')['selected'];raw=records(b/'raw_predictions.csv');classes=meta['classes'];rawmetric={r['family']:r['metrics'] for r in rd(b/'raw_quality.json')['results']};cr=rd(control/'result.json')
   for fam in ['LR','HGB','SVM']:
    fd=dest/fam;fd.mkdir();claim(fd/'started.json');old=selected[fam];mp=b/'candidates'/old['id']/'model.joblib';assert sha(mp)==old['model_sha256']
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always')
     if s=='S1':model=joblib.load(mp)
     else:model=make_model(old);model.fit(saved,tr['y']);joblib.dump(model,fd/'model.joblib')
     pred=model.predict(saved if s=='S1' else te['x'])
    np.save(fd/'predictions.npy',pred);assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    metric=scores(te['y'],pred,classes);origin=np.array([int(r[fam]) for r in raw]);conv=next(r['metrics'] for r in cr['representation_results'] if r['family']==fam)
    with (fd/'paired_predictions.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['row_id','true_code','original_prediction','candidate_prediction']);w.writerows(zip(te['row_id'],te['y'],origin,pred))
    rr=dict(family=fam,metrics=metric,original_metrics=rawmetric[fam],conversion_metrics=conv,macro_f1_drop_pp=100*(rawmetric[fam]['macro_f1']-metric['macro_f1']),accuracy_drop_pp=100*(rawmetric[fam]['accuracy']-metric['accuracy']),prediction_changed_count=int((origin!=pred).sum()),fit_count=int(s=='S2'),predict_count=1,conversion_reused=True)
    wr(fd/'result.json',rr);result['results'].append(rr)
    rows.append({'数据集':'Dry Bean' if d=='dry_bean' else 'HTRU2','用途场景':'模型输入用途' if s=='S1' else '训练用途','算法':'Farfoura-rowwise','实现版本':METHOD,'强度α':.01,'模型':fam,'评价样本数':len(pred),'分类标签改变数':rr['prediction_changed_count'],'U08类别改变率（%）':100*rr['prediction_changed_count']/len(pred),'宏F1下降（百分点）':rr['macro_f1_drop_pp'],'分类决策保持':'逐项一致' if rr['prediction_changed_count']==0 else '发生变化','结果批次':'Farfoura修正版分类补齐20261117','来源':rel(dest/'result.json'),'逐样本证据':rel(fd/'paired_predictions.csv')})
  wr(dest/'result.json',result);out.append(result)
 wr(O/'summary.json',{'status':'completed','conditions':out,'formal_scores':len(rows),'new_training':sum(r['fit_count'] for c in out for r in c['results']),'new_embedding':3,'new_extraction':3,'reused_HTRU2_S1':True,'no_retry':True});wr(O/'classification_rows.json',rows);verify()
def verify():
 validate();checks=0
 for c in rd(O/'summary.json')['conditions']:
  dest=R/c['source'];d=dest.parent;assert score_information_bits(rd(d/'native.json')['bits'],hashlib.sha256(b'K1-utility-20261114/message').digest()[:8])==c['recovery'];checks+=1
  for rr in c['results']:
   ps=records(d/rr['family']/'paired_predictions.csv');pred=np.load(d/rr['family']/'predictions.npy');assert np.array_equal(pred,[int(r['candidate_prediction']) for r in ps]);assert scores(np.array([int(r['true_code']) for r in ps]),pred,rr['metrics']['class_order'])==rr['metrics'];checks+=2
 wr(O/'verification.json',{'status':'PASS','checks':checks,'source_files_unchanged':True,'verification_extractions':0,'verification_predictions':0});print('PASS',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','verify','validate']);globals()[p.parse_args().action]()
