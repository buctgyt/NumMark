"""User-authorized paired training-seed check, with frozen saved carriers."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import csv,hashlib,json,time,sys
import joblib,numpy as np,sklearn
from sklearn.metrics import f1_score,confusion_matrix
from threadpoolctl import threadpool_limits
from run_k1_baselines import make_model
from k1_data_adapter import read_carrier
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_paired_seed_check_20261123_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def load(p):return json.loads(p.read_text())
def score(ds,seed,y,a,b,origin):
    return dict(dataset=ds,seed=seed,n=len(y),original_macro_f1=float(f1_score(y,a,average='macro')),
        watermarked_macro_f1=float(f1_score(y,b,average='macro')),macro_f1_drop_pp=float((f1_score(y,a,average='macro')-f1_score(y,b,average='macro'))*100),
        changed=int(np.sum(a!=b)),correct_to_wrong=int(np.sum((a==y)&(b!=y))),
        change_pct=float(np.mean(a!=b)*100),nfr_pct=float(np.mean((a==y)&(b!=y))*100),
        original_cm=confusion_matrix(y,a).tolist(),watermarked_cm=confusion_matrix(y,b).tolist(),origin=origin)
OUT.mkdir(parents=True,exist_ok=True)
assert not (OUT/'started.json').exists(),'No repeat or automatic retry permitted'
plan=dict(authorization='User explicitly requested representative paired multiple-training-seed validation if under 30 minutes; overrides prior single-training-run restriction for this diagnostic only',
    scope='Saved ATBaM alpha=0.01 S2 carrier; fixed HGB configuration, split, message and key; no new embedding, extraction, attacks or tuning',
    seeds={'htru2':[20261114,20261115,20261116,20261117,20261118],'dry_bean':[20261114,20261115,20261116]},
    reuse_seed=20261114,new_fits=12,estimated_seconds=40,threads=1,python=sys.version,sklearn=sklearn.__version__,
    statistics='paired metrics across listed seeds; sample SD ddof=1; not independent data resamples',automatic_retry=False)
inputs={}; prepared={}
for ds,seeds in plan['seeds'].items():
    base=ROOT/'reports/rp1_k1_baselines_20261114'/ds
    wm=ROOT/'reports/rp1_k1_extensions_20261115'/ds/'ATBaM-lattice64-v1/a0.01/S2'
    task=ROOT/f'configs/rp1/k1_{ds}_task_v1.json';cfg=load(task)
    selected=load(base/'selected_models.json')['selected']['HGB']
    result=load(wm/'result.json');wr=load(wm/'watermarked/HGB/result.json')
    assert result['formal_comparison_eligible'] and result['recovery']['ber']==0
    assert wr['params']==selected['params'] and selected['params']['random_state']==20261114
    assert sha(wm/'watermarked/carrier.csv')==result['input_checks']['csv_sha256']
    files=[task,base/'selected_models.json',base/'data/train.npz',base/'data/test.npz',base/'data/split_manifest.csv',wm/'result.json',wm/'watermarked/HGB/result.json',wm/'watermarked/HGB/paired_predictions.csv',wm/'watermarked/carrier.csv',wm/'watermarked/row_ids.npy']
    inputs.update({str(p.relative_to(ROOT)):sha(p) for p in files})
    tr=np.load(base/'data/train.npz');te=np.load(base/'data/test.npz')
    x=read_carrier(wm/'watermarked/carrier.csv',cfg['data']['features'])
    assert x.shape==tr['x'].shape
    ids=np.load(wm/'watermarked/row_ids.npy')
    assert np.array_equal(ids.astype(str),tr['row_id'].astype(str))
    rr=list(csv.DictReader((wm/'watermarked/HGB/paired_predictions.csv').open()))
    y=np.array([int(r['true_code']) for r in rr]);assert np.array_equal(y,te['y'])
    assert np.array_equal(np.array([r['row_id'] for r in rr]),te['row_id'].astype(str))
    a=np.array([int(r['original_prediction']) for r in rr]);b=np.array([int(r['candidate_prediction']) for r in rr])
    prepared[ds]=(tr,te,x,selected,a,b)
inputs[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
dump(OUT/'plan.json',plan);dump(OUT/'input_manifest.json',inputs)
with (OUT/'started.json').open('x') as f:json.dump(dict(started=time.time()),f)
start=time.monotonic();results=[]
for ds,seeds in plan['seeds'].items():
    tr,te,x,selected,old_a,old_b=prepared[ds]
    results.append(score(ds,20261114,te['y'],old_a,old_b,'saved historical predictions'))
    for seed in seeds[1:]:
        folder=OUT/ds/str(seed);folder.mkdir(parents=True)
        dump(folder/'started.json',dict(seed=seed,started=time.time()))
        preds=[]
        for name,data in [('original',tr['x']),('watermarked',x)]:
            cand={**selected,'params':{**selected['params'],'random_state':seed}}
            model=make_model(cand);t=time.monotonic()
            with threadpool_limits(limits=1):model.fit(data,tr['y']);pred=model.predict(te['x'])
            joblib.dump(model,folder/f'{name}.joblib');np.save(folder/f'{name}_prediction.npy',pred)
            dump(folder/f'{name}_fit.json',dict(seed=seed,params=cand['params'],seconds=time.monotonic()-t,fit_count=1))
            preds.append(pred)
        r=score(ds,seed,te['y'],*preds,'new paired fits')
        r.update(original_labels_equal_historical=bool(np.array_equal(preds[0],old_a)),watermarked_labels_equal_historical=bool(np.array_equal(preds[1],old_b)))
        with (folder/'paired_predictions.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['row_id','true_code','original_prediction','candidate_prediction']);w.writerows(zip(te['row_id'],te['y'],*preds))
        dump(folder/'result.json',r);results.append(r);print(ds,seed,r['changed'],r['correct_to_wrong'],flush=True)
summary={}
for ds in plan['seeds']:
    rows=[r for r in results if r['dataset']==ds];summary[ds]={}
    for key in ['original_macro_f1','watermarked_macro_f1','macro_f1_drop_pp','change_pct','nfr_pct','changed','correct_to_wrong']:
        v=np.array([r[key] for r in rows]);summary[ds][key]=dict(mean=float(v.mean()),sample_sd=float(v.std(ddof=1)))
    summary[ds]['seeds']=[r['seed'] for r in rows]
    summary[ds]['predictions_identical_across_seeds']=all(r.get('original_labels_equal_historical',True) and r.get('watermarked_labels_equal_historical',True) for r in rows)
for p,h in inputs.items():assert sha(ROOT/p)==h,p
dump(OUT/'results.json',results);dump(OUT/'summary.json',summary)
dump(OUT/'completion.json',dict(status='completed',seconds=time.monotonic()-start,new_fits=12,new_watermark_runs=0,new_attack_runs=0,input_hashes_unchanged=True))
print(json.dumps(summary,ensure_ascii=False),flush=True)
