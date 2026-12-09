"""Independent saved-artifact replay; one validation record per method, all metadata."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_methods_v2 as runner
from scripts.rp1 import numerical_batch_v1 as base
from watermark.benchmark.numerical_adapters_v2 import Representation,make_method
from watermark.benchmark.runner import detect_case,derive
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
OUT=ROOT/'results/rp1_numerical_methods_v2_review'

def read(p):return json.loads(p.read_text())
def close(a,b):
    if isinstance(a,dict):
        for k in a:close(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):assert np.isclose(a,b,rtol=1e-10,atol=1e-12),(a,b)
    else:assert a==b,(a,b)

def main():
    cfg=read(runner.CONFIG); records=[(p,read(p)) for p in sorted(runner.OUT.glob('execution/*/*/*/r*/record.json'))]
    valid_digests=[base.sha(runner.CONFIG)]
    if cfg.get('compatible_configuration_sha256'):
        rev=cfg['serialization_revision'];oldpath=ROOT/rev['initial_protocol'];old=read(oldpath)
        assert base.sha(oldpath)==rev['initial_protocol_sha256']
        assert cfg['compatible_configuration_sha256']==[base.sha(oldpath)]
        for k in old:
            if k!='code':assert old[k]==cfg[k],k
        assert [k for k in old['code'] if old['code'][k]!=cfg['code'][k]]==['scripts/rp1/numerical_methods_v2.py']
        assert base.sha(ROOT/rev['initial_runner'])==old['code']['scripts/rp1/numerical_methods_v2.py']
        valid_digests.extend(cfg['compatible_configuration_sha256'])
    validation=[(p,r) for p,r in records if r.get('status')=='validation_complete_including_failures']
    provenance=[]
    for p,r in validation:
        assert r['configuration_sha256'] in valid_digests
        for rel,h in r['artifacts'].items():assert base.sha(ROOT/rel)==h
        cal=[]
        for rel,h in r['calibration_records'].items():
            assert base.sha(ROOT/rel)==h
            item=read(ROOT/rel);assert item['configuration_sha256']==r['configuration_sha256'];cal.append(item)
        threshold=freeze_threshold(cal)
        check=summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],threshold,cfg['false_rate_target'])
        close(check,r['detection_validation'])
        provenance.append(str(p.relative_to(ROOT)))
    # Rotate dataset choice across methods to avoid examining a single dataset only.
    selected=[]
    for i,name in enumerate(cfg['methods']):
        options=[(p,r) for p,r in validation if r['method']==name]
        if options:selected.append(options[(i*3)%len(options)])
    replays=[];task_datasets=set()
    for p,r in selected:
        did,phase=r['dataset'],r['phase'];a,m=base.load(did);x=a['values'];names=a['field_names'].astype(str).tolist()
        ints,lo,hi=base.constraints(m,names)
        train_mask=(a['split']==0)&a.get('eligible',np.ones(len(x),bool))
        rep=Representation.fit(x[train_mask],names,ints,tuple(np.flatnonzero(lo==0)))
        controls=runner.OUT/'baselines'/did/phase/'controls.npz'
        with np.load(controls,allow_pickle=False) as z:control=dict(z)
        with np.load(p.parent/'candidate.npz',allow_pickle=False) as z:candidate=dict(z)
        idx=candidate['indices'];np.testing.assert_array_equal(idx,control['indices'])
        assert np.all(a['split'][idx]==base.PHASES[phase])
        if 'eligible' in a:assert a['eligible'][idx].all()
        matrix=control['ticks'].reshape(-1,len(names));decoded=rep.encode(candidate['values']).reshape(matrix.shape)
        seq=x.shape[1] if x.ndim==3 else len(matrix) if did=='D16' else None
        ids=np.array([f'{did}/{phase}/row/{i}' for i in range(len(matrix))])
        method=make_method(r['method'],matrix,ids,a['field_names'],did+'/v2/'+phase,rep.encode(x[train_mask]).reshape(-1,len(names)),budget_ticks=cfg['budget_ticks'],sequence_length=seq)
        close(runner.clean(method.p),r['method_parameters'])
        root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{r["repeat"]}'
        key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
        side=read(p.parent/'side.json')
        close(detect_case(method,matrix,decoded,side,key,payload),r['positive'])
        close(detect_case(method,matrix,matrix,side,key,payload),r['unmarked_control'])
        for ni in (0,len(r['null_trials'])-1):
            null=r['null_trials'][ni];wrong=derive(root,label+'/'+r['method']+'/null/'+str(null['family']))
            replay=detect_case(method,matrix,decoded if null['input']=='marked' else matrix,side,wrong,payload)
            close(replay,{k:null[k] for k in replay})
        task_checked=False
        if did not in task_datasets:
            saved=x.copy();saved[idx]=candidate['values'];result=base.task(did,saved,phase)
            close(result['metrics'],r['task_metrics'])
            with np.load(p.parent/'prediction.npz',allow_pickle=False) as z:np.testing.assert_allclose(result['prediction'],z['prediction'],rtol=1e-12,atol=1e-12)
            task_datasets.add(did);task_checked=True
        replays.append(dict(dataset=did,method=r['method'],record=str(p.relative_to(ROOT)),task_replayed=task_checked,positive_clean_and_two_nulls_replayed=True))
    out=dict(validation_records_checked=len(validation),record_hashes_and_calibration_checked=provenance,representative_replays=replays,task_datasets_replayed=sorted(task_datasets),scope='independent saved-artifact replay; representative detector keys only; all available validation metadata/provenance; no repeated embeddings')
    base.write(OUT/'review.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('record_hashes_and_calibration_checked','representative_replays')},ensure_ascii=False))

if __name__=='__main__':main()
