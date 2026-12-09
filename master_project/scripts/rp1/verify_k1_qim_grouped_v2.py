"""Read saved artifacts only; independently check BER, scores and training inputs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv
import hashlib
import hmac
import json
import sys
import joblib
import numpy as np
from k1_data_adapter import ROOT,read_carrier,sha,write_json,check_input


def verify():
    read=lambda p:json.loads(Path(p).read_text())
    c=read(ROOT/'configs/rp1/k1_qim_grouped_v2.json');out=ROOT/c['output']
    manifest=read(out/'run_manifest.json');summary=read(out/'run_summary.json')
    assertions=[]
    def check(ok,label):
        if not ok:raise AssertionError(label)
        assertions.append(label)
    for p,h in manifest['input_sha256'].items():
        check(sha(ROOT/p)==h,'frozen '+p)
    key=bytes.fromhex(manifest['key_hex']);expected=np.unpackbits(np.frombuffer(bytes.fromhex(manifest['payload_hex']),np.uint8))
    fits=0;score_count=0;decoded_count=0;failed=[]
    for r in summary['conditions']:
        path=out/r['condition'];d=r['dataset'];stage=r['stage'];method=r['method']
        base=ROOT/c['original_results']/d;spec=c['datasets'][d];task=read(ROOT/spec['config'])
        tr=dict(np.load(base/'data/train.npz',allow_pickle=False));te=dict(np.load(base/'data/test.npz',allow_pickle=False))
        host=te if stage=='S1' else tr;raw=host['x'];ids=host['row_id'];cols=spec['mutable_indices']
        feature_names=task['data']['features'];names=[feature_names[j] for j in cols]
        sd=tr['x'].std(0,ddof=0);q=np.array(r['quantum']);wmx=read_carrier(path/'watermarked/carrier.csv',feature_names)
        before={v['family']:v['metrics'] for v in read(base/'raw_quality.json')['results']}
        if method=='QIM-grouped64-v2':
            schedule=[]
            for i,rid in enumerate(ids):
                for j,col in enumerate(names):
                    identity=f'{d}/{stage}|{d}/{rid}|{col}'.encode()
                    tag=hmac.new(key,b'K1-QIM/position/'+identity,hashlib.sha256).digest()
                    random=hmac.new(key,b'K1-QIM/dither/'+identity,hashlib.sha256).digest()
                    schedule.append((tag,f'{d}/{rid}',col,i,j,int.from_bytes(random[:8],'big')/2**64))
            ordered=sorted(schedule);bits=[];sizes=[]
            for group in np.array_split(np.arange(len(ordered)),64):
                evidence=[]
                for index in group:
                    _,_,_,i,j,u=ordered[index]
                    t=wmx[i,cols[j]]/q[j]-2*u
                    even=2*np.rint(t/2);odd=2*np.rint((t-1)/2)+1
                    evidence.append((t-even)**2-(t-odd)**2)
                value=float(np.mean(evidence));bits.append(1 if value>0 else 0 if value<0 else -1);sizes.append(len(group))
            check(sizes==r['embedding']['group_sizes'],r['condition']+' all 64 group sizes')
            check(sum(sizes)==len(raw)*len(cols)==r['embedding']['selected_scalar_cells'],r['condition']+' complete registered support')
            check(max(sizes)-min(sizes)<=1 and min(sizes)>1,r['condition']+' balanced multi-cell groups')
        else:
            ticks=np.rint(wmx[:,cols]/q).astype(np.int64);votes=np.zeros((64,2),int)
            for i,rid in enumerate(ids):
                first=hashlib.sha256(key+f'{d}/{rid}'.encode()).digest()
                v1=int.from_bytes(first,'big');v2=int.from_bytes(hashlib.sha256(key+first).digest(),'big')
                j=v2%len(cols);k=v1%64;value=(int(ticks[i,j])&1)^(v1%2)
                votes[k,value]+=1
            bits=np.where(votes[:,0]>votes[:,1],0,np.where(votes[:,1]>votes[:,0],1,-1)).tolist()
        check(bits==r['recovery']['extracted_bits'],r['condition']+' independent decoded bits')
        errors=int(np.sum(np.array(bits)!=expected));decoded_count+=1
        check(errors==r['recovery']['errors'] and errors/64==r['recovery']['ber'],r['condition']+' BER denominator')
        if r['status']!='completed':failed.append(r['condition'])
        for branch,result_key in [('watermarked','watermark_results'),('representation_control','representation_results')]:
            if not (path/branch/'carrier.csv').exists():continue
            y=read_carrier(path/branch/'carrier.csv',feature_names)
            input_record=read(path/branch/'input_checks.json')
            check(sha(path/branch/'carrier.csv')==input_record['csv_sha256'],r['condition']+' '+branch+' carrier hash')
            check(np.array_equal(np.load(path/branch/'row_ids.npy',allow_pickle=False),ids),r['condition']+' identities')
            check(np.array_equal(np.load(path/branch/'proposal.npy',allow_pickle=False),y),r['condition']+' saved proposal')
            immutable=[j for j in range(raw.shape[1]) if j not in cols]
            check(np.array_equal(y[:,immutable],raw[:,immutable]),r['condition']+' immutable fields')
            if input_record['status']=='valid':
                check(check_input(d,y)['passed'],r['condition']+' hard constraints')
                check(np.all(abs(y-raw)<=r['alpha']*sd+32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(raw),abs(y)))),r['condition']+' budget')
            for v in r.get(result_key,[]):
                if v['status']!='completed':continue
                family=v['family'];folder=path/branch/family
                with (folder/'paired_predictions.csv').open() as f:rows=list(csv.DictReader(f))
                check([a['row_id'] for a in rows]==list(te['row_id']),r['condition']+' prediction identities')
                true=np.array([int(a['true_code']) for a in rows]);pred=np.array([int(a['candidate_prediction']) for a in rows])
                orig=np.array([int(a['original_prediction']) for a in rows])
                check(np.array_equal(true,te['y']),r['condition']+' clean labels')
                k=len(task['data']['classes']);cm=np.zeros((k,k),int)
                for a,b in zip(true,pred):cm[a,b]+=1
                tp=np.diag(cm);den=cm.sum(0)+cm.sum(1)
                macro=float(np.divide(2*tp,den,out=np.zeros(k,float),where=den>0).mean());acc=float(tp.sum()/len(true))
                check(abs(macro-v['metrics']['macro_f1'])<1e-14 and abs(acc-v['metrics']['accuracy'])<1e-14,r['condition']+' '+branch+' '+family+' manual scores')
                check(cm.tolist()==v['metrics']['confusion_matrix'],r['condition']+' manual confusion')
                check(abs(v['macro_f1_drop_pp']-100*(before[family]['macro_f1']-macro))<1e-12,r['condition']+' signed drop')
                if stage=='S1':
                    check(v['fit_count']==0 and int(np.sum(pred!=orig))==v['prediction_changed_count'],r['condition']+' S1 frozen model')
                    sel=read(base/'selected_models.json')['selected'][family]
                    check(v['model_sha256']==sel['model_sha256'],r['condition']+' original model hash')
                else:
                    check(v['fit_count']==1,r['condition']+' S2 one fit');fits+=1
                    check(sha(folder/'model.joblib')==v['model_sha256'],r['condition']+' S2 model hash')
                    model=joblib.load(folder/'model.joblib')
                    if family in ['LR','SVM']:
                        check(model['scale'].n_samples_seen_==len(y) and np.allclose(model['scale'].mean_,y.mean(0),rtol=1e-12,atol=1e-12),r['condition']+' scaler fit on branch train only')
                score_count+=1
    record={'status':'passed','checks':len(assertions),'read_only':True,'fits_or_predictions_executed':0,
            'saved_training_fits_verified':fits,'score_records_verified':score_count,
            'independent_ber_records_verified':decoded_count,'incomplete_conditions':failed,'assertions':assertions}
    write_json(out/'independent_verification.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='assertions'},ensure_ascii=False))


if __name__=='__main__':verify()
