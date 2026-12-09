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
    c=read(ROOT/'configs/rp1/k1_extensions_v4.json');out=ROOT/c['output']
    manifest=read(out/'run_manifest.json');summary=read(out/'run_summary.json')
    assertions=[]
    def check(ok,label):
        if not ok:raise AssertionError(label)
        assertions.append(label)
    for p,h in manifest['input_sha256'].items():
        check(sha(ROOT/p)==h,'frozen '+p)
    key=bytes.fromhex(manifest['key_hex']);expected=np.unpackbits(np.frombuffer(bytes.fromhex(manifest['payload_hex']),np.uint8))
    fits=0;reused_fits=0;score_count=0;reused_scores=0;decoded_count=0;failed=[]
    for r in summary['conditions']:
        path=out/r['condition'];d=r['dataset'];stage=r['stage'];method=r['method']
        base=ROOT/c['original_results']/d;spec=c['datasets'][d];task=read(ROOT/spec['config'])
        tr=dict(np.load(base/'data/train.npz',allow_pickle=False));te=dict(np.load(base/'data/test.npz',allow_pickle=False))
        host=te if stage=='S1' else tr;raw=host['x'];ids=host['row_id'];cols=spec['mutable_indices'][:1] if method=='ATBaM-lattice64-v1' else spec['mutable_indices']
        feature_names=task['data']['features'];names=[feature_names[j] for j in cols]
        sd=tr['x'].std(0,ddof=0);q=np.array(r['quantum']);wmx=read_carrier(path/'watermarked/carrier.csv',feature_names)
        before={v['family']:v['metrics'] for v in read(base/'raw_quality.json')['results']}
        ticks=np.rint(wmx[:,cols]/q).astype(np.int64);votes=np.zeros((64,2),int)
        if method=='ATBaM-lattice64-v1':
            for i,rid in enumerate(ids):
                h=hashlib.sha256()
                for part in [f'{d}/{rid}',key,8]:
                    b=part if isinstance(part,bytes) else str(part).encode()
                    h.update(len(b).to_bytes(8,'big'));h.update(b)
                value=int.from_bytes(h.digest(),'big')
                votes[value%64,(int(ticks[i,0])>>(value%3))&1]+=1
            scrambled=(votes[:,1]>=votes[:,0]).astype(int)
            # Independently form the source-to-destination map of five Arnold steps.
            bits=[];counts=[]
            for index in range(64):
                row,col=divmod(index,8)
                for _ in range(5):row,col=(row+col)%8,(row+2*col)%8
                bits.append(int(scrambled[8*row+col]));counts.append(int(votes[8*row+col].sum()))
        else:
            for i,rid in enumerate(ids):
                root=hmac.new(key,f'{d}/{rid}'.encode(),'sha256').digest()
                values=[int.from_bytes(hmac.new(root,k.to_bytes(4,'big'),'sha256').digest(),'big') for k in range(1,6)]
                column=values[1]%len(cols);index=values[4]%64;mask=values[3]%2
                votes[index,(int(ticks[i,column])&1)^mask]+=1
            bits=np.where(votes[:,0]>votes[:,1],0,np.where(votes[:,1]>votes[:,0],1,-1)).tolist()
            counts=votes.sum(1).tolist()
        check(min(counts)>1 and sum(counts)==len(raw),r['condition']+' multi-record native support')
        check(r['embedding']['selected_scalar_cells']==len(raw),r['condition']+' selected support')
        divisor=4.5 if method=='ATBaM-lattice64-v1' else 1.5
        check(np.array_equal(q,r['alpha']*sd[cols]/divisor),r['condition']+' frozen quantum')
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
                mask=sd>0
                nrmse=float(np.sqrt(np.mean(((y-raw)[:,mask]/sd[mask])**2)))
                check(abs(nrmse-input_record['budget_contract']['nrmse'])<1e-12,r['condition']+' independent NRMSE')
                check(nrmse<=r['alpha']+1e-12,r['condition']+' registered B')
                check(np.array_equal(raw[:,~mask],y[:,~mask]),r['condition']+' constant fields unchanged')
                check(np.all(abs(y-raw)<=r['alpha']*sd+32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(raw),abs(y)))),r['condition']+' budget')
            for v in r.get(result_key,[]):
                if v['status']!='completed':continue
                family=v['family'];is_reused=branch=='representation_control' and r.get('representation_reused',False)
                folder=(ROOT/r['representation_reference']/family) if is_reused else path/branch/family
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
                    check(v['fit_count']==1,r['condition']+' S2 one fit')
                    if is_reused:reused_fits+=1
                    else:fits+=1
                    check(sha(folder/'model.joblib')==v['model_sha256'],r['condition']+' S2 model hash')
                    model=joblib.load(folder/'model.joblib')
                    if family in ['LR','SVM']:
                        check(model['scale'].n_samples_seen_==len(y) and np.allclose(model['scale'].mean_,y.mean(0),rtol=1e-12,atol=1e-12),r['condition']+' scaler fit on branch train only')
                if is_reused:reused_scores+=1
                else:score_count+=1
    check(fits==54 and score_count==108 and decoded_count==24 and reused_scores==36 and reused_fits==18,'expected new and reused work counts')
    record={'status':'passed','checks':len(assertions),'read_only':True,'fits_or_predictions_executed':0,
            'new_saved_training_fits_verified':fits,'new_score_records_verified':score_count,'reused_training_fits_verified':reused_fits,'reused_score_records_verified':reused_scores,
            'independent_ber_records_verified':decoded_count,'incomplete_conditions':failed,'assertions':assertions}
    write_json(out/'independent_verification.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='assertions'},ensure_ascii=False))


if __name__=='__main__':verify()
