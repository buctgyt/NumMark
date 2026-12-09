"""Read-only saved-artifact verification. No embedding, fitting or prediction."""
from pathlib import Path
import csv,json,hashlib,collections
import numpy as np
from k1_data_adapter import ROOT,read_carrier,sha,write_json,validate_watermark_input
from k1_utility_gate_v1 import utility_gate
C=json.loads((ROOT/'configs/rp1/k1_remaining_v7.json').read_text());OUT=ROOT/C['output']
read=lambda p:json.loads(Path(p).read_text())
checks=0

def check(value,label):
    global checks
    if not value:raise AssertionError(label)
    checks+=1


def metric(y,p,k):
    cm=np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*np.diag(cm),den,out=np.zeros(k),where=den>0)
    return float(f.mean()),float(np.trace(cm)/len(y))


def verify_scores(rows,folder,stage,task,train,test,base):
    for row in rows:
        check(row['status']=='completed',str(folder)+' score status')
        dest=folder/row['family'];p=dest/'paired_predictions.csv'
        check(sha(p)==row['prediction_file_sha256'],str(p))
        with p.open() as handle:values=list(csv.DictReader(handle))
        check([v['row_id'] for v in values]==list(test['row_id']),'Prediction row identities')
        truth=np.array([int(v['true_code']) for v in values]);pred=np.array([int(v['candidate_prediction']) for v in values])
        original=np.array([int(v['original_prediction']) for v in values])
        check(np.array_equal(truth,test['y']),'Prediction labels')
        f,acc=metric(truth,pred,len(task['data']['classes']));f0,acc0=metric(truth,original,len(task['data']['classes']))
        for actual,expected in [(f,row['metrics']['macro_f1']),(acc,row['metrics']['accuracy']),
                                (100*(f0-f),row['macro_f1_drop_pp']),(100*(acc0-acc),row['accuracy_drop_pp'])]:
            check(abs(actual-expected)<1e-10,'Independent confusion-matrix metric')
        if stage=='S2':check(sha(dest/'model.joblib')==row['model_sha256'],'Saved trained model')
        else:
            check(not (dest/'model.joblib').exists(),'S1 does not train')
            selected=read(base/'selected_models.json')['selected'][row['family']]
            check(sha(base/'candidates'/selected['id']/'model.joblib')==row['model_sha256'],'Frozen S1 model')


def main():
    manifest=read(OUT/'run_manifest.json')
    for p,h in manifest['input_sha256'].items():check(sha(ROOT/p)==h,'New frozen input '+p)
    # Existing experiments and the previous formal selection retain their bytes.
    for batch in read(ROOT/'configs/rp1/benchmark_registry_v1.json')['completed_batches']:
        prior=ROOT/batch['output']/'run_manifest.json'
        if prior.parent==OUT:continue
        for p,h in read(prior)['input_sha256'].items():check(sha(ROOT/p)==h,'Prior frozen input '+p)
    gate=read(ROOT/'reports/rp1_k1_utility_gate_20261115/report_summary.json')
    for p,h in gate['source_sha256'].items():check(sha(ROOT/p)==h,'Prior result '+p)
    records=[];controls=set();fit_count=0
    payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
    for d,spec in C['datasets'].items():
        base=ROOT/C['original_results']/d;task=read(ROOT/spec['config']);features=task['data']['features']
        train=dict(np.load(base/'data/train.npz'));test=dict(np.load(base/'data/test.npz'));sd=train['x'].std(0)
        for m,p in C['numeric_adaptation'].items():
            alphas=C['budget_sd_fractions'][:1] if p['zero_watermark'] else C['budget_sd_fractions']
            for alpha in alphas:
                for stage in C['stages']:
                    folder=OUT/d/m/f'a{alpha:g}'/stage;r=read(folder/'result.json');records.append(r)
                    check(r['status'] in ('completed','utility_skipped','completed_zero_registration'),'No incomplete condition')
                    check((folder/'started.json').exists() and not (folder/'process_failure.json').exists(),'Single completed execution')
                    carrier=folder/'watermarked';host=test if stage=='S1' else train;x=host['x']
                    y=read_carrier(carrier/'carrier.csv',features)
                    check(sha(carrier/'carrier.csv')==r['input_checks']['csv_sha256'],'Saved CSV hash')
                    check(np.array_equal(y,np.load(carrier/'proposal.npy')),'Exact CSV round trip')
                    check(np.array_equal(host['row_id'],np.load(carrier/'row_ids.npy')),'Row identities')
                    validate_watermark_input(d,carrier/'carrier.csv',features,host['row_id'],np.load(carrier/'row_ids.npy'),x,spec['mutable_indices'])
                    check(True,'Field constraints')
                    delta=y-x;tol=32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(x),abs(y)))
                    check(np.all(abs(delta)<=alpha*sd+tol),'Per-cell bound')
                    nrmse=float(np.sqrt(np.mean((delta[:,sd>0]/sd[sd>0])**2)))
                    check(abs(nrmse-r['input_checks']['nrmse_all_fields_train_sd'])<1e-12,'NRMSE')
                    check(nrmse<=alpha+1e-12,'NRMSE bound')
                    native=read(folder/'native_extraction.json')
                    check(sha(folder/'native_extraction.json')==r['native_extraction_sha256'],'Native extraction hash')
                    check(sha(folder/'extraction_side.json')==r['extraction_side_sha256'],'Auxiliary hash')
                    bits=np.array(native[p['native_output']]);truth=np.unpackbits(np.frombuffer(payload[:p['information_bits']//8],np.uint8))
                    check(bits.shape==truth.shape and np.isin(bits,[-1,0,1]).all(),'Aligned native information bits')
                    errors=int(sum(bits!=truth));recovery=r['recovery']
                    check(errors==recovery['errors'] and errors/len(truth)==recovery['ber'],'Independent BER')
                    check(int(sum(bits==-1))==recovery['erasures_counted_as_errors'],'Erasures in BER')
                    eligible=errors==0 and r['input_checks']['status']=='valid'
                    check(eligible==utility_gate(r)['eligible']==r['formal_comparison_eligible'],'Gate decision')
                    if not eligible:
                        check(r['status']=='utility_skipped' and not r['watermark_results'] and not r['representation_results'],'Rejected score lists empty')
                        check(all(not (carrier/f).exists() for f in ('LR','HGB','SVM')),'No rejected model or prediction')
                        check('representation_reference' not in r,'No rejected control evaluation')
                    elif p['zero_watermark']:
                        check(np.array_equal(y,x),'Zero-watermark data identity')
                        check(not r['watermark_results'] and r['utility_identity_preserved'],'Zero watermark does not refit')
                    else:
                        check(len(r['watermark_results'])==3,'Three formal model scores')
                        verify_scores(r['watermark_results'],carrier,stage,task,train,test,base)
                        fit_count+=sum(v['fit_count'] for v in r['watermark_results'])
                        ref=ROOT/r['representation_reference']
                        expected=x.copy();mut=spec['mutable_indices'];q=alpha*sd[mut]/p['quantum_divisor']
                        expected[:,mut]=np.rint(x[:,mut]/q)*q
                        check(np.array_equal(expected,read_carrier(ref/'carrier.csv',features)),'Exact control reuse')
                        if str(ref) not in controls:
                            verify_scores(r['representation_results'],ref,stage,task,train,test,base)
                            if str(ref).startswith(str(OUT)):fit_count+=sum(v['fit_count'] for v in r['representation_results'])
                            controls.add(str(ref))
    check(len(records)==manifest['condition_count']==164,'Complete condition set')
    check(len({r['condition'] for r in records})==len(records),'No duplicate conditions')
    status=collections.Counter(r['status'] for r in records)
    result=dict(status='passed',checks=checks,conditions=len(records),condition_status=dict(status),
        new_watermark_utility_scores=sum(len(r['watermark_results']) for r in records),
        actual_new_classifier_fits=fit_count,original_classifier_fits=0,
        distinct_conversion_controls_used=len(controls),frozen_inputs_unchanged=True,
        verification_actions='saved files, hashes, native-bit rescoring, independent confusion matrices; no embedding, fit or predict')
    write_json(OUT/'independent_verification.json',result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
