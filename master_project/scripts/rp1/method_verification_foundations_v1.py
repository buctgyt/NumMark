"""Native checks for methods without an arbitrary embedded-message BER.

Known-pattern detection and zero-watermark registration are explicitly separate
from the 29 message-recovery methods. No robustness or negative trials are run.
"""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import method_recovery_foundations_v1 as base
from watermark.benchmark.runner import detect_case
audit,refine,OUT=base.audit,base.refine,base.OUT

def allrows():return list(csv.DictReader((ROOT/'reports/rp1_empirical_figures_v1/01b_verification_data.csv').open(encoding='utf-8-sig')))

def native(name,did,new=False):
    row=next(r for r in allrows() if r['method']==name and r['dataset']==did)
    c,obj,creds=refine.cpu_construct(row,'validation');checks=[]
    for i,source in enumerate(json.loads(row['source_records'])):
        p=ROOT/source;rec=audit.read(p);key,payload=creds(i);side=audit.read(p.parent/'side.json')
        if new:
            key=hashlib.sha256(f'foundation/{name}/validation/{i}/key'.encode()).digest();payload=b''
            proposal,side,diag=obj.embed(c['x'],key,payload)
            saved=(proposal*c['rep'].quantum).reshape(c['raw'].shape).astype(c['raw'].dtype)
            path=OUT/'native'/name/f'r{i}';path.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path/'candidate.npz',values=saved,indices=c['idx']);audit.write(path/'side.json',side)
            saved=np.load(path/'candidate.npz',allow_pickle=False)['values'];side=audit.read(path/'side.json')
            y=saved.reshape(c['x'].shape)/c['rep'].quantum
        else:
            key=bytes.fromhex(rec['key_hex']) if 'key_hex' in rec else key
            saved=np.load(p.parent/'candidate.npz',allow_pickle=False)['values'];y=c['rep'].encode(saved).reshape(c['x'].shape);path=p.parent
        if name=='MomentCorr':decoded=obj.detect(y,key,payload,side)
        else:decoded=detect_case(obj,c['x'],y,side,key,payload)
        old_threshold=rec.get('detection_validation',{}).get('threshold')
        if name=='MomentCorr':threshold=decoded['paper_threshold'];passed=decoded['paper_accepted'];rule='native correlation > target/2; no new FPR claim'
        elif name=='TabularMark':
            threshold=None
            decoded['green_fraction']=float(.5+decoded['score']/(2*np.sqrt(decoded['samples'])))
            passed=bool(np.isclose(decoded['green_fraction'],1.,rtol=0,atol=1e-12))
            rule='all selected values remain in keyed green intervals; signal recovery only, no newly calibrated FPR claim'
        else:
            threshold=old_threshold
            if threshold is None:raise ValueError('Historical detector threshold missing')
            passed=decoded['score']>=threshold;rule='unchanged historical score threshold'
        params=rec.get('parameters',rec.get('method_parameters',getattr(obj,'p',{})))
        if name=='MomentCorr':params=dict(iterations=obj.iterations,center=obj.center,scale=obj.scale,target=side['target'])
        checks.append(dict(repeat=i,decoded=decoded,threshold=threshold,accepted=bool(passed),rule=rule,
            historical_threshold=old_threshold,key_hex=key.hex(),parameters=params,**base.distortion(c,saved),
            artifact_sha256={f:audit.sha(path/f) for f in ('candidate.npz','side.json')},
            saved_product=str((path/'candidate.npz').relative_to(ROOT)),side_file=str((path/'side.json').relative_to(ROOT)),
            source_record=source,side_bytes=(path/'side.json').stat().st_size))
    result=dict(method=name,dataset=did,dataset_name=row['dataset_name'],function='known-pattern/statistical detection',
        arbitrary_message_ber=None,evidence='new unclipped floating outputs' if new else 'independent historical saved-product detection',
        factory=dict(row=row,new_continuous=new),checks=checks,
        status='native_check_passed' if all(x['accepted'] and x['field_constraints_pass'] for x in checks) else 'needs_investigation')
    audit.write(OUT/'native'/name/'summary.json',result);return result

def zero(name,did):
    row=next(r for r in allrows() if r['method']==name and r['dataset']==did);checks=[]
    for i,source in enumerate(json.loads(row['source_records'])):
        p=ROOT/source;rec=audit.read(p);cert=audit.read(p.parent/'certificate.json');key=bytes.fromhex(rec['key_hex'])
        family=source.split('/')[1]
        if family=='rp1_zero_completion_v3':
            from scripts.rp1 import zero_completion_v3 as mod
            c,x,_,ids=mod.context(did,'validation',name);before=audit.fingerprint(x)
            decoded=mod.verify(name,x,ids,key,cert,np.array(rec['payload_bits']),c['names'])
            threshold=rec['validation']['threshold'];passed=decoded['score']>=threshold
            params=dict(numeric_rows=len(x),fields=x.shape[1],original_values=True,certificate_method=name)
        elif family=='rp1_coverage_scale_v1':
            from scripts.rp1 import coverage_scale_v1 as mod
            c=mod.context(did,'validation');x=c['raw'].reshape(c['x'].shape);before=audit.fingerprint(x)
            registry=audit.read(p.parent/'registry.json')
            decoded=mod.classic.verify(x,c['ids'],key,cert,registry['expected_hash'],c['names']);threshold=1.;passed=decoded['accepted']
            params=dict(numeric_rows=len(x),fields=x.shape[1],original_values=True,quantum=c['rep'].quantum,certificate_method=name)
        elif family=='rp1_zero_scope_v1':
            from scripts.rp1 import zero_scope_evaluate_v1 as mod
            arr=np.load(mod.inputdir(did,'validation')/'arrays.npz',allow_pickle=False);x=arr['values'];before=audit.fingerprint(x)
            extracted=mod.z.extract(x,arr['row_ids'],arr['column_names'],key,cert,cert['certificate_sha256'])
            decoded=dict(extracted,**mod.z.score(extracted,np.array(rec['payload_bits'])))
            threshold=rec['validation']['threshold'];passed=decoded['score']>=threshold
            params=dict(numeric_rows=len(x),fields=x.shape[1],original_values=True,external_message_bits=32,packets=cert['n'],certificate_method=name)
        else:raise ValueError(family)
        assert before==audit.fingerprint(x)
        checks.append(dict(repeat=i,decoded=decoded,threshold=threshold,accepted=bool(passed),nrmse=0.,modified_fraction=0.,
            input_unchanged=True,input_sha256=before,parameters=params,source_record=source,
            certificate_file=str((p.parent/'certificate.json').relative_to(ROOT)),certificate_sha256=audit.sha(p.parent/'certificate.json'),
            certificate_bytes=(p.parent/'certificate.json').stat().st_size))
    result=dict(method=name,dataset=did,dataset_name=row['dataset_name'],function='zero watermark registration and verification',
        arbitrary_embedded_message_ber=None,evidence='independent original-data verification with saved certificate; no new robustness trials',
        checks=checks,status='native_check_passed' if all(x['accepted'] for x in checks) else 'needs_investigation')
    audit.write(OUT/'native'/name/'summary.json',result);return result

if __name__=='__main__':
    for name,did,new in [('AK','D15',False),('B2Mark','D17',False),('PKF','D22',False),('TabularMark','D15',True),('MomentCorr','D15',True)]:
        r=native(name,did,new);print(name,r['status'],[(x['decoded']['score'],x['threshold']) for x in r['checks']],flush=True)
    for name in ['Camara2014-adapted','KhanHusain2013-adapted','CuiXu2020-adapted','DCT2018-adapted','BC2009-int64-adapted','Zhao2024-RSD-adapted']:
        r=zero(name,'D01' if name=='BC2009-int64-adapted' else 'D15');print(name,r['status'],flush=True)
