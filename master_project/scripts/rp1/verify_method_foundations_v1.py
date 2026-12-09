"""Read-only saved-output verification; no embedding, training or task inference."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import method_recovery_foundations_v1 as b
from watermark.benchmark.runner import detect_case
audit,refine,OUT=b.audit,b.refine,b.OUT

def build(r):
    name=r['method']
    if name in ('RCV','Shehab'):
        rec=r['checks'][0];c,old,_=refine.cpu_construct(rec['factory_row'],'validation')
        raw=c['raw'].reshape(c['x'].shape).astype(float)
        if name=='RCV':obj=b.ContinuousRCV(old);c=dict(c,x=raw/c['rep'].quantum)
        else:
            p=rec['parameters'];obj=b.ConfigurableShehab(c['ids'],c['rep'].std,c['lo'],c['hi'],column=p['field_index'],
                fraction=p['budget_training_sd_fraction'],alpha=p['sigmoid_alpha'],partitions=p['partitions'],
                max_sweeps=p['max_sweeps'],max_rows=p['max_rows']);c=dict(c,x=raw)
        return c,obj
    f=r['factory'];row=f['row']
    if 'selected_spec' in f:
        refine.ACTIVE=f['selected_spec'];c,obj,_=refine.construct(row,'validation');refine.ACTIVE=None
    else:c,obj,_=refine.cpu_construct(row,'validation')
    if c['family']=='image_payload_v1':
        from scripts.rp1 import image_payload_v1 as old
        obj=old.methods.ImageMessage(name,c['ids'],fixed_column=c['fixed_column'],budget=c['budget'],
            lower=np.ceil(c['lo']/c['rep'].quantum),upper=np.floor(c['hi']/c['rep'].quantum))
    return c,obj

def verify_message_or_pattern(r):
    c,obj=build(r);verified=[];name=r['method']
    for rec in r['checks']:
        path=ROOT/rec['saved_product'];sidepath=ROOT/rec['side_file'];folder=path.parent
        for f,h in rec['artifact_sha256'].items():assert audit.sha(folder/f)==h,(name,f)
        saved=np.load(path,allow_pickle=False)['values'];side=audit.read(sidepath);key=bytes.fromhex(rec['key_hex'])
        assert audit.fingerprint(np.asarray(c['raw']))==rec['physical_input_sha256']
        if name=='Shehab':y=saved.reshape(c['x'].shape)
        elif name=='RCV' or r.get('factory',{}).get('new_continuous'):y=saved.reshape(c['x'].shape)/c['rep'].quantum
        else:y=(saved if c.get('dem') else c['rep'].encode(saved)).reshape(c['x'].shape)
        metrics=b.distortion(c,saved,reference=c['raw'] if name in ('RCV','Shehab') else None)
        for k in ('nrmse','total_nrmse','modified_fraction'):
            assert np.isclose(metrics[k],rec[k],rtol=1e-12,atol=1e-15),(name,k)
        assert metrics['field_constraints_pass']
        if 'payload_hex' in rec:
            payload=bytes.fromhex(rec['payload_hex']);decoded=audit.decode(obj,c,y,side,key,payload)
            assert decoded['ber']==0 and decoded['decoded_bits']==rec['decoded']['decoded_bits']
            assert len(decoded['decoded_bits'])==len(payload)*8 and decoded['crc'] is not False
            if name in ('RCV','Shehab'):
                other=audit.decode(obj,c,y,side,key,bytes(len(payload)))
                assert other['decoded_bits']==decoded['decoded_bits'],'Expected message leaked into extraction'
        else:
            decoded=obj.detect(y,key,b'',side) if name=='MomentCorr' else detect_case(obj,c['x'],y,side,key,b'')
            assert np.isclose(decoded['score'],rec['decoded']['score'],rtol=1e-12,atol=1e-12)
        verified.append(dict(repeat=rec['repeat'],file_hashes_match=True,decoded_matches=True,distortion_matches=True))
    return dict(method=name,status='verified',checks=verified)

def verify_zero(r):
    name=r['method'];did=r['dataset'];verified=[]
    for rec in r['checks']:
        p=ROOT/rec['source_record'];source=audit.read(p);cert=audit.read(ROOT/rec['certificate_file']);key=bytes.fromhex(source['key_hex'])
        assert audit.sha(ROOT/rec['certificate_file'])==rec['certificate_sha256']
        family=rec['source_record'].split('/')[1]
        if family=='rp1_zero_completion_v3':
            from scripts.rp1 import zero_completion_v3 as mod
            c,x,_,ids=mod.context(did,'validation',name)
            decoded=mod.verify(name,x,ids,key,cert,np.array(source['payload_bits']),c['names'])
        elif family=='rp1_coverage_scale_v1':
            from scripts.rp1 import coverage_scale_v1 as mod
            c=mod.context(did,'validation');x=c['raw'].reshape(c['x'].shape)
            decoded=mod.classic.verify(x,c['ids'],key,cert,audit.read(p.parent/'registry.json')['expected_hash'],c['names'])
        else:
            from scripts.rp1 import zero_scope_evaluate_v1 as mod
            a=np.load(mod.inputdir(did,'validation')/'arrays.npz',allow_pickle=False);x=a['values']
            extracted=mod.z.extract(x,a['row_ids'],a['column_names'],key,cert,cert['certificate_sha256'])
            decoded=dict(extracted,**mod.z.score(extracted,np.array(source['payload_bits'])))
        assert audit.fingerprint(x)==rec['input_sha256']
        assert audit.clean(decoded)==rec['decoded'],name
        verified.append(dict(repeat=rec['repeat'],certificate_hash_matches=True,decoded_matches=True,input_unchanged=True))
    return dict(method=name,status='verified',checks=verified)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method');args=p.parse_args();results=[]
    config=ROOT/'configs/rp1/method_foundations_v1/configurations.json'
    registry=audit.read(config)
    for e in registry['methods']:
        if args.method and e['method']!=args.method:continue
        path=ROOT/e['summary_path'];assert audit.sha(path)==e['summary_sha256']
        r=audit.read(path);v=verify_zero(r) if e['group']=='zero' else verify_message_or_pattern(r)
        results.append(v);print(e['method'],v['status'],flush=True)
    if args.method and not results:raise ValueError('Unknown method '+args.method)
    files={}
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path:
            path=Path(path).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and not path.is_relative_to(ROOT/'.venv'):
                files[str(path.relative_to(ROOT))]=audit.sha(path)
    dest=OUT/('verification.json' if not args.method else f'verification_{args.method}.json')
    audit.write(dest,dict(status='verified',methods=len(results),saved_checks=sum(len(r['checks']) for r in results),
        new_embeddings=0,config_sha256=audit.sha(config),loaded_source_hashes=files,results=results))
    print('VERIFIED',len(results),'methods',flush=True)

if __name__=='__main__':main()
