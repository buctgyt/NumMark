"""Independent read-only decode of successful full-matrix saved products."""
from pathlib import Path
import sys,json,traceback,signal
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_v1 as v1
from scripts.rp1 import all_dataset_recovery_refinement_v2 as v2
from scripts.rp1 import all_dataset_recovery_precision_v3 as v3
from scripts.rp1 import all_dataset_spatial_recovery_v4 as v4
from scripts.rp1 import all_dataset_recovery_capacity_v5 as v5
b,audit,refine=v1.b,v1.audit,v1.refine

def work(row):
    folder=v1.output(row);r=audit.read(folder/'summary.json');dest=folder/'verification.json';signature=audit.sha(folder/'summary.json')
    if r['status']!='zero_ber':return dict(dataset=row['dataset'],method=row['method'],status='not_qualified')
    signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(180)
    checks=[]
    try:
        assert len(r['checks'])==3
        source=r['configuration_source'];spec=r.get('selected_spec');cols=None
        for i,rec in enumerate(r['checks']):
            v2.context=v5.old_context
            if source=='historical':c,obj=v1.verify.build(r)
            elif source=='method_foundation':c,obj=v1.verify.build(r)
            elif source=='previous_recovery':
                path=ROOT/r['previous_configuration']['selection_folder'];selected=audit.read(path/'summary.json')
                if '/refinement/' in str(path):
                    refine.ACTIVE=selected.get('selected_spec');c,obj,_=refine.construct(row,'validation');refine.ACTIVE=None
                else:c,obj,cols=v1.previous.rebuild_initial(row,audit.read(ROOT/rec['source_record']))
            elif source=='all_dataset_search':c,obj=v1.make(row,'validation',spec)
            elif source=='all_dataset_refinement_v2':c,obj=v2.make(row,'validation',spec)
            elif source=='all_dataset_precision_v3':c,obj=v3.make(row,'validation',spec)
            elif source=='spatial_coordinate_v4':c,obj=v4.make(row,'validation',spec)
            elif source=='capacity_v5':c,obj=v5.make(row,'validation',spec)
            elif source=='remaining_recovery_v6':
                from scripts.rp1 import remaining_recovery_v6 as v6
                c,obj=v6.make(row,'validation',spec)
            else:raise ValueError(source)
            path=ROOT/rec['saved_product'];saved=np.load(path,allow_pickle=False)['values'];side=audit.read(ROOT/rec['side_file'])
            for fn,h in rec.get('artifact_sha256',{}).items():assert audit.sha(path.parent/fn)==h
            if rec.get('physical_input_sha256'):assert audit.fingerprint(np.asarray(c['raw']))==rec['physical_input_sha256']
            mode=(spec or {}).get('mode','')
            if source=='method_foundation' and row['method']=='Shehab' or mode in ('continuous_shehab','shehab_capacity'):y=saved.reshape(c['x'].shape)
            elif source=='method_foundation' and row['method']=='RCV' or mode in ('continuous_rcv','dwt_float','energy_float'):y=saved.reshape(c['x'].shape)/c['rep'].quantum
            elif source in ('historical','previous_recovery','method_foundation'):
                y=(saved if c.get('dem') else c['rep'].encode(saved)).reshape(-1,len(c['names']))
                if cols is not None:y=y[:,cols]
            else:y=np.rint(saved.reshape(c['x'].shape)/c['rep'].quantum)
            key,payload=bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex'])
            decoded=v6.decoded(obj,c,v6.restore_input(c,saved,spec),side,key,payload) if source=='remaining_recovery_v6' else v3.decode(obj,c,y,side,key,payload) if source=='all_dataset_precision_v3' else audit.decode(obj,c,y,side,key,payload)
            assert decoded['ber']==0 and decoded.get('crc') is not False,decoded
            assert decoded['decoded_bits']==rec['decoded']['decoded_bits']
            cm=dict(c)
            if cols is not None:cm['x']=c['rep'].encode(c['raw']).reshape(-1,len(c['names']))
            metrics=b.distortion(cm,saved,reference=c['raw']);assert metrics['field_constraints_pass']
            checks.append(dict(repeat=i,ber=decoded['ber'],message_bits=decoded['message_bits'],total_nrmse=metrics['total_nrmse'],modified_fraction=metrics['total_modified_fraction'],max_abs_change_by_field=metrics['total_max_abs_change_by_field'],field_names=metrics['field_names'],input_shape=metrics['shape'],field_constraints_pass=True,artifact_sha256={f:audit.sha(path.parent/f) for f in ('candidate.npz','side.json')},saved_product=rec['saved_product'],side_file=rec['side_file'],input_scope=rec.get('input_scope','original_registered_subset')))
        result=dict(dataset=row['dataset'],method=row['method'],status='verified',summary_sha256=signature,checks=checks,new_embeddings=0)
    except Exception as e:result=dict(dataset=row['dataset'],method=row['method'],status='verification_error',summary_sha256=signature,error=repr(e),traceback=traceback.format_exc(),checks=checks)
    finally:signal.alarm(0)
    audit.write(dest,result);return result

if __name__=='__main__':
    results=[]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for f in as_completed([pool.submit(work,r) for r in b.rows()]):
            r=f.result();results.append(r)
            if r['status']=='verification_error':print(json.dumps(r,ensure_ascii=False),flush=True)
    audit.write(v1.OUT/'verification.json',dict(verified=sum(r['status']=='verified' for r in results),errors=[r for r in results if r['status']=='verification_error'],results=results,new_embeddings=0))
    print('verified',sum(r['status']=='verified' for r in results),'errors',sum(r['status']=='verification_error' for r in results),flush=True)
