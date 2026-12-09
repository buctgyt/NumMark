"""Complete saved SCPW and RNA presence utilities; original-to-final only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
from scripts.rp1 import recovery_robustness_v1 as rob
from scripts.rp1 import presence_attack_extension_v1 as pres
m,A=u.m,u.A
OUT=ROOT/'results/rp1_nonqim_utility_completion_v1'
CFG=ROOT/'configs/rp1/nonqim_utility_completion_v1/protocol.json'

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    paths=[Path(__file__),ROOT/'scripts/rp1/recovery_use_update_v1.py',ROOT/'scripts/rp1/scientific_existing_v1.py']
    for name in ['uses/D24/SCPW/record.json','robustness/SCPW/record.json']:paths.append(ROOT/'results/rp1_recovery_evaluation_v1'/name)
    base=A.read(ROOT/'results/rp1_all_dataset_recovery_v1/pairs/D24/SCPW/summary.json')
    row=next(r for r in m.b.rows() if r['dataset']=='D24' and r['method']=='SCPW')
    reg=next(j for j in u.jobs() if j['dataset']=='D24' and j['method']=='SCPW')
    paths+=[ROOT/'results/rp1_all_dataset_recovery_v1/pairs/D24/SCPW/summary.json']
    for r in reg['configurations']+base['checks']:
        paths.extend(ROOT/r[k] for k in ('saved_product','side_file'))
    for name,cid in [('AK','D21-AK-b015e35866'),('B2Mark','D21-B2Mark-ec2434e3f1')]:
        paths.append(ROOT/f'results/rp1_common_attacks_v1/execution/presence/{cid}/complete.json')
        for i in range(3):
            d=ROOT/f'results/rp1_domain_expansion_v5/execution/D21/{name}/validation/r{i}'
            paths.extend(d/f for f in ('record.json','candidate.npz','side.json'))
    protocol=dict(status='frozen_before_completion',sources={str(p.relative_to(ROOT)):hashfile(p) for p in paths},
        targets=['D24-SCPW-b8a5caa009','D24-SCPW-8b62b97dd3','D21-AK-b015e35866','D21-B2Mark-ec2434e3f1'],
        scope='Existing 3 credentials each; no new embedding, attacks, parameters or training. Recompute original-to-final statistics, frozen-model utility and RNA science. Match actual input and product hashes.',
        statistics='Training-SD normalized RMSE on embedded input; full fixed validation statistics also reported.',
        science='Existing RNA top20_overlap and spearman_rank on full eligible validation set; untouched rows retained.',
        repeats='Reuse all existing credentials; no increase in seed/key/message counts.')
    if CFG.exists():assert A.read(CFG)==protocol
    else:u.write(CFG,protocol)

def evaluate(cid,did,c,w,product,source,repeat,clean,expected_task=None):
    c['did']=did
    ids,xs=u.views(c,c['raw'],w)
    # Verify nested two-view adapter equals the established total view.
    adapter=True
    if did=='D21':
        derived=[u.se.derive(did,x,list(map(str,c['names']))) for x in xs]
        u.se.PAIRS=[('total',0,2)];old=u.se.metrics(did,derived)['total']
        u.se.PAIRS=[('total',0,1)];new=u.se.metrics(did,[derived[0],derived[2]])['total']
        for k in old:np.testing.assert_allclose(old[k],new[k],rtol=0,atol=0,equal_nan=True)
    ts=[u.task(did,c,v) for v in (c['raw'],w)]
    task=u.contrasts(did,[t[0] for t in ts],[t[1] for t in ts])['total']
    if expected_task is not None:
        assert task['reference_metrics']==expected_task['reference_metrics']
        assert task['marked_metrics']==expected_task['marked_metrics']
        assert task['scored_entries']==expected_task['scored_entries']
    metric_context=dict(c);metric_context['x']=np.asarray(c['raw']).reshape(-1,len(c['names']))
    distortion=m.b.distortion(metric_context,w,reference=c['raw'])
    result=dict(config_id=cid,repeat=repeat,dataset=did,saved_product=product,source=source,
        product_sha256=hashfile(ROOT/product),output_sha256=A.fingerprint(w),input_sha256=A.fingerprint(c['raw']),
        indices_sha256=A.fingerprint(c['idx']),input_shape=list(c['raw'].shape),validation_records=len(ids),clean=clean,
        input_statistics=u.statistics([c['raw'],w],c['names']),validation_statistics=u.statistics([xs[0],xs[2]],c['names']),
        distortion=distortion,task={'total':task},science=u.science(did,c,ids,[xs[0],xs[2]]),science_adapter_equal=adapter,
        task_cache_reused=[bool(t[2]) for t in ts],protocol_sha256=hashfile(CFG))
    u.write(OUT/cid/f'r{repeat}.json',result)
    print('UTILITY',cid,repeat,'NRMSE',distortion['total_nrmse'],'ML',task['primary'],flush=True)
    return result

def main():
    prepare();protocol=A.read(CFG)
    assert all(hashfile(ROOT/p)==h for p,h in protocol['sources'].items())
    u.PAIRS=[('total',0,1)];u.se.PAIRS=[('total',0,1)]
    row=next(r for r in m.b.rows() if r['dataset']=='D24' and r['method']=='SCPW')
    reg,base,c,o,policy=u.selected(row)
    usage=A.read(ROOT/'results/rp1_recovery_evaluation_v1/uses/D24/SCPW/record.json')
    attacks=A.read(ROOT/'results/rp1_recovery_evaluation_v1/robustness/SCPW/record.json')
    assert A.fingerprint(c['raw'])==usage['input_sha256']==attacks['input_sha256']
    assert A.fingerprint(c['idx'])==attacks['indices_sha256']
    allrows=[]
    for label,cid,recs,obj in [('selected','D24-SCPW-b8a5caa009',reg['configurations'],o),('upper','D24-SCPW-8b62b97dd3',base['checks'],m.build(row,base)[1])]:
        for i,r in enumerate(recs):
            w=u.load(ROOT/r['saved_product'])['values'];side=A.read(ROOT/r['side_file'])
            clean=m.decode(rob.clone_receiver(obj),c,m.restored(c,w),side,bytes.fromhex(r['key_hex']),bytes.fromhex(r['payload_hex']))
            assert clean['ber']==0
            expected=usage['checks'][i]['task' if label=='selected' else 'upper_task']['total']
            q=evaluate(cid,'D24',c,w,r['saved_product'],'results/rp1_recovery_evaluation_v1/uses/D24/SCPW/record.json',i,clean,expected)
            if label=='selected':assert np.isclose(q['distortion']['total_nrmse'],usage['checks'][i]['distortion']['total_nrmse'],rtol=1e-12)
            allrows.append(q)
    for name,cid in [('AK','D21-AK-b015e35866'),('B2Mark','D21-B2Mark-ec2434e3f1')]:
        attacks=A.read(ROOT/f'results/rp1_common_attacks_v1/execution/presence/{cid}/complete.json')
        for i in range(3):
            path=f'results/rp1_domain_expansion_v5/execution/D21/{name}/validation/r{i}/record.json'
            c,o,r,w,side,key,payload=pres.build({'dataset':'D21','method':name},path)
            c['names']=c['a']['field_names']
            attack=attacks['records'][i]
            assert attack['source']==path and attack['input_sha256']==A.fingerprint(c['raw']) and attack['shape']==list(w.shape)
            threshold=r['detection_validation']['threshold']
            clean=pres.evaluate(name,c,o,w,side,key,payload,threshold)
            assert clean==attack['clean'] and clean['accepted']
            q=evaluate(cid,'D21',c,w,str(Path(path).parent/'candidate.npz'),path,i,clean)
            assert np.isclose(q['distortion']['total_nrmse'],r['total_normalized_rmse'],rtol=1e-10)
            allrows.append(q)
    u.write(OUT/'complete.json',dict(status='complete',protocol_sha256=hashfile(CFG),checks=allrows,new_embeddings=0,new_attacks=0,new_training=0))
    print('DONE',len(allrows),flush=True)
if __name__=='__main__':main()
