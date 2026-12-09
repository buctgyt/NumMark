"""Frozen rule checks: new ERA5 QIM1 and disjoint-period CAMELS products.

No parameter search, retraining, negatives or attacks. Existing artifacts remain
read-only. Run with .venv/bin/python scripts/rp1/selection_rules_v2.py --run.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
from scripts.rp1 import independent_science_v1 as ind
from scripts.rp1 import prepare_camels_v3 as cam

m=u.m; A=u.A
CFG=ROOT/'configs/rp1/selection_rules_v2/protocol.json'
OUT=ROOT/'results/rp1_selection_rules_v2'
REP=ROOT/'reports/rp1_selection_rules_v2'
METHODS=['HGW','NSHGW','QIM']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):u.write(p,x)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)

def freeze_check():
    cfg=read(CFG)
    for p,h in cfg['source_sha256'].items():assert sha(ROOT/p)==h,p
    return cfg

def construct(did,method,raw,idx,row_ids):
    row=next(r for r in m.b.rows() if (r['dataset'],r['method'])==(did,method))
    reg,base,c,obj,policy=u.selected(row)
    reference=read(ROOT/f'results/rp1_recovery_evaluation_v1/uses/{did}/{method}/record.json')
    assert m.parameters(obj)==reference['parameters']
    assert policy==reference['export_policy']
    assert raw.shape==c['raw'].shape,(did,method,raw.shape,c['raw'].shape)
    # These three algorithms use scalar-position/key schedules (not row values
    # cached at construction). Preserve shape, schedule namespace, selected
    # fields and fitted precision; update public record metadata for this input.
    c=dict(c);c['raw']=raw;c['idx']=idx
    ticks=c['rep'].encode(raw)
    c['x']=ticks.reshape(-1,len(c['names']))
    if c['_selected_cols'] is not None:c['x']=c['x'][:,c['_selected_cols']]
    inner=int(np.prod(raw.shape[1:-1]))
    ids=np.array([f'{did}/{v}/{j}' for v in row_ids for j in range(inner)])
    c['ids']=ids
    for node in m.nodes(obj):
        if 'rows' in node.__dict__:node.rows=ids
        if 'ds' in node.__dict__:
            node.ds.metadata['row_ids']=ids
    c['_metric_context']=dict(c,x=raw.reshape(-1,len(c['names'])))
    control=m.export(c,c['x'],policy)
    return reg,c,obj,policy,control,reference

def scientific(did,x):
    x=x.astype(float)
    if did=='D18':
        grid=x.reshape(-1,4,4,8,5)[...,0]
        return dict(temperature_temporal_K=np.diff(x[...,0],axis=-1),
                    temperature_spatial_K=np.concatenate([np.diff(grid,axis=1).reshape(len(x),-1),np.diff(grid,axis=2).reshape(len(x),-1)],axis=1))
    return dict(cumulative_flow_mm=x[...,5].sum(axis=1))

def rmse(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))

def metric(did,raw,x0,xw,y,praw,p0,pw,rep):
    base=rmse(p0-y);marked=rmse(pw-y);raw_rmse=rmse(praw-y)
    a,b,c=scientific(did,raw),scientific(did,x0),scientific(did,xw)
    out=dict(reference_task_rmse=base,marked_task_rmse=marked,raw_task_rmse=raw_rmse,
        task_change_percent=100*(marked-base)/base,task_harm_percent=max(0.,100*(marked-base)/base),
        total_task_change_percent=100*(marked-raw_rmse)/raw_rmse,
        prediction_change_rmse=rmse(pw-p0),modified_cell_percent=100*float(np.mean(xw!=x0)),
        nrmse=rmse((xw-x0)/np.where(rep.std>0,rep.std,1.)),
        science={k:dict(watermark_rmse=rmse(c[k]-b[k]),representation_rmse=rmse(b[k]-a[k]),total_rmse=rmse(c[k]-a[k])) for k in a})
    if did=='D19':
        out.update(protected_field='streamflow_mm_day',
            protected_X0_changed_percent=100*float(np.mean(xw[...,5]!=x0[...,5])),
            protected_raw_changed_percent=100*float(np.mean(xw[...,5]!=raw[...,5])),
            protected_X0_max_abs=float(np.max(abs(xw[...,5]-x0[...,5]))),
            protected_raw_max_abs=float(np.max(abs(xw[...,5]-raw[...,5]))),
            raw_constraints=cam.constraints(raw),marked_constraints=cam.constraints(xw))
    return out

def input_data(did,block,cfg):
    if did=='D18':
        p=ROOT/f'data/derived/independent_science_v1/D18/{block}/prepared.npz';a=arrays(p)
        raw=a['values'];idx=np.arange(len(raw));ids=a['row_ids'];y=a['target']
        old=arrays(ROOT/'data/derived/scientific_expansion_v3/D18/prepared.npz')
        assert not set(ids)&set(old['row_ids'])
        assert not np.intersect1d(a['source_times'],old['source_time']).size
        ctrl=ROOT/f'results/rp1_independent_science_v1/controls/D18/{block}'
        record=read(ctrl/'record.json');assert sha(ctrl/'arrays.npz')==record['arrays_sha256']
        assert sha(ROOT/'data/derived/scientific_expansion_v3/D18/model.npz')==record['task_model_sha256']
        data=arrays(ctrl/'arrays.npz')
        return p,raw,idx,ids,y,data
    p=ROOT/'data/derived/scientific_expansion_v3/D19/prepared.npz';a=arrays(p)
    idx=np.asarray(cfg['CAMELS']['indices']);oldidx=np.flatnonzero(a['split']==3)
    assert not set(idx)&set(oldidx)
    assert a['timestamp'][idx].max()<a['timestamp'][oldidx].min()-np.timedelta64(32,'D')
    assert (a['split'][idx]==1).all()
    return p,a['values'][idx],idx,a['row_ids'][idx],a['target'][idx],None

def one(did,block,method,repeat,cfg):
    folder=OUT/'execution'/did/block/method/f'r{repeat}';path=folder/'record.json'
    if path.exists():
        r=read(path);assert r['protocol_sha256']==sha(CFG)
        for f,h in r['artifacts'].items():assert sha(ROOT/f)==h
        return r
    p,raw,idx,ids,y,ctrl=input_data(did,block,cfg)
    reg,c,obj,policy,x0,reference=construct(did,method,raw,idx,ids)
    if did=='D18':np.testing.assert_array_equal(x0,ctrl['represented_values'])
    credential=reg['configurations'][repeat]
    key=bytes.fromhex(credential['key_hex']);payload=bytes.fromhex(credential['payload_hex'])
    assert len(payload)==8
    folder.mkdir(parents=True,exist_ok=True)
    reused=did=='D18' and method in ['HGW','NSHGW']
    if reused:
        old=ROOT/f'results/rp1_independent_science_v1/execution/{did}/{block}/{method}/r{repeat}'
        oldrec=read(old/'record.json')
        assert oldrec['key_hex']==credential['key_hex'] and oldrec['payload_hex']==credential['payload_hex']
        assert all(v.get('p')==oldrec['method_parameters'] for v in reference['parameters'])
        for f,h in oldrec['artifacts'].items():assert sha(old/f)==h
        product=old/'candidate.npz';sidepath=old/'side.json';predpath=old/'prediction.npz'
        xw=arrays(product)['values'];side=read(sidepath);pw=arrays(predpath)['prediction']
        expected=np.unpackbits(np.frombuffer(payload,dtype=np.uint8));decoded=np.asarray(oldrec['positive']['bits'])
        assert len(expected)==len(decoded)==64
        ber=float(np.mean(expected!=decoded));assert ber==oldrec['positive']['message_ber']
        recovery=dict(ber=ber,decoded_bits=decoded.tolist(),erased_bits=int((decoded<0).sum()))
        embed_seconds=None;extract_seconds=None;diag=oldrec['embedding_diagnostics']
    else:
        tick=time.monotonic();proposal,side,diag=obj.embed(c['x'],key,payload);embed_seconds=time.monotonic()-tick
        xw=m.export(c,proposal,policy)
        product=folder/'candidate.npz';sidepath=folder/'side.json';predpath=folder/'prediction.npz'
        np.savez_compressed(product,values=xw,indices=idx);save(sidepath,side)
        xw=arrays(product)['values'];side=read(sidepath)
        tick=time.monotonic();recovery=m.decode(obj,c,m.restored(c,xw),side,key,payload);extract_seconds=time.monotonic()-tick
        if did=='D18':pw=ind.predict(did,block,xw)
        else:pw=cam.predict(xw,arrays(ROOT/'data/derived/scientific_expansion_v3/D19/model.npz'))
        np.savez_compressed(predpath,prediction=pw)
    if did=='D18':praw=ctrl['raw_prediction'];p0=ctrl['represented_prediction']
    else:
        model=arrays(ROOT/'data/derived/scientific_expansion_v3/D19/model.npz')
        praw=cam.predict(raw,model);p0=cam.predict(x0,model)
    assert np.isfinite(xw).all() and np.isfinite(pw).all()
    values=metric(did,raw,x0,xw,y,praw,p0,pw,c['rep'])
    constraints=dict(nonfinite=int(np.count_nonzero(~np.isfinite(xw))),
        lower_violations=int(np.count_nonzero(xw<c['lo'])),upper_violations=int(np.count_nonzero(xw>c['hi'])))
    r=dict(dataset=did,block=block,method=method,repeat=repeat,status='evaluated_including_failures',
        protocol_sha256=sha(CFG),input_source=str(p.relative_to(ROOT)),input_source_sha256=sha(p),
        input_shape=raw.shape,input_sha256=A.fingerprint(raw),row_ids_sha256=A.fingerprint(ids),
        representation=c['rep'].to_dict(),export_policy=policy,method_parameters=m.parameters(obj),
        current_configuration_record=f'results/rp1_recovery_evaluation_v1/uses/{did}/{method}/record.json',
        credential_source='configs/rp1/minimum_budget_v1/selected_configurations.json',credential_repeat=repeat,
        recovery=recovery,side_bytes=sidepath.stat().st_size,side_empty=(side=={}),original_required=False,
        reused_product=reused,embed_seconds=embed_seconds,extract_seconds=extract_seconds,
        diagnostics=diag,field_constraints=constraints,metrics=values,
        artifacts={str(f.relative_to(ROOT)):sha(f) for f in [product,sidepath,predpath]},
        independent_scope='disjoint prior-input dates; ERA5 frozen models; CAMELS development reuse, not blind test')
    save(path,r)
    print(did,block,method,repeat,'BER',recovery['ber'],'task_change_percent',values['task_change_percent'],flush=True)
    return r

def execute():
    cfg=freeze_check()
    for year in cfg['ERA5']['years']:
        for name in METHODS:
            for repeat in range(3):one('D18',year,name,repeat,cfg)
    for name in METHODS:
        for repeat in range(3):one('D19','development_2000_2004',name,repeat,cfg)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');args=ap.parse_args()
    if args.run:execute()
