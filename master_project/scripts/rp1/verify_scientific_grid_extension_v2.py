"""Full saved-artifact replay, including real-data reversibility and null keys."""
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v2 as run
from verify_scientific_grid_v1 import equal
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
e=run.e;g=run.g;base=run.base


def restore(saved,name,key,side,positions):
    b=side['lattice'];q=(saved//b).reshape(-1,64).astype(np.int64);result=q.copy()
    channels=positions[:,:,2].ravel()
    for ss in side['blocks']:
        use=channels==ss['channel'];v=q[use]
        if name=='NSHGW':
            gg=np.tile(e.groups(key),len(v));z=e.legacy('watermark.literature_v12').nshgw_decode(v,gg,ss,64,True)
        else:
            z=v.reshape(-1,2).copy();col=np.array(ss['column']);rr=np.arange(len(z))
            local=np.broadcast_to(np.arange(2048).reshape(64,32),(len(saved),64,32)).reshape(-1,32)[use].ravel()
            gg=e.ga_groups(key,ss['salt'],ss['context'])[local];err=z[rr,col]-np.array(ss['predictor'])[col]
            selected=(~np.array(ss['skip'],bool))&(abs(err)>np.array(ss['peak'])[gg]);ix=np.flatnonzero(selected)
            z[ix,col[ix]]-=np.where(err[ix]>=0,1,-1);z=z.reshape(v.shape)
        result[use]=z
    return result.reshape(saved.shape)*b+saved%b


def verify(eid):
    cfg=run.locked();exp=cfg['experiments'][eid];did=exp['dataset'];settings=exp['settings'];out=run.OUT
    assert sha256(out/'thresholds.json')==run.read(out/'threshold_lock.json')['sha256']
    thresholds=run.read(out/'thresholds.json');model=base.load_model(did);cases=calls=reversible=0;cal=[]
    for phase in run.PHASES:
        x,ids,labels=g.load_grid(did,phase);assert base.array_sha(x)==cfg['data'][did][phase]['array_sha256']
        p=e.positions(ids,x.shape[1:],exp['support']);assert base.array_sha(p)==exp['support_hashes'][phase]
        if exp['support']=='temporal':
            assert all(np.all(p[i:i+8]==p[i]) for i in range(0,len(p),8))
        ot=g.gather(x,p);baseline,ba=base.task(did,x,x,labels,model)
        equal(baseline,run.read(base.OUT/f'{did}_{phase}_baseline.json'))
        with np.load(base.OUT/f'{did}_{phase}_baseline_arrays.npz') as z:
            for k in ba:np.testing.assert_allclose(z[k],ba[k],rtol=1e-10,atol=1e-12)
        for r in run.records(phase,eid):
            name=r['method'];budget=r['budget'];folder=out/r['folder'];key,payload,root,label=run.keys(cfg,exp,phase,r['repeat'])
            y,side,diag=e.embed(ot,name,key,payload,budget,p,settings)
            equal(side,run.read(folder/'side.json'));equal(diag,r['embedding'])
            with np.load(folder/'candidate_tiles.npz') as z:
                saved=z['tiles'];assert np.array_equal(y,saved) and saved.dtype==x.dtype
                assert np.array_equal(z['positions'],p) and np.array_equal(z['ids'],ids)
            assert sha256(folder/'side.json')==r['side_sha256']
            assert sha256(folder/'candidate_tiles.npz')==r['candidate_tiles_sha256']
            if name in ('NSHGW','GAHSW'):
                assert np.array_equal(restore(saved,name,key,side,p),ot);reversible+=1
            if name=='RCV':
                untouched=np.ones(4096,bool);untouched[e.rcv_indices()[:,1]]=False
                assert np.array_equal(e.temporal_series(saved)[:,untouched],e.temporal_series(ot)[:,untouched])
            if name=='WATERMILL':assert np.all((saved.astype(float)-ot).sum((2,3))==0)
            candidate=g.scatter(x,p,saved)
            assert base.array_sha(candidate)==r['reconstructed_candidate_sha256']
            assert np.count_nonzero(candidate!=x)==r['actual_changed_values']==np.count_nonzero(saved!=ot)
            q=g.grid_quality(x,candidate,did);equal(q,r['quality']);assert q['max_abs']<=budget+1e-12
            metrics,arrays=run.previous.task_with_change(did,candidate,x,labels,model,ba)
            equal(metrics,r['task']);equal(baseline,r['baseline'])
            equal({k:float(metrics[k]-baseline[k]) for k in baseline if isinstance(baseline[k],(int,float))},r['task_delta'])
            with np.load(folder/'task_arrays.npz') as z:
                assert set(z.files)==set(arrays)
                for k in arrays:np.testing.assert_allclose(z[k],arrays[k],rtol=1e-10,atol=1e-12)
            before=e.prepare(ot,ot,name,side,p,settings);after=e.prepare(saved,ot,name,side,p,settings)
            positive=e.detect(after,name,key,budget,payload,settings);control=e.detect(before,name,key,budget,payload,settings)
            equal(positive,r['positive']);equal(control,r['unmarked_control'])
            if phase!='development':
                null=run.trials(before,after,name,budget,payload,root,label,cfg[phase+'_families'],settings)
                equal(null,run.read(folder/'null_trials.json'));calls+=len(null)
                if phase=='calibration':cal.append(dict(r,null_trials=null))
                else:equal(summarize_validation(positive,control,null,thresholds[f'{eid}/{name}/{r["level"]}']['threshold'],cfg['target'],cfg['confidence']),r['detection'])
            cases+=1;print('replayed',eid,phase,name,r['level'],r['repeat'],flush=True)
    configs=len(exp['methods'])*len(exp['levels']);assert cases==configs*7 and calls==configs*1788
    for name in exp['methods']:
        for level in exp['levels']:
            group=[r for r in cal if r['method']==name and r['level']==level];assert len(group)==3
            assert freeze_threshold(group)==thresholds[f'{eid}/{name}/{level}']['threshold']
    for path,expected in run.read(out/'parent_preservation.json').items():assert sha256(ROOT/path)==expected,path
    if exp.get('matched'):
        x,ids,_=g.load_grid(did,'development');p=e.positions(ids,x.shape[1:],'spatial');ot=g.gather(x,p)
        key,payload,_,_=run.keys(cfg,exp,'development',0);budget=exp['budgets'][0]
        w,_,_=run.first.embed(ot,'WATERMILL',key,payload,budget,p,{})
        rms=lambda y:float(np.sqrt(np.sum((y.astype(float)-ot)**2)/x.size))
        target=rms(w);equal(target,exp['selection']['target_development_rmse'])
        for row in exp['selection']['candidates']:
            y,_=g.embed(ot,'QIM',key,payload,row['strength']);equal(rms(y),row['development_rmse'])
        assert min(exp['selection']['candidates'],key=lambda r:(r['relative_gap'],r['strength']))==exp['selection']['selected']
    result=dict(passed=True,experiment=eid,records_replayed=cases,tasks_replayed=cases,null_calls_replayed=calls,
        real_data_reversible_restorations=reversible,native_candidates_exact=True,frozen_inputs_unchanged=True,
        development_selection_replayed=bool(exp.get('matched')))
    dump(out/f'{eid}_verification.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment',choices=['E06','T07','M06','M07']);verify(p.parse_args().experiment)
