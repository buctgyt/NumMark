"""Independent artifact recount and deterministic replay for the v9 pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import numpy as np
import run_expanded_panel_v9 as run


def verify_point(p):
    s=run.STATE;base=run.OUT/s['branch']/p['id'];x=s['q'].astype(float)*s['scale']
    threshold=run.read(base/'calibration.json')['threshold'];checked=0
    for i in range(3):
        folder=base/f'r{i:03d}';r=run.read(folder/'metrics.json');assert r['status']=='computed',r
        meta=run.read(folder/'metadata.json');z=run.load_candidate(folder,s['q'])
        for file,field in [('candidate.npz','candidate_file_sha256'),('side.json','side_sha256'),('aux.npz','aux_sha256')]:
            assert run.sha(folder/file)==meta[field]
        assert run.arrhash(z)==meta['packed_sha256']
        delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale']
        np.testing.assert_allclose(np.sqrt(np.mean(delta*delta)),r['input_RMS_C'],atol=1e-15,rtol=0)
        assert np.count_nonzero(delta)==r['modified_values']
        changed=z!=s['q']
        if s['branch']=='daily':
            tick=z.astype(np.int64)-s['q'].astype(np.int64)
            violations=np.count_nonzero(changed&(s['err']>=0)&(abs(tick)>=s['err']))
        else:violations=np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma']))
        assert violations==r['uncertainty_violations']
        detrows=run.read(folder/'detection.json')
        assert detrows[0]['accepted']==r['detected'] and detrows[1]['accepted']==r['correct_Original_accept']
        fam={}
        for a in detrows:
            if a['stage'] in ('wrong_key','wrong_reference'):fam.setdefault(a['family'],[]).append(a['accepted'])
        assert all(len(a)==2 for a in fam.values())
        assert sum(any(v) for v in fam.values())==r['null_accepted'] and len(fam)==r['null_families']
        key=run.derive(s['root'],s['branch'],'embedding',i)
        payload=run.derive(s['root'],s['branch'],'message',i)[:max(8,(p['information_bits']+7)//8)]
        if i==0:
            side=run.read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'))
            detector=run.adapter.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
            for label,a,index in [('marked',z.astype(float)*s['scale'],0),('Original',x,1)]:
                score=run.evaluate(detector.decode(a,key,label=label),payload,p,threshold)
                assert score['accepted']==detrows[index]['accepted']
                np.testing.assert_allclose(score['score'],detrows[index]['score'],atol=1e-14,rtol=0)
            nk=run.derive(s['root'],s['branch'],'null/0',0)
            for label,a in [('Original',x),('marked',z.astype(float)*s['scale'])]:
                score=run.evaluate(detector.decode(a,nk,label=label,wrong_reference=True),payload,p,threshold)
                old=next(v for v in detrows if v['stage'] in ('wrong_key','wrong_reference') and v['family']==0 and v['host']==label)
                assert score['accepted']==old['accepted'];np.testing.assert_allclose(score['score'],old['score'],atol=1e-14,rtol=0)
            if s['branch']=='daily':
                with tempfile.TemporaryDirectory(prefix='rp1-v9-science-') as temporary:
                    metrics=run.science_score(s,z,Path(temporary))
                    for name,value in metrics.items():
                        if value is None:assert r[name] is None
                        elif isinstance(value,(float,np.floating)):np.testing.assert_allclose(value,r[name],atol=1e-12,rtol=0)
                        else:assert value==r[name],name
        if i==2:
            y,side,aux,_=run.adapter.embed(x,key,payload,p,s['c'],s['scale'])
            np.testing.assert_array_equal(np.rint(y/s['scale']).astype(np.int16),z)
        checked+=1
    print('verified',s['branch'],p['id'],checked,flush=True)
    return dict(branch=s['branch'],point=p['id'],artifacts=checked,r0_correct_and_first_null_replayed=True,r2_embedding_exact=True,daily_science_replayed=s['branch']=='daily')


def verify_coefficients():
    """Reconstruct saved coefficients algebraically; no CPU neural execution."""
    s=run.load_state('weekly');ref=s['ref'];truth=ref['original_SST_C'][-52:];coords=ref['coordinates'];checks=[]
    rep=dict(np.load(run.core.POD/'representation.npz'));model=dict(np.load(run.core.POD/'reconstruction_model.npz'));masks=dict(np.load(run.core.POD/'missing_masks.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];weights=rep['weights'];basis=(u/np.sqrt(weights)[:,None]).T;clim=rep['climatology_C'][ref['iso_weeks'][-52:]-1]
    # Re-run Original CUDA is unnecessary here: source-bound v5 coefficients
    # of this exact fixed model were independently checked by the runner's
    # full-context Original RMSE and identity audit. Reconstruct them linearly.
    phi=np.load(run.core.LSTM/'original/Phi_300.npy',mmap_mode='r');mean=np.load(run.core.LSTM/'original/train_mean.npy')
    original_coef=np.load(run.ROOT/'results/rp1_reconstruction_validation_v5/downstream/lstm_seed0/Original.npz')['coefficients'][:,-52:]
    for condition in ('pod_random_20pct_seed11','pod_random_20pct_seed23','pod_block_nino34','lstm_seed0'):
        if condition.startswith('pod_'):
            hidden=masks[condition[4:]];obs=np.flatnonzero(~hidden);uo=u[obs];g=uo.T@uo
            matrix=g+float(model['relative_penalty'])*np.trace(g)/rank*np.eye(rank)
            oc=np.linalg.solve(matrix,((truth[:,obs]-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            original=oc@basis+clim;support=hidden;w=weights
        else:
            original=(phi@original_coef+mean[:,None]).T;support=np.ones(len(mean),bool);w=np.ones(len(mean))
        # First repeat of every configuration, every model condition.
        for path in sorted((run.OUT/'reconstruction'/condition).glob('*_r000.json')):
            record=run.read(path);assert run.sha(path.with_suffix('.npz'))==record['coefficients_sha256']
            coef=np.load(path.with_suffix('.npz'))['coefficients']
            pred=coef@basis+clim if condition.startswith('pod_') else (phi@coef+mean[:,None]).T
            r,regions=run.metrics(pred,original,truth,support,w,coords)
            # CUDA and CPU BLAS roundoff is a replay limit, not a science margin.
            for name,value in r.items():np.testing.assert_allclose(value,record['metrics'][name],atol=1e-9,rtol=0)
            for region,metrics in regions.items():
                for name,value in metrics.items():np.testing.assert_allclose(value,record['regions'][region][name],atol=1e-9,rtol=0)
            checks.append(dict(condition=condition,point=record['metrics']['point'],saved_coefficient_replay=True))
    return checks


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);a=ap.parse_args();cfg=run.check_sources();records=[]
    for branch in ('daily','weekly'):
        with ProcessPoolExecutor(max_workers=a.workers,initializer=run.init_worker,initargs=(branch,)) as pool:
            records+=list(pool.map(verify_point,cfg['points']))
    coefficients=verify_coefficients()
    assert len(records)==36 and sum(r['artifacts'] for r in records)==108 and len(coefficients)==72
    run.check_sources()
    run.dump(run.OUT/'verification.json',dict(status='VERIFIED',finished_utc=run.now(),records=records,coefficient_replays=coefficients,
        exact_saved_artifacts=108,embedding_replays=36,detection_candidate_and_Original_replays=36,first_null_family_replays=36,daily_science_replays=18,
        scope='Source-bound deterministic replay and counted pilot coverage; not independent algorithm authorship review, not confidence of general scientific usability'))
    print('VERIFIED 108 saved hosts; 36 embedding replays; 18 science replays; 72 coefficient replays',flush=True)


if __name__=='__main__':main()
