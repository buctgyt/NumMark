"""Full record/threshold audit, retained native detection, selected exact replay."""
import argparse
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import hashlib
import hmac
import numpy as np
import detection_audit_v15 as v
g=v.g


def main(method,device):
    v.check_frozen()
    engine=v.Engine(method,device)
    records=retained=replays=0
    seen=set()
    for site,setting in v.strata(method):
        base=v.OUT/'runs'/method/f'site{site}'/setting
        if method!='TableMark':
            calibration=g.read(base/'calibration.json')
            calpaths=sorted((base/'cal').glob('r*/result.json'))
            assert len(calpaths)==v.CAL_N
            assert [g.sha(p) for p in calpaths]==calibration['calibration_result_sha256']
            scores=[g.read(p)['negative_family_score'] for p in calpaths]
            threshold,rank=v.threshold(scores)
            assert threshold==calibration['threshold'] and rank==calibration['rank']
            assert calibration['old_threshold']==v.old_threshold(method,site,setting)
            assert len(list((base/'test').glob('r*/result.json')))==v.TEST_N
        else:
            assert len(list((base/'test').glob('r*/result.json')))==64
        for p in sorted(base.glob('*/r*/result.json')):
            row=g.read(p);records+=1
            label=f"{method}/site{site}/{setting}/{row['phase']}/{row['index']}"
            assert row['random_domain']==label and row['source_protocol_sha256']==g.sha(v.CFG)
            key=v.secret(label+'/key');wrongs=[v.secret(label+f'/wrong/{j}') for j in range(v.WRONG_N)]
            assert row['key_sha256']==v.digest(key)
            assert row['wrong_key_sha256']==[v.digest(w) for w in wrongs]
            assert not seen.intersection([row['key_sha256']]+row['wrong_key_sha256'])
            seen.update([row['key_sha256']]+row['wrong_key_sha256'])
            if method!='TableMark':
                assert row['negative_family_score']==max([row['unmarked_score']]+row['wrong_key_scores'])
                if row['phase']=='test':
                    assert row['calibration_sha256']==g.sha(base/'calibration.json')
                    assert row['threshold']==threshold
                    assert (base/'calibration.json').stat().st_mtime<=p.stat().st_mtime
            if row['native_retained']:
                retained+=1
                assert g.sha(p.parent/'native.npz')==row['native_file_sha256']
                with np.load(p.parent/'native.npz') as data:
                    uq,mq=data['unmarked'],data['marked']
                for name,q in [('unmarked',uq),('marked',mq)]:
                    assert q.dtype==np.int16 and g.base.arrhash(q)==row[name+'_array_sha256']
                if method=='MUSE':
                    # Independent extraction of native little-endian byte triples.
                    def score(q,k):
                        return sum(hmac.new(k,np.asarray(x,dtype='<i2').tobytes(),hashlib.sha256).digest()[0]%2
                                   for x in q[:,[84,266,448]])/len(q)
                    actual=[score(mq,key),score(uq,key)]+[score(mq,w) for w in wrongs]
                elif method=='TableMark':
                    m=engine.models[site];pairs=np.array(row['pairs']);cb=np.array(row['codebook'])
                    # Independent latent projection, nearest-centre and histogram.
                    def decode(q):
                        z=(q.astype(float)*float(m['scale'])-m['target_mean_C']-m['residual_center'])@m['basis'].T/m['latent_std']
                        dist=((z[:,None,:]-m['centers'][None,:,:])**2).sum(2)
                        hist=np.bincount(np.argmin(dist,axis=1),minlength=48)
                        return hist[pairs[:,0]]<hist[pairs[:,1]]
                    np.testing.assert_array_equal(decode(mq),row['decoded_bits'])
                    np.testing.assert_array_equal(decode(uq),row['unmarked_bits'])
                    assert row['marked_matches']==np.flatnonzero(np.all(cb==decode(mq),axis=1)).tolist()
                else:
                    if method=='TabWak':
                        d=engine.module
                        ur=d.recover(uq,site,engine.net,engine.alpha,engine.device)
                        mr=d.recover(mq,site,engine.net,engine.alpha,engine.device)
                        score=lambda z,k:float(d.tabwak_scores(z,k).mean())
                    else:
                        ur,mr=engine.time_recover(uq),engine.time_recover(mq)
                        score=lambda z,k:float(engine.module.scores(z,k,int(setting[1:])).mean())
                    actual=[score(mr,key),score(ur,key)]+[score(mr,w) for w in wrongs]
                if method!='TableMark':
                    np.testing.assert_array_equal(actual,[row['positive_score'],row['unmarked_score']]+row['wrong_key_scores'])
            # Rebuild fresh stochastic data from the recipe, including non-retained
            # final TableMark repeats. No saved oracle/noise is used by detection.
            selected=(row['phase']=='cal' and row['index']==98) or (row['phase']=='test' and row['index'] in ([0,63] if method=='TableMark' else [0,299]))
            if selected:
                replay=engine.trial(site,setting,row['phase'],row['index'],persist=False)
                for name,value in replay.items():
                    if name in ['native_retained','native_file_sha256']:
                        continue
                    assert value==row[name],(p,name,value,row[name])
                replays+=1
        print('VERIFIED',method,site,setting,flush=True)
    g.dump(v.OUT/f'verification_{method}.json',dict(status='VERIFIED',method=method,records=records,
        fresh_key_digests=len(seen),native_pairs_redetected=retained,full_pairs_regenerated=replays,
        detector_inputs='native data,frozen model,key;no true noise or saved oracle',
        CUDA=method in ['TabWak','TimeWak'],device=device if method in ['TabWak','TimeWak'] else None,
        source_sha256=g.sha(__file__),protocol_sha256=g.sha(v.CFG),created_utc=g.base.now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--device',default='cuda:1')
    args=p.parse_args();main(args.method,args.device)
