"""Read-only independent formula/sample checks and exhaustive saved aggregate checks."""
from pathlib import Path
from collections import defaultdict
import sys,json,math,time
import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import scientific_expansion_v2 as s
io=s.io
def near(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10,equal_nan=True)

def independent_matching_check(a,b):
    if not len(a) or not len(b):return 0,0
    n,m=len(a),len(b)
    c=np.full((n+m,n+m),10000.)
    dist=abs(a[:,None]-b[None,:])
    c[:n,:m]=np.where(dist<=5,dist,1e8);c[n:,m:]=0
    ii,jj=linear_sum_assignment(c);good=(ii<n)&(jj<m)
    ii,jj=ii[good],jj[good];assert np.all(abs(a[ii]-b[jj])<=5)
    return len(ii),int(abs(a[ii]-b[jj]).sum())

def main():
    start=time.monotonic();cfg=io.read(s.CFG);s.check(cfg)
    pre=io.read(s.OUT/'precheck.json')
    for p,h in pre['files'].items():assert io.sha(ROOT/p)==h,p
    totals=dict(aggregate_rows=0,artifact_hashes=0,air_independent_day_views=0,gas_independent_scalar_records=0,
        gas_rank_samples=0,gas_centroid_views=0,ptb_signal_reruns=0,ptb_match_checks=0)
    for did in s.DIDS:
        done=io.read(s.OUT/f'execution_{did}.json');assert done['status']=='completed'
        for p,h in done['outputs'].items():assert io.sha(ROOT/p)==h
        rows=io.rows(s.REP/f'details_{did}.csv');arts=io.rows(s.REP/f'artifacts_{did}.csv')
        gg=defaultdict(list)
        for r in rows:gg[r['per_record_file']].append(r)
        raw,idx,fields,units,_=io.load_dataset(did,cfg)
        jobs={(j['method'],str(j['repeat'])):j for j in cfg['jobs'] if j['dataset']==did}
        if did=='D22':
            with np.load(s.OUT/'gas_context.npz') as z:scale=z['scale'];target=z['target'];batch=z['batch']
            with np.load(ROOT/cfg['datasets'][did]['prepared']) as z:
                train=np.asarray(z['values'][z['split']==0],float);near(scale,np.sqrt(((train-train.mean(0))**2).mean(0)))
        for art in arts:
            p=ROOT/art['path'];assert io.sha(p)==art['sha256'];totals['artifact_hashes']+=1
            job=jobs[(art['method'],art['repeat'])];pos,rep,wm,_=io.get_triplet(job,raw,idx)
            with np.load(p) as saved:
                z={k:saved[k] for k in saved.files}
                assert np.array_equal(z['indices'],idx)
                expected=np.zeros(len(raw),bool);expected[pos]=True;assert np.array_equal(z['embedding_support'],expected)
                for r in gg[art['path']]:
                    v=z[r['comparison']+'__'+r['metric']]
                    scope=r['scope']
                    if scope=='embedding_support':mask=z['embedding_support']
                    elif scope=='support_touched_complete_days':mask=z['day_support']
                    else:mask=np.ones(len(v),bool)
                    v=v[mask];a=v[np.isfinite(v)];assert len(v)==int(r['n']) and len(a)==int(r['valid_n'])
                    assert len(v)-len(a)==int(r['undefined_n'])
                    if len(a):
                        near(float(r['mean']),sum(a)/len(a))
                        near(float(r['rms']),math.sqrt(sum(a*a)/len(a)))
                        near(float(r['mean_deviation']),sum(abs(a))/len(a))
                        near(float(r['p95_abs']),np.percentile(abs(a),95))
                        assert int(r['different_records'])==int(np.count_nonzero(a))
                    totals['aggregate_rows']+=1
                if did=='D10':
                    groups=z['groups'];assert np.array_equal(z['support_hours'],expected[groups].sum(1))
                    for view,x in [('raw',raw),('represented',None),('watermarked',None)]:
                        if x is None:
                            x=raw.copy();x[pos]=rep if view=='represented' else wm
                        # Independently compute every daily mean/max; sets and earliest for every day.
                        vals=x[groups][:,:,:6]
                        mean=np.stack([sum(vals[:,h,:] for h in range(24))/24])[0]
                        near(z[view+'__mean'],mean);near(z[view+'__maximum'],np.max(vals,axis=1))
                        for k in range(len(groups)):
                            for j in range(6):
                                peak=max(float(v) for v in vals[k,:,j]);hours=[h for h,v in enumerate(vals[k,:,j]) if v==peak]
                                assert int(z[view+'__earliest'][k,j])==min(hours)
                                assert np.array_equal(np.flatnonzero(z[view+'__sets'][k,:,j]),hours)
                                assert bool(z[view+'__unique'][k,j])==(len(hours)==1)
                            totals['air_independent_day_views']+=1
                    for pair,a,b in s.PAIRS:
                        an=['raw','represented','watermarked'][a];bn=['raw','represented','watermarked'][b]
                        for j,poll in enumerate(s.POLLUTANTS):
                            near(z[pair+'__'+poll+'__daily_mean_delta'],z[bn+'__mean'][:,j]-z[an+'__mean'][:,j])
                            near(z[pair+'__'+poll+'__daily_max_delta'],z[bn+'__maximum'][:,j]-z[an+'__maximum'][:,j])
                            near(z[pair+'__'+poll+'__earliest_peak_shift'],z[bn+'__earliest'][:,j]-z[an+'__earliest'][:,j])
                            aa=z[an+'__sets'][:,:,j];bb=z[bn+'__sets'][:,:,j]
                            near(z[pair+'__'+poll+'__peak_time_set_loss'],1-(aa&bb).sum(1)/(aa|bb).sum(1))
                            unique=np.logical_and.reduce([z[n+'__unique'][:,j] for n in ['raw','represented','watermarked']])
                            near(z[pair+'__'+poll+'__unique_peak_shift'],np.where(unique,z[bn+'__earliest'][:,j]-z[an+'__earliest'][:,j],np.nan))
                elif did=='D22':
                    xs=[raw.astype(float),raw.astype(float),raw.astype(float)];xs[1][pos]=rep;xs[2][pos]=wm
                    for pair,a,b in s.PAIRS:
                        v=np.linalg.norm((xs[b]-xs[a])/scale,axis=1)/math.sqrt(128)
                        near(z[pair+'__standardized_response_rmse'],v);totals['gas_independent_scalar_records']+=len(v)
                        for ii in pos[np.linspace(0,len(pos)-1,min(5,len(pos)),dtype=int)]:
                            for c,k in [(0,'delta_R_sensor_rank_loss'),(1,'normalized_delta_R_sensor_rank_loss')]:
                                aa=xs[a][ii].reshape(16,8)[:,c];bb=xs[b][ii].reshape(16,8)[:,c]
                                rho=spearmanr(aa,bb).statistic
                                val=np.nan if any(np.ptp(x[ii].reshape(16,8)[:,c])==0 for x in xs) else max(0,1-rho)
                                near(z[pair+'__'+k][ii],val);totals['gas_rank_samples']+=1
                    keys=z['centroid_keys']
                    for name,x in zip(['raw','represented','watermarked'],xs):
                        centers=np.array([np.sum(x[(target==g)&(batch==b)],axis=0)/np.sum((target==g)&(batch==b))/scale for g,b in keys])
                        near(z[name+'__centroids'],centers);totals['gas_centroid_views']+=len(keys)
                else:
                    xs=[raw[pos],rep,wm]
                    take=np.linspace(0,len(pos)-1,min(3,len(pos)),dtype=int)
                    for n,x in zip(['raw','represented','watermarked'],xs):
                        for k in take:
                            for j,lead in enumerate(s.LEADS):
                                from wfdb.processing import xqrs_detect
                                sig=np.array(x[k,:,fields.index(lead)],dtype=float)
                                p2=xqrs_detect(sig=sig,fs=100,learn=True,verbose=False) if np.ptp(sig)>0 else np.array([])
                                stored=z[n+'__peaks'][pos[k],j];stored=stored[stored>=0]
                                assert np.array_equal(p2,stored);totals['ptb_signal_reruns']+=1
                    for pair,a,b in s.PAIRS:
                        an=['raw','represented','watermarked'][a];bn=['raw','represented','watermarked'][b]
                        for k in take:
                            for j,lead in enumerate(s.LEADS):
                                aa=z[an+'__peaks'][pos[k],j];bb=z[bn+'__peaks'][pos[k],j];aa=aa[aa>=0];bb=bb[bb>=0]
                                count,cost=independent_matching_check(aa,bb)
                                mp=s.match_peaks(aa,bb);assert len(mp)==count
                                assert sum(abs(int(aa[i])-int(bb[j])) for i,j in mp)==cost
                                near(z[pair+'__'+lead+'__peak_count_delta'][pos[k]],len(bb)-len(aa))
                                near(z[pair+'__'+lead+'__sequence_changed'][pos[k]],float(not np.array_equal(aa,bb)))
                                near(z[pair+'__'+lead+'__unmatched_peak_fraction'][pos[k]],
                                    (len(aa)+len(bb)-2*count)/(len(aa)+len(bb)) if len(aa)+len(bb) else np.nan)
                                near(z[pair+'__'+lead+'__matched_peak_mae'][pos[k]],cost*10/count if count else np.nan)
                                intervals=[abs((bb[j2]-bb[j1])-(aa[i2]-aa[i1]))*10 for (i1,j1),(i2,j2) in zip(mp,mp[1:]) if i2==i1+1 and j2==j1+1]
                                near(z[pair+'__'+lead+'__adjacent_interval_mae'][pos[k]],sum(intervals)/len(intervals) if intervals else np.nan)
                                totals['ptb_match_checks']+=1
        print('VERIFIED',did,len(arts),'artifacts',flush=True)
    # Recompute all cross-batch metric rows from saved centroid arrays.
    cache={}
    for r in io.rows(s.REP/'gas_batch_difference.csv'):
        key=(r['method'],r['repeat'])
        if key not in cache:
            path=s.OUT/'per_record/D22'/key[0]/f'r{key[1]}.npz'
            with np.load(path) as z:cache[key]={k:z[k] for k in z.files if 'centroid' in k}
        z=cache[key];keys=z['centroid_keys'].tolist();i=keys.index([int(r['gas']),int(r['batch_a'])]);j=keys.index([int(r['gas']),int(r['batch_b'])])
        _,a,b=next(p for p in s.PAIRS if p[0]==r['comparison']);names=['raw','represented','watermarked']
        av=z[names[a]+'__centroids'];bv=z[names[b]+'__centroids']
        diff=(bv[j]-bv[i])-(av[j]-av[i]);near(float(r['response_difference_rmse']),np.linalg.norm(diff)/np.sqrt(128))
    io.write(s.OUT/'verification.json',dict(status='passed',source_hashes=len(cfg['sources']),**totals,
        protocol_sha256=io.sha(s.CFG),verifier_sha256=io.sha(Path(__file__)),seconds=time.monotonic()-start,
        limits='Independent implementation checks of all Air derived values, all Gas response and centroid values; sampled Gas ranks/PTB signals and matches. Not independent annotation accuracy or third-party full reproduction.'))
    print('VERIFIED ALL',totals,flush=True)
if __name__=='__main__':main()
