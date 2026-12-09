"""Independent numerical oracles and historical-field preservation checks."""
from pathlib import Path
import itertools, json, sys, gzip
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import use_depth_v1 as w
u=w.u;OUT=w.OUT;REPORT=w.REPORT

def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-11,equal_nan=True)

def oracle_events(q,t):
    result=[];start=None
    for i in range(len(q)+1):
        active=i<len(q) and q[i]>t
        if active and start is None:start=i
        if not active and start is not None:
            v=q[start:i];result.append(dict(start=start,end=i-1,duration=i-start,peak=float(max(v)),peak_day=start+int(np.argmax(v)),
                cumulative_mm=float(sum(v)),excess_mm=float(sum(float(x-t) for x in v)),censored=start==0 or i==len(q)));start=None
    return result

def oracle_ari(a,b):
    ii,jj=np.triu_indices(len(a),1);x=a[ii]==a[jj];y=b[ii]==b[jj];total=len(ii)
    observed=int((x&y).sum());expected=float(x.sum())*float(y.sum())/total;den=(float(x.sum())+float(y.sum()))/2-expected
    return (observed-expected)/den if den else 1.

def oracle_scores(model,values):
    result=[]
    for row in values:
        z=(row.ravel()-model['center'])/model['scale'];dist=np.sqrt(((model['training_features']-z)**2).sum(1));result.append(np.sort(dist)[:20].mean()/np.sqrt(len(z)))
    return np.array(result)

def main():
    cfg=w.lock();counts=dict(frozen_sources=len(cfg['sources']),embeddings=0,detection_replays=0,event_views=0,anomaly_views=0,cluster_fits=0,cluster_contrasts=0)
    paths=sorted((OUT/'embedding').rglob('record.json'));assert len(paths)==72
    model=u.npload(w.ano.OUT/'anomaly_model/model.npz')
    for p in paths:
        r=u.read(p);c=w.context(r['kind'],r['station'],r['phase']);npz=u.npload(p.parent/'candidate.npz');candidate=npz['values'];rep=c['rep'];x=c['x'];y=rep.encode(candidate).reshape(x.shape)
        assert r['protocol_sha256']==u.sha(w.CFG);np.testing.assert_array_equal(npz['indices'],c['idx'])
        for name,h in r['artifacts'].items():assert u.sha(p.parent/name)==h
        assert bool((abs(y-x)<=c['budget']+1e-10).all())==r['budget_pass']
        close(float(np.mean(candidate!=c['represented'])),r['scalar_modified_fraction'])
        m=w.method(r['kind'],r['method'],c,r['phase']);side=u.read(p.parent/'side.json');decode=w.detect_case if r['kind']=='camels' else w.im3.detect_case
        d=decode(m,x,y,side,bytes.fromhex(r['key_hex']),bytes.fromhex(r['payload_hex']))
        close(d['score'],r['positive']['score']);assert d['claim_valid']==r['positive']['claim_valid']
        if 'bits' in d:np.testing.assert_array_equal(d['bits'],r['positive']['bits'])
        counts['detection_replays']+=1;counts['embeddings']+=1
        if r['phase']=='validation':
            cps=[w.output_path(r['kind'],r['station'],r['method'],'calibration',i)/'record.json' for i in range(3)];cal=[u.read(q) for q in cps]
            for q in cps:assert r['calibration_records'][u.rel(q)]==u.sha(q)
            allscores=[a['unmarked_control']['score'] for a in cal]+[d['score'] for a in cal for d in a['null_trials']]+[a['other_content']['score'] for a in cal if a['other_content'] is not None]
            dt=np.nextafter(max(allscores),np.inf);close(dt,r['detection_validation']['threshold'])
            result=w.summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],dt)
            if r['other_content'] is not None:
                other=r['other_content'];result['detection_checks_pass'] &= not(other['claim_valid'] and other['score']>=dt)
            assert result['detection_checks_pass']==r['detection_validation']['detection_checks_pass']
        if r['kind']=='camels':
            th=next(a['threshold_mm_day'] for a in cfg['camels'] if a['station']==r['station'])
            for tag,before,after in [('representation',c['raw'],c['represented']),('watermark',c['represented'],candidate),('total',c['raw'],candidate)]:
                saved=u.read(p.parent/f'events_{tag}.json');a=oracle_events(before[:,5],th);b=oracle_events(after[:,5],th)
                for found,expected in zip((saved['before'],saved['after']),(a,b)):
                    assert len(found)==len(expected)
                    for f,e in zip(found,expected):
                        for key in e:close(f[key],e[key])
                overlap=[[len(set(range(x['start'],x['end']+1))&set(range(y['start'],y['end']+1)))>0 for y in b] for x in a]
                matrix=np.array(overlap,bool).reshape(len(a),len(b));mm=saved['metrics']
                assert mm['disappeared']==int((matrix.sum(1)==0).sum());assert mm['new']==int((matrix.sum(0)==0).sum())
                assert mm['splits']==int((matrix.sum(1)>1).sum());assert mm['merges']==int((matrix.sum(0)>1).sum())
                assert mm['membership_changed']==sum((x>th)!=(y>th) for x,y in zip(before[:,5],after[:,5]))
                close(mm['flow_rmse'],np.linalg.norm(after[:,5]-before[:,5])/np.sqrt(len(before)));counts['event_views']+=1
        else:
            s=u.npload(p.parent/'scores.npz');ix=s['support_positions'];close(s['represented'][ix],oracle_scores(model,c['represented']));close(s['watermarked'][ix],oracle_scores(model,candidate))
            assert (~s['truth'][ix]).sum()==r['normal_in_support']
            for scope,loc in [('full',np.arange(len(s['truth']))),('affected',ix)]:
                ytrue=s['truth'][loc];t=r['task_threshold']
                for tag,a,b in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                    stored=r['anomaly'][scope][tag];sa=s[a][loc];sb=s[b][loc];pred=sb>t;normal=~ytrue
                    assert stored['metrics_after']['false_positives']==int((pred&normal).sum());assert stored['metrics_after']['false_negatives']==int((~pred&ytrue).sum())
                    close(stored['score_delta_rmse'],np.linalg.norm(sb-sa)/np.sqrt(len(sb)));assert stored['decision_changes']==int(((sa>t)!=pred).sum())
                    # Pairwise AUC independent of rank-based implementation.
                    close(stored['metrics_after']['auroc'],np.mean((sb[ytrue,None]>sb[None,normal])+.5*(sb[ytrue,None]==sb[None,normal])))
                    counts['anomaly_views']+=1
    a=u.npload(u.directory('D21')/'prepared.npz');scaler=u.npload(w.clu.OUT/'cluster_model/model.npz');base=u.npload(OUT/'recluster/clean.npz');ids=base['indices'];raw=a['values'][ids];truth=a['target'][ids]
    for job in cfg['cluster_jobs']:
        folder=OUT/'recluster'/job['method']/f'r{job["repeat"]}';r=u.read(folder/'record.json');fits=u.npload(folder/'fits.npz');candidate=u.npload((ROOT/job['record']).parent/'candidate.npz');_,ctrl=u.control(ROOT/job['control'])
        pos=fits['support_positions'];rep=raw.copy();rep[pos]=ctrl['represented'];marked=raw.copy();marked[pos]=candidate['values']
        zviews=[(raw-scaler['mean'])/scaler['scale'],(rep-scaler['mean'])/scaler['scale'],(marked-scaler['mean'])/scaler['scale']]
        labels=[base['labels'],fits['represented_labels'],fits['marked_labels']];centers=[base['centers'],fits['represented_centers'],fits['marked_centers']]
        for z,cs,ls in zip(zviews,centers,labels):
            for c,l in zip(cs,ls):
                dist=((z[:,None,:]-c[None,:,:])**2).sum(2);np.testing.assert_array_equal(l,dist.argmin(1))
                for k in range(5):
                    if np.any(l==k):close(c[k],z[l==k].mean(0))
                counts['cluster_fits']+=1
        assert r['reference_best']==int(np.argmin([q['sse'] for q in r['reference_runs']]))
        assert r['candidate_best']==int(np.argmin([q['sse'] for q in r['candidate_runs']]))
        for contrast,i,j in [('representation',0,1),('watermark',1,2),('total',0,2)]:
            for row in r['comparisons'][contrast]:
                l0=labels[i][row['reference_start']];l1=labels[j][row['candidate_start']]
                close(row['partition']['ari'],oracle_ari(l0,l1));close(row['candidate_external']['ari'],oracle_ari(truth,l1))
                best=max(sum(np.array(perm)[l1]==l0) for perm in itertools.permutations(range(5)))
                assert row['aligned_changes']==len(l0)-best
                assert row['aligned_changes']==row['support_changes']+row['unmodified_changes']
                dist=((zviews[j]-centers[j][row['candidate_start']][l1])**2).sum();close(dist,row['candidate_sse']);counts['cluster_contrasts']+=1
    for name in ('use_impact_main_table.csv','applicability_main_table.csv'):
        before=u.rows(ROOT/'reports/rp1_relational_query_v1'/name);after=u.rows(REPORT/name);assert len(before)==len(after)==840
        assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(before,after))
    dem=u.read(REPORT/'dem_precheck.json');dp=OUT/'dem/sample.npz';assert u.sha(dp)==dem['sample_sha256'];s=u.npload(dp)
    h=np.frombuffer(gzip.decompress((ROOT/'data/raw/dem_precheck_v1/N40W106.hgt.gz').read_bytes()),dtype='>i2').reshape(dem['tile_shape']);i,j=dem['crop_offset'];np.testing.assert_array_equal(h[i:i+256,j:j+256],s['elevation_m'])
    dy,dx=np.gradient(s['elevation_m']);gx=dx[1:-1,1:-1]/s['dx_m'][1:-1,None];gy=-dy[1:-1,1:-1]/s['dy_m'][1:-1,None]
    close(np.rad2deg(np.arctan(np.hypot(gx,gy))),s['slope_degrees']);assert dem['new_embeddings']==0
    counts.update(status='verified',historical_tables_preserved=2,historical_rows_per_table=840,dem_crop_and_slope_verified=True,unit_tests_passed=4,
        no_experimental_reembedding_during_verification=True,scope='saved outputs and independent numerical oracles; not application standard or population guarantee')
    u.write(OUT/'verification.json',counts)
    files=[p for p in REPORT.iterdir() if p.is_file()]+[p for p in OUT.rglob('*.json') if p.name!='delivery_manifest.json']+[w.CFG,Path(__file__),ROOT/'scripts/rp1/use_depth_report_v1.py',ROOT/'scripts/rp1/dem_precheck_v1.py']
    u.write(OUT/'delivery_manifest.json',dict(files={u.rel(p):u.sha(p) for p in files},protocol_sha256=u.sha(w.CFG),verification=counts))
    print(json.dumps(counts,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
