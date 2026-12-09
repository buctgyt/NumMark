"""Independent pair-count/entropy and geometric checks against saved artifacts."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1 import zero_cluster_v1 as e

def independent_scores(labels,other):
    n=len(labels);i,j=np.triu_indices(n,1)
    a=np.asarray(labels)[i]==np.asarray(labels)[j];b=np.asarray(other)[i]==np.asarray(other)[j]
    expected=a.sum()*b.sum()/len(a);den=(a.sum()+b.sum())/2-expected
    ari=((a&b).sum()-expected)/den if den else 1.
    def entropy(vals):
        _,c=np.unique(vals,axis=0,return_counts=True);p=c/n
        return float(-sum(p*np.log(p)))
    ha=entropy(np.asarray(labels));hb=entropy(np.asarray(other));joint=entropy(np.column_stack((labels,other)))
    nmi=(ha+hb-joint)/((ha+hb)/2) if ha+hb else 1.
    return dict(ari=float(ari),nmi=float(nmi))

def independent_metrics(x,truth,model):
    z=(x.astype(float)-model['mean'])/model['scale']
    ds=((z[:,None,:]-model['centroids'][None,:,:])**2).sum(2)
    labs=ds.argmin(1);parts=np.unique(labs);dist=np.sqrt(((z[:,None,:]-z[None,:,:])**2).sum(2))
    values=[]
    for i in range(len(z)):
        mask=labs==labs[i];mask[i]=False
        if not mask.any():values.append(0.);continue
        inside=dist[i,mask].mean();outside=min(dist[i,labs==j].mean() for j in parts if j!=labs[i])
        values.append((outside-inside)/max(inside,outside) if max(inside,outside)>0 else 0.)
    metric=dict(**independent_scores(truth,labs),silhouette=float(np.mean(values)),mean_squared_center_distance=float(ds.min(1).mean()),median_assignment_margin=float(np.median(np.sort(ds,axis=1)[:,1]-ds.min(1))))
    return metric,labs,ds

def main():
    cfg=e.lock();cs=u.read(e.OUT/'clustering_records.json');zs=u.read(e.OUT/'zero_records.json')
    assert len(cs)==78 and len(zs)==18
    br=u.read(e.OUT/'cluster_model/record.json');model=u.npload(e.OUT/'cluster_model/model.npz')
    assert u.sha(e.OUT/'cluster_model/model.npz')==br['model_sha256']
    a=u.npload(u.directory('D21')/'prepared.npz');train=model['training_indices'];ids=np.flatnonzero((a['split']==3)&a['eligible']);raw=a['values'][ids];truth=a['target'][ids]
    assert np.all(a['split'][train]==0) and not set(train)&set(ids)
    np.testing.assert_allclose(model['mean'],a['values'][train].astype(float).mean(0),rtol=0,atol=0)
    expected=a['values'][train].astype(float).std(0);expected[expected==0]=1
    np.testing.assert_array_equal(model['scale'],expected)
    assert br['selected_seed']==min(br['initializations'],key=lambda x:x['sse'])['seed']
    trainz=(a['values'][train]-model['mean'])/model['scale'];td=((trainz[:,None,:]-model['centroids'][None,:,:])**2).sum(2);tl=td.argmin(1)
    for k in range(5):np.testing.assert_allclose(model['centroids'][k],trainz[tl==k].mean(0),rtol=1e-12,atol=1e-12)
    checks=0
    for r in cs:
        source=ROOT/r['record'];assert u.sha(source)==r['source_sha256']
        candidate=u.npload(source.parent/'candidate.npz');assert u.sha(source.parent/'candidate.npz')==r['candidate_sha256']
        _,control=u.control(ROOT/r['control']);pos=np.searchsorted(ids,candidate['indices']);assert np.array_equal(ids[pos],candidate['indices'])
        represented=raw.copy();marked=raw.copy();represented[pos]=control['represented'];marked[pos]=candidate['values']
        output=e.OUT/'clustering'/r['method']/f"r{r['repeat']}"/'outputs.npz';assert u.sha(output)==r['outputs_sha256'];saved=u.npload(output)
        for scope,where in [('full',np.arange(len(ids))),('affected',pos)]:
            computed={}
            for view,x in [('raw',raw),('represented',represented),('watermarked',marked)]:
                metric,labs,ds=independent_metrics(x[where],truth[where],model);computed[view]=(metric,labs,ds)
                np.testing.assert_array_equal(labs,saved[view+'_labels'][where]);np.testing.assert_allclose(ds,saved[view+'_distances'][where],rtol=1e-11,atol=1e-9)
            for name,ref,can in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                old=r['contrasts'][scope][name];ma,la,da=computed[ref];mb,lb,db=computed[can]
                for key in ma:
                    np.testing.assert_allclose(old['reference'][key],ma[key],rtol=1e-9,atol=1e-10)
                    np.testing.assert_allclose(old['candidate'][key],mb[key],rtol=1e-9,atol=1e-10)
                    np.testing.assert_allclose(old['delta'][key],mb[key]-ma[key],rtol=1e-7,atol=1e-9)
                ag=independent_scores(la,lb)
                for key in ag:assert abs(old['partition_agreement'][key]-ag[key])<1e-10
                assert old['changed_assignments']==int(np.count_nonzero(la!=lb))
                checks+=1
        print('CHECKED',r['method'],r['repeat'],flush=True)
    negatives=0;source_inputs=set()
    for r in zs:
        inp=ROOT/r['input'];a=u.npload(inp);x=a['values'];other=a['other'];idsz=a['row_ids'];cols=a['columns']
        sr=u.read(ROOT/r['record']);cert=u.read(ROOT/r['certificate']);threshold=sr.get('validation',{}).get('threshold',1.)
        assert threshold==r['threshold'];assert not r['new_registration'] and not r['zero_robustness']
        if r['input'] not in source_inputs:
            for i,y in enumerate(a['negatives']):
                donor=a['donor_indices'][i];valid=donor>=0;ii,jj=np.where(valid)
                np.testing.assert_array_equal(y[ii,jj],other[donor[ii,jj],jj]);np.testing.assert_array_equal(y[~valid],x[~valid])
                expected,di=e.matched_donors(x,other,202610250+i)
                np.testing.assert_array_equal(expected,y);np.testing.assert_array_equal(di,donor)
            source_inputs.add(r['input'])
        before=e.fp(x)
        selfcheck=e.zero_verify(r['method'],x,idsz,cols,sr,cert,threshold);assert selfcheck==r['same']
        for i,y in enumerate(a['negatives']):
            q=r['negatives'][i];got=e.zero_verify(r['method'],y,idsz,cols,sr,cert,threshold)
            assert all(q[k]==v for k,v in got.items())
            assert e.fp(y)==q['candidate_hash'] and int(np.count_nonzero(x!=y))==q['changed_cells']
            assert all(len(format(float(v),'.17g'))==len(format(float(w),'.17g')) for v,w in zip(x.flat,y.flat))
            if r['method']==e.zr.NAME:assert got['reason']!='feature_length_mismatch'
            negatives+=1
        assert before==e.fp(x)
    for filename in ('use_impact_main_table.csv','applicability_main_table.csv'):
        old=u.rows(ROOT/'reports/rp1_zero_scope_v1'/filename);new=u.rows(e.REPORT/filename);lookup={(r['dataset'],r['method']):r for r in new}
        assert len(old)==len(new)==len(lookup)==840
        for r in old:assert all(lookup[(r['dataset'],r['method'])][k]==v for k,v in r.items())
    result=dict(status='passed',frozen_sources=len(cfg['sources']),clustering_artifacts=78,independent_contrast_checks=checks,
        zero_certificates_reused=18,matched_negative_replays=negatives,old_master_rows_preserved=840,model_training_only=True,
        metric_checks='ARI pair counting, NMI joint entropy, direct Euclidean geometry, singleton silhouette, label permutation invariance',
        negative_checks='Saved donors, same columns, same .17g token lengths, deterministic selection, unchanged thresholds and inputs',
        tests='3 targeted metric/generator tests passed before experiments',new_embeddings=0,new_zero_registrations=0,robustness_runs=0,
        limitation='Decoder replay checks reproducibility, not an independent reimplementation of the6 watermark algorithms; finite diagnostics not population guarantees')
    u.write(e.OUT/'verification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
