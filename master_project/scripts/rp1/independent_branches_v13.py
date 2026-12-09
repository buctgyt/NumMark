#!/usr/bin/env python3
"""Separate mechanism pilots for zero watermarking and generated tables.

Neither branch is counted as a 24th/25th observational-data comparison method.
"""
import argparse
import hashlib
import hmac
from pathlib import Path
import numpy as np
import grouped_budget_v13 as g

OUT=g.OUT/'remaining10/pilots'


def triangles(coords,region):
    ids=np.flatnonzero(coords['region_id']==region);lookup={int(coords['indices'][i]):i for i in ids};triples=[]
    for flat,i in lookup.items():
        corners=[flat,flat+1440,flat+1441,flat+1]
        if flat%1440==1439 or not all(v in lookup for v in corners):continue
        a,b,c,d=[lookup[v] for v in corners]
        triples.extend([(a,b,c),(a,c,d)])  # clockwise viewed in lon/lat plane
    return np.array(triples,int)


def fingerprint(x,coords,tri,mean,std,length=32,expansion=1000):
    # Explicit dimensionless SST-surface adaptation; geographic rows are intact.
    xyz=np.column_stack([coords['lon']/.25,coords['lat']/.25,(x-mean)/std])
    v=xyz[tri];edges=np.linalg.norm(np.roll(v,-1,axis=1)-v,axis=2)
    longest=edges.argmax(1);rows=np.arange(len(tri));lo=edges[rows,longest];short=edges.min(1)
    assert np.all(short>0)
    bucket=(np.floor(lo/short*expansion).astype(int)%length)
    front=edges[rows,(longest-1)%3];back=edges[rows,(longest+1)%3];bits=(back>=front).astype(int)
    count=np.bincount(bucket,minlength=length);ones=np.bincount(bucket,weights=bits,minlength=length)
    # Source convention: ties, including empty buckets, become 1; coverage exposed.
    return (ones>=count-ones).astype(np.uint8),count


def nc(a,b):
    a=a.astype(float);b=b.astype(float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else float(np.array_equal(a,b))


def zero():
    folder=OUT/'TIN';folder.mkdir(parents=True,exist_ok=True)
    plan=dict(id='S09',source='https://www.mdpi.com/2220-9964/10/8/559',read_scope='Sections2.1-2.3 equations1-3;3.2 original32bit/.75 setting',
        adapter='native-grid clockwise triangles within four boxes; x/y divided by .25degree, z standardized with1982-2006 global scalar mean/std; not geographic elevation units',
        length=32,expansion=1000,original_threshold=.75,calibration='2009 dates: separate-day same-grid pairs,20 dates/region; threshold nextafter(max of negative correlations,+inf)',
        test='20 dates each in2024 and2025 perregion; self copy positive, next selected date negative, alternate region negative; all selected before feature construction',
        comparison='zero-watermark separate function; fingerprint is not user message capacity; registry is local file, no legal ownership claim',
        limits='No inference of attack robustness or global false-positive rate; empty buckets counted, no exclusion to improve results',created_utc=g.base.now(),source_sha256={str(Path(__file__).relative_to(g.ROOT)):g.sha(__file__)})
    if (folder/'protocol.json').exists():raise FileExistsError(folder)
    g.dump(folder/'protocol.json',plan)
    dates=np.load(g.core.REF/'dates.npy');q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r');scale=g.read(g.core.REF/'extraction.json')['scale_factor']
    train=np.asarray(q[(dates>=np.datetime64('1982-01-01'))&(dates<np.datetime64('2007-01-01'))],float)*scale
    mean,std=float(train.mean()),float(train.std());del train
    coords=dict(np.load(g.core.REF/'coordinates.npz'));tr={r:triangles(coords,r) for r in range(4)}
    cal=q[(dates>=np.datetime64('2009-01-01'))&(dates<np.datetime64('2010-01-01'))]
    selection=np.linspace(0,len(cal)-1,20,dtype=int);cf={};coverage=[]
    for r in range(4):
        cf[r]=[fingerprint(np.asarray(cal[i],float)*scale,coords,tr[r],mean,std)[0] for i in selection]
    negatives=[nc(cf[r][i],cf[r][(i+1)%20]) for r in range(4) for i in range(20)]
    threshold=float(np.nextafter(max(negatives),np.inf))
    g.dump(folder/'calibration.json',dict(threshold=threshold,negative_correlations=negatives,mean=mean,std=std,days=selection.tolist(),saturation=threshold>1.))
    rows=[];saved={}
    for year in (2024,2025):
        p=g.OUT/'data'/f'daily_{year}';q=np.load(p/'original.npy');dd=np.load(p/'dates.npy');ix=np.linspace(0,len(q)-1,20,dtype=int)
        hashes=g.base.arrhash(q);features={}
        for r in range(4):
            features[r]=[]
            for i in ix:
                fp,count=fingerprint(q[i].astype(float)*scale,coords,tr[r],mean,std);features[r].append(fp)
                coverage.append(dict(year=year,region=r,date=str(dd[i]),covered_bins=int(np.count_nonzero(count)),triangles=len(tr[r])))
            saved[f'{year}_r{r}']=np.array(features[r])
        for r in range(4):
            for j,i in enumerate(ix):
                a=features[r][j]
                for kind,b in [('self',a.copy()),('other_date',features[r][(j+1)%20]),('other_region',features[(r+1)%4][j])]:
                    score=nc(a,b);rows.append(dict(year=year,region=r,date=str(dd[i]),kind=kind,score=score,paper_threshold_accept=score>=.75,calibrated_accept=score>=threshold,identical_fingerprint=bool(np.array_equal(a,b))))
        assert g.base.arrhash(q)==hashes
    np.savez_compressed(folder/'fingerprints.npz',**saved);g.write_csv(folder/'detections.csv',rows);g.write_csv(folder/'coverage.csv',coverage)
    g.dump(folder/'summary.json',dict(status='MECHANISM_PILOT_COMPLETE',main23_panel_member=False,test_rows=len(rows),unchanged_raw_arrays=True,
        counts={kind:dict(n=sum(r['kind']==kind for r in rows),paper_accepted=sum(r['kind']==kind and r['paper_threshold_accept'] for r in rows),calibrated_accepted=sum(r['kind']==kind and r['calibrated_accept'] for r in rows),exact_collisions=sum(r['kind']==kind and r['identical_fingerprint'] for r in rows)) for kind in ['self','other_date','other_region']},
        covered_bins_range=[min(r['covered_bins'] for r in coverage),max(r['covered_bins'] for r in coverage)],calibration_saturated=threshold>1.,
        scientific_result='Raw arrays identical by hash; any deterministic downstream result on the same arrays is identical. This does not establish ownership discrimination.'))


def muse_score(rows,key):
    # Source fixed-column variant. Native integer serialization is platform-independent.
    selected=np.asarray(rows[:,[0,14,29]],dtype='<i2')
    return np.array([hmac.new(key,v.tobytes(),hashlib.sha256).digest()[0]&1 for v in selected],float)


def muse():
    folder=OUT/'MUSE';folder.mkdir(parents=True,exist_ok=True)
    source=g.ROOT/'results/rp1_expanded_panel_v11/training/daily/training_windows.npz'
    plan=dict(id='G03',source='https://arxiv.org/html/2505.24267v1',read_scope='Section3.1-3.4,Algorithm1 andfixed-column ablation',
        adapter='fixed columns0/14/29; hash parity Bernoulli score; independent multivariate Gaussian generator fit only on existing training windows; native int16 .01C before selection; unbiased random tie resolution',
        generator='30-dimensional Gaussian, covariance ridge1e-6; statistical generator, no neural model or TabSyn claim',
        rows=512,candidate_counts=[2,4],repeats=3,calibration_tables=20,
        columns='30 consecutive SST days; generated rows are independent windows, never concatenate as an annual observation',
        controls='same generation pool first candidate without watermark; marked with wrong keys; real held-out windows diagnostic only',
        repeat_mask='Fixed-column hashes include native integer values; repeated tuples counted. No repeated-column masking in this registered source ablation.',
        task_scope='window distribution and lag structure only; annual MHW/DHW and fixed spatial reconstruction unsupported at this stage',
        source_sha256={str(source.relative_to(g.ROOT)):g.sha(source),str(Path(__file__).relative_to(g.ROOT)):g.sha(__file__)},created_utc=g.base.now())
    if (folder/'protocol.json').exists():raise FileExistsError(folder)
    g.dump(folder/'protocol.json',plan)
    train=np.load(source)['train'].astype(float);mean=train.mean(0);cov=np.cov(train,rowvar=False)+np.eye(30)*1e-6;ch=np.linalg.cholesky(cov)
    np.savez_compressed(folder/'generator.npz',mean=mean,covariance=cov)
    def generate(seed,n):
        a=np.random.default_rng(seed).standard_normal((n,30))@ch.T+mean
        ticks=np.rint(a/.01);assert ticks.min()>-32768 and ticks.max()<32767
        return ticks.astype(np.int16)
    cal=[]
    for i in range(20):
        key=hashlib.sha256(f'v13/MUSE/cal/{i}'.encode()).digest();data=generate(13000+i,512)
        cal.append(float(muse_score(data,key).mean()))
    threshold=float(np.nextafter(max(cal),np.inf));g.dump(folder/'calibration.json',dict(scores=cal,threshold=threshold))
    rows=[]
    for m in (2,4):
        for i in range(3):
            key=hashlib.sha256(f'v13/MUSE/test/{i}'.encode()).digest();pool=generate(23000+i,512*m).reshape(512,m,30);scores=muse_score(pool.reshape(-1,30),key).reshape(512,m)
            rng=np.random.default_rng(34000+i);chosen=np.array([rng.choice(np.flatnonzero(row==row.max())) for row in scores])
            marked=pool[np.arange(512),chosen];original=pool[:,0];wrong=hashlib.sha256(key+b'wrong').digest()
            d=(marked.astype(float)-original.astype(float))*.01
            for kind,a,k in [('generated_unmarked',original,key),('generated_marked',marked,key),('wrong_key',marked,wrong)]:
                unique=len(np.unique(a[:,[0,14,29]],axis=0));score=float(muse_score(a,k).mean())
                rows.append(dict(candidates=m,repeat=i,kind=kind,score=score,accepted=score>=threshold,repeated_hash_tuples=len(a)-unique,
                    mean_C=float(a.mean()*.01),std_C=float(a.std()*.01),lag1_difference_RMS_C=float(np.sqrt(np.mean(np.diff(a.astype(float)*.01,axis=1)**2))),
                    invalid_temperature_values=int(np.count_nonzero((a<-300)|(a>4500))),paired_selection_RMS_C=float(np.sqrt(np.mean(d*d)))))
            np.savez_compressed(folder/f'm{m}_r{i}.npz',candidate_pool=pool,selected_indices=chosen,marked=marked,unmarked=original)
    g.write_csv(folder/'results.csv',rows)
    g.dump(folder/'summary.json',dict(status='MECHANISM_PILOT_COMPLETE',main23_panel_member=False,rows=len(rows),
        counts={kind:dict(n=sum(r['kind']==kind for r in rows),accepted=sum(r['kind']==kind and r['accepted'] for r in rows)) for kind in ['generated_unmarked','generated_marked','wrong_key']},
        limitations=['Single fitted statistical generator; no general generator-quality claim','Fixed-column no-mask source ablation, not full adaptive implementation','Selection difference is between generated alternatives, not observation perturbation','No annual science-task result; generated data may violate physical range, recorded without clipping']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('branch',choices=['zero','muse']);a=ap.parse_args()
    {'zero':zero,'muse':muse}[a.branch]()
