"""Independent checks for scientific_existing_v1; no experiments rerun."""
from pathlib import Path
import csv,json,sys,time
import numpy as np
from scipy import signal,stats
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as io
CFG=ROOT/'configs/rp1/scientific_existing_v1/protocol.json'
REPORT=ROOT/'reports/rp1_scientific_existing_v1'
OUT=ROOT/'results/rp1_scientific_existing_v1'
def main():
    cfg=json.loads(CFG.read_text());checks=0;t=time.monotonic()
    for p,h in cfg['sources'].items():assert io.sha(ROOT/p)==h,p
    execution=json.loads((OUT/'execution.json').read_text())
    for p,h in execution['outputs'].items():assert io.sha(ROOT/p)==h,p
    index=list(csv.DictReader((REPORT/'artifact_index.csv').open(encoding='utf-8-sig')))
    details=list(csv.DictReader((REPORT/'scientific_details.csv').open(encoding='utf-8-sig')))
    byfile={}
    for d in details:byfile.setdefault(d['per_record_file'],[]).append(d)
    jobs={(j['dataset'],j['method'],str(j['repeat'])):j for j in cfg['jobs']}
    ds={}
    for did,v in cfg['datasets'].items():
        with np.load(ROOT/v['prepared'],allow_pickle=False) as z:
            ds[did]={k:z[k] for k in ['values','split','field_names']}
    sampled=0;scalar_records=0
    for ii,item in enumerate(index,1):
        p=ROOT/item['path'];assert io.sha(p)==item['sha256']
        j=jobs[item['dataset'],item['method'],item['repeat']];did=item['dataset'];source=ds[did]
        with np.load(ROOT/j['candidate'],allow_pickle=False) as z:si=z['indices'];wm=z['values'].astype(float)
        with np.load(ROOT/j['control_arrays'],allow_pickle=False) as z:
            ci=z['indices'];cv=z['represented']
        loc={int(k):v for v,k in enumerate(ci)};rep=cv[[loc[int(k)] for k in si]].astype(float)
        raw=source['values'][si].astype(float)
        with np.load(p,allow_pickle=False) as z:a=dict(z)
        expected_idx=np.flatnonzero(source['split']==3)
        np.testing.assert_array_equal(a['indices'],expected_idx)
        pos=np.searchsorted(a['indices'],si)
        np.testing.assert_array_equal(a['indices'][pos],si)
        mask=np.zeros(len(expected_idx),bool);mask[pos]=True
        np.testing.assert_array_equal(a['embedding_support'],mask)
        # Independent aggregation of every stored per-record metric.
        for d in byfile[item['path']]:
            v=a[d['comparison']+'__'+d['metric']]
            v=v[mask] if d['scope']=='embedding_support' else v
            v=v[np.isfinite(v)]
            assert len(v)==int(d['valid_n'])
            if len(v):
                identity=1 if d['kind']=='similarity' else 0
                np.testing.assert_allclose(float(d['mean']),np.sum(v)/len(v),rtol=1e-12,atol=1e-13)
                np.testing.assert_allclose(float(d['rms']),np.sqrt(np.dot(v,v)/len(v)),rtol=1e-12,atol=1e-13)
                np.testing.assert_allclose(float(d['p95_abs']),np.percentile(abs(v-identity),95),rtol=1e-12,atol=1e-13)
                assert int(d['different_records'])==np.count_nonzero(v!=identity)
            checks+=1
        fields=source['field_names'].tolist()
        if did in ['D09','D13']:
            for name,x in zip(['raw','represented','watermarked'],[raw,rep,wm]):
                if did=='D09':
                    v=(x[:,fields.index('Global_active_power')]/60*1000
                       -x[:,fields.index('Sub_metering_1')]-x[:,fields.index('Sub_metering_2')]-x[:,fields.index('Sub_metering_3')])
                    v=v[:,None]
                else:
                    c=x[:,fields.index('Cement')];water=x[:,fields.index('Water')]
                    den=c+x[:,fields.index('Blast Furnace Slag')]+x[:,fields.index('Fly Ash')]
                    v=np.column_stack([water/c,water/den])
                np.testing.assert_allclose(a[name+'_scalar'][pos],v,rtol=1e-12,atol=1e-10)
                scalar_records+=len(x)
            for pair,aa,bb in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                delta=a[bb+'_scalar']-a[aa+'_scalar']
                for jj,metric in enumerate(['unmetered_energy_delta'] if did=='D09' else ['water_cement_ratio_delta','water_binder_ratio_delta']):
                    np.testing.assert_allclose(a[pair+'__'+metric],delta[:,jj],rtol=1e-12,atol=1e-13)
        # Independently rederive 5 evenly spaced support records per artifact.
        sel=np.unique(np.linspace(0,len(si)-1,min(5,len(si))).astype(int))
        if did=='D21':
            for q in sel:
                tops=[]
                for name,x in zip(['raw','represented','watermarked'],[raw,rep,wm]):
                    top=sorted(range(512),key=lambda k:(-float(x[q,k]),k))[:20];tops.append(top)
                    np.testing.assert_array_equal(a[name+'_top20'][pos[q]],top)
                for pair,aa,bb in [('representation',0,1),('watermark',1,2),('total',0,2)]:
                    v=len(set(tops[aa])&set(tops[bb]))/20
                    np.testing.assert_allclose(a[pair+'__top20_overlap'][pos[q]],v)
                    rho=stats.spearmanr([raw,rep,wm][aa][q],[raw,rep,wm][bb][q]).statistic
                    np.testing.assert_allclose(a[pair+'__spearman_rank'][pos[q]],rho,rtol=1e-12,atol=1e-12,equal_nan=True)
                sampled+=1
        if did=='D14':
            for q in sel:
                mags=[];probs=[];freqs=[]
                for x in [raw,rep,wm]:
                    mag=np.column_stack([np.sqrt(sum(x[q,:,j]**2 for j in range(3))),
                                         np.sqrt(sum(x[q,:,j]**2 for j in range(3,6)))])
                    f,pow=signal.periodogram(mag,fs=50,window=np.hanning(128),detrend='constant',return_onesided=True,scaling='spectrum',axis=0)
                    pp=pow[1:]/pow[1:].sum(axis=0)
                    freqs.append(f[1:][np.argmax(pow[1:],axis=0)])
                    mags.append(mag);probs.append(pp)
                for v,name in enumerate(['raw','represented','watermarked']):
                    expected=a[name+'_scalar'][pos[q]];finite=np.isfinite(expected)
                    np.testing.assert_allclose(expected[finite],freqs[v][finite],rtol=0,atol=1e-12)
                for pair,aa,bb in [('representation',0,1),('watermark',1,2),('total',0,2)]:
                    for g,prefix in enumerate(['acc','gyro']):
                        rms=np.sqrt(np.mean((mags[aa][:,g]-mags[bb][:,g])**2))
                        np.testing.assert_allclose(a[pair+'__'+prefix+'_magnitude_rmse'][pos[q]],rms,rtol=1e-10,atol=1e-12)
                        tv=.5*np.sum(abs(probs[aa][:,g]-probs[bb][:,g]))
                        expected=a[pair+'__'+prefix+'_spectrum_tv'][pos[q]]
                        if np.isfinite(expected):np.testing.assert_allclose(expected,tv,rtol=1e-9,atol=1e-11)
                sampled+=1
        if ii%60==0:print('VERIFIED',ii,'/',len(index),flush=True)
    assert len(index)==336 and len(details)==8820
    old=list(csv.DictReader((REPORT/'rna_legacy_reuse.csv').open(encoding='utf-8-sig')))
    assert len(old)==78 and sum(r['saved_reused']=='True' for r in old)==72
    for r in old:
        if r['saved_reused']=='True':np.testing.assert_allclose(float(r['legacy_saved']),float(r['legacy_formula_recheck']),rtol=0,atol=1e-12)
    io.write(OUT/'verification.json',dict(status='passed',source_hashes_checked=len(cfg['sources']),
        artifact_hashes_checked=len(index),all_metric_aggregates_checked=checks,independent_scalar_records=scalar_records,
        independently_sampled_HAR_RNA_records=sampled,legacy_RNA_saved_checks=72,filled_missing_RNA=6,
        comparisons='scipy.signal.periodogram vs custom FFT; scipy.spearmanr and Python stable sorting; independent scalar formulas',
        limitations='Independent formulas on all power/concrete records and five support records per HAR/RNA artifact, not all HAR/RNA arrays independently rederived.',
        verification_script_sha256=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('VERIFICATION PASSED',checks,'metric aggregates',sampled,'independent HAR/RNA samples',flush=True)
if __name__=='__main__':main()
