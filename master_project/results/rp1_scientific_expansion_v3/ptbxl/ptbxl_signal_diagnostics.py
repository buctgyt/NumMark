"""Read-only postprocessing of saved D20 validation artifacts; no re-embedding.

Einthoven residual follows I=(LA-RA), II=(LL-RA), III=(LL-LA),
so E=I+III-II. Existing acquisition/rounding residual is retained as baseline.
No clinical tolerance is inferred from this electrical identity.
"""
from pathlib import Path
import csv,json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/rp1_scientific_expansion_v3'
DEST=OUT/'ptbxl'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def signal(x):
    x=np.asarray(x,float);e=x[:,:,0]+x[:,:,2]-x[:,:,1];d=np.diff(x,axis=1)/.01
    return dict(records=len(x),cells=x.size,e_count=e.size,e_sum2=float(np.sum(e*e)),
        e_abs_sum=float(abs(e).sum()),e_max_abs=float(abs(e).max()) if e.size else 0.,
        waveform_sum2=float(np.sum(x*x)),derivative_count=d.size,derivative_sum2=float(np.sum(d*d)))

def combined(a,b):
    return {k:max(a[k],b[k]) if k=='e_max_abs' else a[k]+b[k] for k in a}

def summary(s):
    return dict(records=s['records'],einthoven_rmse_mV=float(np.sqrt(s['e_sum2']/s['e_count'])),
        einthoven_mean_abs_mV=s['e_abs_sum']/s['e_count'],einthoven_max_abs_mV=s['e_max_abs'],
        waveform_rms_mV=float(np.sqrt(s['waveform_sum2']/s['cells'])),
        derivative_rms_mV_per_second=float(np.sqrt(s['derivative_sum2']/s['derivative_count'])))

def main():
    dataset=ROOT/'data/derived/scientific_expansion_v3/D20/prepared.npz'
    control=OUT/'baselines/D20/validation/controls.npz'
    with np.load(dataset,allow_pickle=False) as f:
        values=f['values'];mask=(f['split']==3)&f['eligible'];phase_ids=np.flatnonzero(mask)
        assert f['field_names'][:3].tolist()==['I','II','III']
    with np.load(control,allow_pickle=False) as f:indices=f['indices'];represented=f['represented']
    assert set(indices.tolist())<=set(phase_ids.tolist())
    raw=values[indices].astype(float);represented=represented.astype(float)
    rest=signal(values[np.setdiff1d(phase_ids,indices)]);rawstat=signal(raw);repstat=signal(represented)
    baseline=dict(support=dict(raw=summary(rawstat),represented=summary(repstat)),
        full_eligible_phase=dict(raw=summary(combined(rest,rawstat)),represented=summary(combined(rest,repstat))))
    rows=[];artifacts={str(dataset.relative_to(ROOT)):sha(dataset),str(control.relative_to(ROOT)):sha(control)}
    pending=[]
    for path in sorted((OUT/'execution/D20').glob('*/validation/r*/record.json')):
        record=json.loads(path.read_text());candidate=path.parent/'candidate.npz'
        if record.get('status')!='validation_complete_including_failures':
            pending.append(dict(record=str(path.relative_to(ROOT)),status=record.get('status')));continue
        h=sha(candidate);assert record['artifacts'][str(candidate.relative_to(ROOT))]==h
        with np.load(candidate,allow_pickle=False) as f:
            assert np.array_equal(f['indices'],indices);watermarked=f['values'].astype(float)
        assert watermarked.shape==raw.shape and np.isfinite(watermarked).all()
        st=signal(watermarked);support=summary(st);full=summary(combined(rest,st))
        delta=watermarked-represented;total=watermarked-raw;dd=np.diff(delta,axis=1)/.01
        row=dict(method=record['method'],repeat=record['repeat'],support_records=len(indices),eligible_phase_records=len(phase_ids),
            changed_records=int(np.any(delta!=0,axis=(1,2)).sum()),
            support_watermark_rmse_mV=float(np.sqrt(np.mean(delta*delta))),
            support_total_rmse_mV=float(np.sqrt(np.mean(total*total))),
            support_derivative_change_rmse_mV_per_second=float(np.sqrt(np.mean(dd*dd))),
            full_phase_watermark_rmse_mV=float(np.sqrt(np.sum(delta*delta)/(len(phase_ids)*1000*12))),
            full_phase_derivative_change_rmse_mV_per_second=float(np.sqrt(np.sum(dd*dd)/(len(phase_ids)*999*12))),
            support_einthoven_rmse_mV=support['einthoven_rmse_mV'],
            support_einthoven_rmse_delta_vs_raw_mV=support['einthoven_rmse_mV']-baseline['support']['raw']['einthoven_rmse_mV'],
            full_phase_einthoven_rmse_mV=full['einthoven_rmse_mV'],
            detection_pass=record['detection_validation']['detection_checks_pass'])
        rows.append(row);artifacts[str(candidate.relative_to(ROOT))]=h;artifacts[str(path.relative_to(ROOT))]=sha(path)
    if not rows:raise RuntimeError('No completed D20 validation artifacts; rerun after formal validation')
    obj=dict(baseline=baseline,rows=rows,pending=pending,input_sha256=artifacts,
        script_sha256=sha(Path(__file__)),source='https://doi.org/10.1016/j.jacc.2007.01.024',
        protocol='Saved candidates only; no new embedding or parameter choice. Report support and full eligible phase separately. Derivatives are first differences divided by0.01s within records.',
        clinical_threshold=None,scope='Electrical limb-lead consistency and signal changes; no diagnosis of clinical usability')
    (DEST/'signal_diagnostics.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (DEST/'signal_diagnostics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(rows=len(rows),pending=len(pending),baseline=baseline),ensure_ascii=False))

if __name__=='__main__':main()
