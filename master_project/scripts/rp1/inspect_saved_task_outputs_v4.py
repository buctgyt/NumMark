"""Read stored original outputs and masks only; no task/model evaluation."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def digest(a):
    a=np.asarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()

def main():
    rows={}; files={}
    for did,group,keys in [('D09','rp1_scientific_existing_v1',['indices','row_ids','raw_scalar']),('D13','rp1_scientific_existing_v1',['indices','row_ids','raw_scalar']),('D10','rp1_scientific_expansion_v2',['indices','row_ids','day_names','groups','raw__mean','raw__earliest','raw__unique'])]:
        paths=sorted((ROOT/'results'/group/'per_record'/did).rglob('*.npz'))
        assert paths
        with np.load(paths[0],allow_pickle=False) as a: baseline={k:a[k] for k in keys}
        expected={k:digest(v) for k,v in baseline.items()}
        for p in paths:
            with np.load(p,allow_pickle=False) as a:
                assert {k:digest(a[k]) for k in keys}==expected,p
            files[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
        protocol=json.loads((ROOT/f'configs/rp1/{group.removeprefix("rp1_")}/protocol.json').read_text())
        with np.load(ROOT/protocol['datasets'][did]['prepared'],allow_pickle=False) as a:
            idx=baseline['indices'];assert np.all(a['split'][idx]==3)
            np.testing.assert_array_equal(a['row_ids'][idx],baseline['row_ids'])
            np.testing.assert_array_equal(np.flatnonzero(a['split']==3),idx)
            eligible=a['eligible'] if 'eligible' in a else np.ones(len(a['split']),bool)
            expected_idx=np.flatnonzero((a['split']==3)&eligible)
            full_eligible=np.array_equal(expected_idx,idx)
        scalars=baseline['raw__mean'][:,0] if did=='D10' else baseline['raw_scalar'][:,1 if did=='D13' else 0]
        assert np.isfinite(scalars).all()
        info={'artifact':str(paths[0].relative_to(ROOT)),'copies_equal':len(paths),'arrays_sha256':expected,'numeric_records':len(idx),'full_eligible_indices_match':bool(full_eligible),'original_output_count':len(scalars),'original_output_min':float(scalars.min()),'original_output_max':float(scalars.max()),'original_output_mean':float(scalars.mean()),'protocol':f'configs/rp1/{group.removeprefix("rp1_")}/protocol.json','verification':f'results/{group}/verification.json'}
        if did=='D10':
            groups=baseline['groups'];assert groups.shape[1]==24;assert groups.min()>=0 and groups.max()<len(idx)
            info.update(complete_days=len(groups),original_unique_peak_days=int(baseline['raw__unique'][:,0].sum()),original_tied_peak_days=int((~baseline['raw__unique'][:,0]).sum()))
        rows[did]=info
    print(json.dumps({'datasets':rows,'files':files,'scope':'Only reads saved raw output arrays, counts and identifiers; no new predictions or scientific computations.'},ensure_ascii=False))

if __name__=='__main__':main()
