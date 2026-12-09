#!/usr/bin/env python3
"""Independent direct-field PDO recomputation and catalog consistency checks."""
import json
from pathlib import Path
import numpy as np
import expand_regions_events_v3 as m

b=m.b;OUT=m.ROOT/'results/rp1_science_extensions_v5'


def main():
    cfg=m.read(m.ROOT/'configs/rp1/rp1_science_extensions_v5.json')
    assert all(b.sha(m.ROOT/p)==h for p,h in cfg['scripts'].items())
    assert b.sha(m.ROOT/'data/processed/oisst_train_original.nc')==cfg['source_data_sha256']
    z=np.load(OUT/'Original_models_and_indices.npz');dates=z['dates'];months=z['months'];month='2014-06'
    ids=np.flatnonzero(np.char.startswith(dates,month));j=np.flatnonzero(months==month)[0]
    d=m.old.load_data(1253,1305);idx=d['idx'];lat=d['lat'][idx//360];w=np.cos(np.deg2rad(lat)).astype(float);north=z['pdo_north_mask']
    def pc(field):
        a=field.mean(axis=1)-z['pdo_monthly_climatology_C'][5]
        a-=a@w/w.sum()
        return float((a[north]*np.sqrt(w[north]))@z['pdo_mode']/z['pdo_scale'])
    original=pc(d['x'][:,ids-1253]);np.testing.assert_allclose(original,z['pdo'][j],atol=1e-10,rtol=0)
    catalog=m.read(m.ROOT/'results/rp1_method_science_v4/saved_candidates.json');errors={}
    for pid in ['rcv01','wgtd01','shehab04']:
        row=next(r for r in catalog if r['point_id']==pid and r['host'][0]==1253)
        x=b.read_nc(m.ROOT/row['file'],d);score=pc(x[:,ids-1253]);saved=np.load(OUT/f'{pid}_indices.npz')['PDO'][j]
        np.testing.assert_allclose(score,saved,atol=1e-10,rtol=0);errors[pid]=abs(score-saved)
    original_events=m.read(OUT/'Original_DMI_events.json');candidate_events=m.read(OUT/'candidate_DMI_events.json')
    # This run found no changes; verify full intervals rather than only a count.
    assert all(r['events']==original_events for r in candidate_events)
    assert m.read(OUT/'changed_DMI_labels.json')==[]
    assert not z['pdo_train_month_mask'][months>='2010-01'].any()
    b.dump(OUT/'independent_verification.json',dict(status='PASS',direct_month=month,direct_PDO_errors=errors,
        Original_PDO_error=abs(original-z['pdo'][j]),all_nine_DMI_event_intervals_equal=True,source_hashes_unchanged=True,
        checker_sha256=b.sha(__file__),scope='direct field recomputation for three families plus all DMI catalogs; unit tests cover duration/confirmation and spectral bands'))
    print('PASS',errors)


if __name__=='__main__':main()
