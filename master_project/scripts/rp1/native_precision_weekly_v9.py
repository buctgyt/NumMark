"""Weekly native-save screening; no invented conversion of normalized variance.

No weekly configuration is certified against limit2 without a matched Celsius
uncertainty field. Exact value equality can justify reusing historical evidence;
changed files need new detection and task inference before any pass declaration.
"""
import common_evaluation_v6 as a
import comparable_best_v8 as b
import numpy as np
import netCDF4
OUT=a.ROOT/'results/rp1_native_precision_v9/weekly'

def run():
    OUT.mkdir(parents=True,exist_ok=True);ds={s:a.c.prior.old.load_data(s,s+52) for s in range(1253,1617,52)}
    original=np.concatenate([ds[s]['x'].T for s in ds]);packed=np.rint(original/.01).astype(np.int16)
    np.testing.assert_array_equal(packed.astype(float)*.01,original)
    dates=np.concatenate([ds[s]['times'] for s in ds]);idx=ds[1253]['idx'];rows=[]
    old={r['point']:r for r in b.rows(a.ROOT/'results/rp1_comparable_best_v8/weekly_all_configurations.csv')}
    for p in a.catalog():
        pid=p['point_id'];folder=OUT/'candidates';folder.mkdir(exist_ok=True);path=folder/f'{pid}.nc';rec=path.with_suffix('.json')
        if rec.exists():rows.append(b.read(rec));continue
        x=a.c.load_candidate(p,ds);q=np.rint(x/.01).astype(np.int64);assert q.min()>-32768 and q.max()<32767
        with netCDF4.Dataset(path,'w') as nc:
            nc.createDimension('time',len(dates));nc.createDimension('cell',len(idx))
            v=nc.createVariable('sst','i2',('time','cell'),fill_value=np.int16(32767),zlib=True,complevel=1)
            # Decimal .01 in float64 matches this branch's existing Original decoding.
            # Raw centidegree integers remain the source product's codes.
            v.scale_factor=np.float64(.01);v.add_offset=np.float64(0);v.units='degC';v.set_auto_maskandscale(False);v[:]=q.astype(np.int16)
            nc.createVariable('time','f8',('time',))[:]=dates;nc['time'].units='days since 1800-01-01'
            nc.createVariable('indices','i4',('cell',))[:]=idx
        with netCDF4.Dataset(path) as nc:
            nc['sst'].set_auto_maskandscale(False);np.testing.assert_array_equal(nc['sst'][:],q);z=np.asarray(nc['sst'][:]).astype(float)*.01
        d=q-packed.astype(np.int64);same=np.array_equal(z,x);invalid=int(((q< -500)|(q>4000)).sum());o=old[pid]
        rr=dict(point=pid,method=p['method'],path=str(path.relative_to(a.ROOT)),sha256=b.sha(path),limit1=not invalid,invalid_values=invalid,
            limit2='证据不足',reason='Official weekly err is dimensionless normalized variance; matched first-guess uncertainty and verified Celsius conversion unavailable',
            original_roundtrip_equal=True,candidate_equal_to_historical=same,changed_by_packing=int(np.count_nonzero(z!=x)),
            input_RMS_C=float(np.sqrt(np.mean(d.astype(float)**2))*.01),input_max_C=float(abs(d).max()*.01),modified_fraction=float(np.mean(d!=0)),
            previous_detectable=o['eligible_observed_conditions'],historical_detection_reusable_by_exact_values=bool(same and o['eligible_observed_conditions']=='True'),
            task_results_reusable_by_exact_values=same,cohort=o['cohort'],parameters=o['parameters'])
        b.dump(rec,rr);rows.append(rr);print('weekly packed',pid,'same values',same,flush=True)
    b.savecsv(OUT/'packing_summary.csv',rows)
    identical={r['point'] for r in rows if r['candidate_equal_to_historical'] and r['limit1']}
    for name in ['weekly_all_task_results.csv']:
        rr=[dict(r,limit2='证据不足',evidence='Historical outputs reused only after exact full saved SST equality') for r in b.rows(a.ROOT/'results/rp1_comparable_best_v8'/name) if r['point'] in identical]
        b.savecsv(OUT/'unchanged_historical_tasks.csv',rr)
    b.dump(OUT/'summary.json',dict(status='PACKING_COMPLETE_UNCERTAINTY_UNRESOLVED',configurations=len(rows),methods=len({r['method'] for r in rows}),
        unchanged_configurations=len(identical),all_limit2_insufficient=True,new_model_inference=False,CPU_neural_fallback=False,
        documentation=[dict(url='https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2/err.wkmean.1990-present.nc.html',definition='Normalized Error Variance',units='dimensionless'),
            dict(url='https://stateoftheocean.osmc.noaa.gov/sur/uncertainty.php',definition='Index uncertainty also requires first-guess error field and spatial averaging assumptions; no direct local Celsius bound supplied')],
        limitation='No weekly best satisfying both conditions can be claimed. Changed candidates are not promoted using old task/detection results.'))

if __name__=='__main__':run()
