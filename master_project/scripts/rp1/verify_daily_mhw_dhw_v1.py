"""Numerical checks against author MHW code, native AK detector and direct DHW sums."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,importlib.util
from datetime import date
from pathlib import Path
import numpy as np
from prepare_daily_mhw_dhw_v1 import ROOT,OUT,REG,sha,dump
from run_daily_watermarks_v1 import load,akcfg,ak_score,PAYLOAD
from run_daily_science_v1 import candidate,evrange
from owb.keys import manifest_key,derived_key
from watermark.benchmark_contract.keys import read_hex_root
from baselines_v07.methods import AK
from owb.methods import ScalarMethod
from owb.payload import evaluate
import daily_mhw_dhw_v1 as m

def reference_module():
    original=OUT/'sources/marineHeatWaves.py';patched=OUT/'sources/marineHeatWaves_numpy25_compat.py'
    s=original.read_text();changes=[]
    for needle in ['doy[tt] = doy_leapYear[(month_leapYear == month[tt]) * (day_leapYear == day[tt])]',
                   'doyClim[i] = doy_leapYear[(month_leapYear == monthClim[i]) * (day_leapYear == dayClim[i])]']:
        assert s.count(needle)==1;s=s.replace(needle,needle+'.item()');changes.append(needle+' -> .item()')
    s=s.replace('np.NaN','np.nan');changes.append('np.NaN -> np.nan (NumPy 2 compatibility)')
    if patched.exists():assert patched.read_text()==s
    else:patched.write_text(s)
    dump(OUT/'sources/compatibility_changes.json',dict(source_sha256=sha(original),compat_sha256=sha(patched),changes=changes,algorithm_changes=False,
         source_url='https://raw.githubusercontent.com/ecjoliver/marineHeatWaves/master/marineHeatWaves.py'))
    spec=importlib.util.spec_from_file_location('mhw_reference',patched);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref);return ref

def original_check():
    cfg,ex,dates,_,x,c=load();cl=np.load(OUT/'mhw_climatology.npz');all_dates=np.load(OUT/'dates.npy');all_x=np.load(OUT/'original_packed.npy').astype(float)*ex['scale_factor']
    t=np.array([date.fromisoformat(str(d)).toordinal() for d in dates]);tc=np.array([date.fromisoformat(str(d)).toordinal() for d in all_dates]);_,_,doy=m.calendar(dates)
    ref=reference_module();rows=[]
    for ri,region in enumerate(cfg['regions']):
        ix=np.flatnonzero(c['region_id']==ri)
        for j in ix[[0,len(ix)//2,-1]]:
            rr,rc=ref.detect(t,x[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,all_x[:,j]])
            a,cat,ee=m.mhw_events(dates,x[:,j:j+1],cl['seasonal'][:,j:j+1],cl['threshold'][:,j:j+1])
            assert [(e['start_index'],e['end_index']) for e in ee]==list(zip(rr['index_start'],rr['index_end']))
            names=['Moderate','Strong','Severe','Extreme'];assert [e['category'] for e in ee]==[names.index(v)+1 for v in rr['category']]
            for attr,source in [('peak_anomaly_C','intensity_max'),('mean_anomaly_C','intensity_mean'),('cumulative_intensity_C_days','intensity_cumulative')]:
                np.testing.assert_allclose([e[attr] for e in ee],rr[source],atol=1e-9,rtol=1e-10)
            delta=float(np.max(abs(rc['thresh']-cl['threshold'][doy,j])));assert delta<1e-10
            rows.append(dict(region=region['id'],cell=int(j),events=len(ee),threshold_max_diff_C=delta,event_dates_categories_exact=True))
            print('author Original checked',region['id'],int(j),flush=True)
    dump(OUT/'original_reference_verification.json',dict(status='PASS',samples=rows,scope='12 fixed grid cells (first/middle/last in each box), all 2013-2021 dates; not all cells.',source_sha256=sha(OUT/'sources/marineHeatWaves.py')))

def final_check():
    cfg,ex,dates,packed,x,c=load();cl=np.load(OUT/'mhw_climatology.npz');ev=evrange(dates)
    assert sha(OUT/'original_packed.npy')==ex['packed_sha256'];assert sha(OUT/'coordinates.npz')==ex['coordinates_sha256']
    origver=json.loads((OUT/'original_reference_verification.json').read_text());assert origver['status']=='PASS'
    root=read_hex_root(ROOT/'keys/watermark_v1.key');key=manifest_key(root,'embed_001');k=derived_key(key,'RP1-daily-v1/year/2014');yy=(dates.astype('datetime64[Y]').astype(int)+1970)==2014
    start=int((dates[yy][0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'));checks=[]
    for p in cfg['points']:
        if p['method'] not in ['AK','QIM']:continue
        a=candidate(p['id'])[yy].T.copy()
        if p['method']=='AK':
            data=np.ascontiguousarray(np.rint(a/ex['scale_factor']),dtype=np.int16);ac=akcfg(p,c,start)
            native=AK().detect(data,k,ac);state=AK().prepare(data,k,ac);local=ak_score(data,state,p)
            assert native['score_z']==local['score'] and native['n']==local['samples']
        else:
            native=ScalarMethod('QIM').detect(a,k,p);e=evaluate(native,PAYLOAD);assert e['coded_BER']==0 and native['crc_pass']
        checks.append(dict(point=p['id'],native_detector_agrees=True))
    # Full date/category/intensity check on one marked series per region per method.
    all_dates=np.load(OUT/'dates.npy');all_x=np.load(OUT/'original_packed.npy').astype(float)*ex['scale_factor'];ref=reference_module()
    t=np.array([date.fromisoformat(str(d)).toordinal() for d in dates]);tc=np.array([date.fromisoformat(str(d)).toordinal() for d in all_dates]);author_rows=[]
    selected=['ak_xi8','qim_0.1','wgtd_10','tabular_3.0','b2_100'];names=['Moderate','Strong','Severe','Extreme']
    for pid in selected:
        a=candidate(pid);events=json.loads((OUT/'mhw'/pid/'events.json').read_text())
        for ri in range(4):
            ix=np.flatnonzero(c['region_id']==ri);j=int(ix[len(ix)//2])
            rr,_=ref.detect(t,a[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,all_x[:,j]])
            ee=[e for e in events if e['cell']==j]
            assert [(e['start_index'],e['end_index']) for e in ee]==list(zip(rr['index_start'],rr['index_end']))
            assert [e['category'] for e in ee]==[names.index(v)+1 for v in rr['category']]
            np.testing.assert_allclose([e['cumulative_intensity_C_days'] for e in ee],rr['intensity_cumulative'],atol=1e-9,rtol=1e-10)
            author_rows.append(dict(point=pid,cell=j,events=len(ee),matches_author=True))
        print('author marked checked',pid,flush=True)
    # Direct per-day 84-value sum, independent of cumulative-sum implementation.
    mmm=np.load(OUT/'dhw_climatology.npz')['mmm'];dhwchecks=[]
    eval_indices=np.flatnonzero(ev);sample_times=eval_indices[np.linspace(0,len(eval_indices)-1,12).astype(int)]
    for pid in ['Original']+[p['id'] for p in cfg['points']]:
        a=x if pid=='Original' else candidate(pid)
        saved=np.load(OUT/'original_dhw_arrays.npz' if pid=='Original' else OUT/'dhw'/pid/'arrays.npz')
        maximum=0.
        for ti in sample_times:
            hs=np.maximum(a[ti-83:ti+1]-mmm,0);direct=np.where(hs>=1,hs,0).sum(axis=0)/7
            delta=float(abs(direct-saved['dhw'][ti]).max());maximum=max(maximum,delta);assert delta<1e-9
            today=np.maximum(a[ti]-mmm,0);level=np.zeros(a.shape[1],int);level[(today>0)&(today<1)]=1
            for j in np.flatnonzero(today>=1):level[j]=2+sum(direct[j]>=z for z in [4,8,12,16,20])
            np.testing.assert_array_equal(level,saved['level'][ti])
            np.testing.assert_array_equal(saved['level'][ti-6:ti+1].max(axis=0),saved['level7'][ti])
        dhwchecks.append(dict(point=pid,max_DHW_diff_C_weeks=maximum,days=12,cells=a.shape[1]))
    # All saved summary counts independently aggregated from stored daily labels.
    mo=np.load(OUT/'original_mhw_arrays.npz');do=np.load(OUT/'original_dhw_arrays.npz');tropical=np.isin(c['region_id'],[2,3])
    ms={r['point']:r for r in json.loads((OUT/'mhw_comparison.json').read_text())['summary']};ds={r['point']:r for r in json.loads((OUT/'dhw_comparison.json').read_text())['summary']}
    for p in cfg['points']:
        pid=p['id'];mm=np.load(OUT/'mhw'/pid/'arrays.npz');dd=np.load(OUT/'dhw'/pid/'arrays.npz')
        assert int((mm['membership'][ev]!=mo['membership'][ev]).sum())==ms[pid]['label_changed_cell_days']
        assert int((dd['level'][ev][:,tropical]!=do['level'][ev][:,tropical]).sum())==ds[pid]['level_changed_cell_days']
    paths=[REG,Path(__file__),Path(m.__file__),OUT/'mhw_comparison.json',OUT/'dhw_comparison.json',OUT/'candidates.json',OUT/'detection.json']
    dump(OUT/'verification.json',dict(status='PASS',author_original_cells=12,author_marked=author_rows,native_detection=checks,direct_DHW=dhwchecks,
        raw_extraction_sha_unchanged=True,all_candidate_hashes_verified=True,all_summary_label_counts_recomputed=True,
        files={str(p.relative_to(ROOT)):sha(p) for p in paths},limitations='Numerical verification is not global method validation; author checks are fixed-cell samples, null testing uses one embedding key.'))
    print('FINAL VERIFICATION PASS',flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['original','final']);a=p.parse_args();(original_check if a.stage=='original' else final_check)()
