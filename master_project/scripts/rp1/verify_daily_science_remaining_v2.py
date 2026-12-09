"""Independent author-event and direct-window verification of daily v2 outputs."""
import importlib.util
from datetime import date
import numpy as np
import science_daily_remaining_v2 as s
m=s.m;wm=s.wm;OUT=s.OUT;REF=s.REF

def run():
    cfg,ex,dates,_,x,c=s.load();ev=s.evrange(dates);cl=np.load(REF/'mhw_climatology.npz');mmm=np.load(REF/'dhw_climatology.npz')['mmm']
    source=REF/'sources/marineHeatWaves_numpy25_compat.py';spec=importlib.util.spec_from_file_location('author_mhw',source);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    all_dates=np.load(REF/'dates.npy');all_x=np.load(REF/'original_packed.npy').astype(float)*ex['scale_factor'];tt=np.array([date.fromisoformat(str(d)).toordinal() for d in dates]);tc=np.array([date.fromisoformat(str(d)).toordinal() for d in all_dates])
    mo=np.load(REF/'original_mhw_arrays.npz');do=np.load(REF/'original_dhw_arrays.npz');tropical=np.isin(c['region_id'],[i for i,r in enumerate(cfg['regions']) if r['dhw']]);names=['Moderate','Strong','Severe','Extreme']
    ms={r['point']:r for r in wm.read(OUT/'mhw_comparison.json')['summary']};ds={r['point']:r for r in wm.read(OUT/'dhw_comparison.json')['summary']};author=[];checks=[]
    eval_indices=np.flatnonzero(ev);sample_times=eval_indices[np.linspace(0,len(eval_indices)-1,12).astype(int)]
    for p in wm.points():
        pid=p['id'];a=wm.candidate(pid);events=wm.read(OUT/'mhw'/pid/'events.json');mm=np.load(OUT/'mhw'/pid/'arrays.npz');dd=np.load(OUT/'dhw'/pid/'arrays.npz')
        for ri in range(4):
            ids=np.flatnonzero(c['region_id']==ri);j=int(ids[len(ids)//2]);rr,_=ref.detect(tt,a[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,all_x[:,j]])
            ee=[e for e in events if e['cell']==j];assert [(e['start_index'],e['end_index']) for e in ee]==list(zip(rr['index_start'],rr['index_end']))
            assert [e['category'] for e in ee]==[names.index(v)+1 for v in rr['category']]
            np.testing.assert_allclose([e['cumulative_intensity_C_days'] for e in ee],rr['intensity_cumulative'],atol=1e-9,rtol=1e-10)
            author.append(dict(point=pid,region=ri,cell=j,events=len(ee),author_event_intervals_and_categories_match=True))
        maximum=0.
        for t in sample_times:
            hs=np.maximum(a[t-83:t+1]-mmm,0);direct=np.where(hs>=1,hs,0).sum(axis=0)/7;maximum=max(maximum,float(abs(direct-dd['dhw'][t]).max()));assert maximum<1e-9
            today=np.maximum(a[t]-mmm,0);level=np.zeros(a.shape[1],int);level[(today>0)&(today<1)]=1
            for j in np.flatnonzero(today>=1):level[j]=2+sum(direct[j]>=z for z in [4,8,12,16,20])
            np.testing.assert_array_equal(level,dd['level'][t]);np.testing.assert_array_equal(dd['level'][t-6:t+1].max(axis=0),dd['level7'][t])
        assert int((mm['membership'][ev]!=mo['membership'][ev]).sum())==ms[pid]['label_changed_cell_days']
        assert int((dd['level'][ev][:,tropical]!=do['level'][ev][:,tropical]).sum())==ds[pid]['level_changed_cell_days']
        checks.append(dict(point=pid,all_label_counts_match=True,direct84_day_DHW_max_error=maximum,days=12,cells=a.shape[1]));print(pid,'PASS',flush=True)
    generation=wm.read(OUT/'generation.json');assert generation['config_sha256']==wm.sha(wm.REG)
    sci=wm.read(OUT/'science.json');assert all(wm.sha(REF/n)==h for n,h in sci['reference_hashes'].items())
    wm.dump(OUT/'science_verification.json',dict(status='PASS',points=len(checks),checks=checks,author_event_series=author,author_source_sha256=wm.sha(source),all_candidate_hashes_match=True,candidate_files=len(wm.read(OUT/'candidates.json')),original_references_unchanged=True,verifier_sha256=wm.sha(__file__),scope='Author MHW comparison at fixed middle cell of each box per point; direct84day DHW sum on12fixed dates andall932cells; complete label aggregation.'))
if __name__=='__main__':run()
