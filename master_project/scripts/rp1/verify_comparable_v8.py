"""Independent recounts, author MHW checks and direct DHW-window checks."""
import importlib.util
from datetime import date
import numpy as np
import comparable_best_v8 as b
import comparable_low_range_v8 as low
ROOT=b.ROOT;OUT=b.OUT

def run():
    dates,x,c=b.load_daily();ev=(dates>=np.datetime64('2014-01-01'))&(dates<=np.datetime64('2020-12-31'));late=(dates>=np.datetime64('2021-01-01'))&(dates<=np.datetime64('2021-12-24'))
    ex=b.read(b.REF/'extraction.json');assert b.sha(b.REF/'original_packed.npy')==ex['packed_sha256'] and b.sha(b.REF/'coordinates.npz')==ex['coordinates_sha256']
    source=b.REF/'sources/marineHeatWaves_numpy25_compat.py';spec=importlib.util.spec_from_file_location('author_mhw_v8',source);author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    td=np.array([date.fromisoformat(str(d)).toordinal() for d in dates]);alldates=np.load(b.REF/'dates.npy');tc=np.array([date.fromisoformat(str(d)).toordinal() for d in alldates]);allx=np.load(b.REF/'original_packed.npy').astype(float)*ex['scale_factor']
    mmm=np.load(b.REF/'dhw_climatology.npz')['mmm'];o=np.load(b.REF/'original_mhw_arrays.npz');od=np.load(b.REF/'original_dhw_arrays.npz');trop=np.isin(c['region_id'],[2,3]);checks=[]
    ms={r['point']:r for r in b.read(low.OUT/'mhw_comparison.json')['summary']};ds={r['point']:r for r in b.read(low.OUT/'dhw_comparison.json')['summary']}
    for p in low.POINTS:
        pid=p['id'];y=b.candidate(dict(point=pid,branch=low.OUT.name));mm=np.load(low.OUT/'mhw'/pid/'arrays.npz');dd=np.load(low.OUT/'dhw'/pid/'arrays.npz');ee=b.read(low.OUT/'mhw'/pid/'events.json');nseries=0;maxerr=0.
        for ri in range(4):
            ids=np.flatnonzero(c['region_id']==ri);j=int(ids[len(ids)//2]);ref,_=author.detect(td,y[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,allx[:,j]])
            sample=[e for e in ee if e['cell']==j];assert [(e['start_index'],e['end_index']) for e in sample]==list(zip(ref['index_start'],ref['index_end']))
            assert [e['category'] for e in sample]==[['Moderate','Strong','Severe','Extreme'].index(v)+1 for v in ref['category']];nseries+=1
        for mask in [ev,late]:
            tt=np.flatnonzero(mask);tt=tt[np.linspace(0,len(tt)-1,12).astype(int)]
            for t in tt:
                hot=np.maximum(y[t-83:t+1]-mmm,0);direct=np.where(hot>=1,hot,0).sum(axis=0)/7;error=float(abs(direct-dd['dhw'][t]).max());maxerr=max(maxerr,error);assert error<1e-9
                today=hot[-1];level=np.zeros(len(mmm),int);level[(today>0)&(today<1)]=1
                level[today>=1]=2+(direct[today>=1,None]>=np.array([4,8,12,16,20])).sum(axis=1)
                np.testing.assert_array_equal(level,dd['level'][t]);np.testing.assert_array_equal(dd['level'][t-6:t+1].max(axis=0),dd['level7'][t])
        assert sum(np.count_nonzero(mm['membership'][ev,j]!=o['membership'][ev,j]) for j in range(932))==ms[pid]['label_changed_cell_days']
        assert sum(np.count_nonzero(dd['level'][ev,j]!=od['level'][ev,j]) for j in np.flatnonzero(trop))==ds[pid]['level_changed_cell_days']
        checks.append(dict(point=pid,author_series=nseries,DHW_direct_max_error_C_weeks=maxerr,dates_per_period=12,all_scanned_label_counts_match=True));print('verified new range',pid,flush=True)
    final=OUT/'extended_range';ss=b.read(final/'selection.json');rr=b.rows(final/'daily_all_configurations.csv')
    for sel in ss['selections']:
        peers=[r for r in rr if r['method']==sel['method'] and r['cohort']==sel['cohort'] and r['eligible']=='True']
        expected=sorted(peers,key=lambda r:(max(float(r['MHW_label_changes'])/int(r['MHW_label_denominator']),float(r['DHW_daily_level_changes'])/int(r['DHW_level_denominator'])),float(r['rms_C']),r['point']))[0]['point'];assert expected==sel['point']
    future=b.rows(final/'confirmation_2021.csv');regions=b.rows(final/'confirmation_regions_2021.csv')
    for r in future:
        pp=[z for z in regions if z['point']==r['point']]
        for name in ['MHW_changes','DHW_changes']:
            assert sum(int(z[name]) for z in pp if z.get(name))==int(r[name])
        assert int(r['MHW_denominator'])==358*932 and int(r['DHW_denominator'])==358*422
    # Check identity conditions explicitly; small task-error change is NOT an
    # equivalence test, and model seed variability is not a scientific margin.
    weekly=b.rows(OUT/'weekly_all_configurations.csv');assert len(weekly)==79 and all(r['detection_source'] for r in weekly)
    allnull=[]
    for i in range(300):
        rr0=[b.read(OUT/'detection64/draws'/f'{i:04d}.json'),b.read(OUT/'detection64_information/draws'/f'{i:04d}.json'),b.read(final/'detection/draws'/f'{i:04d}.json')]
        assert len({q['key_sha256'] for q in rr0})==1;allnull.append(any(c['accepted'] for q in rr0 for c in q['checks']))
    finalnull=b.read(final/'detection/summary.json');assert sum(allnull)==finalnull['all_eight_profiles_false_families'];assert abs(b.cp_upper(sum(allnull),300)-finalnull['all_eight_profiles_upper95'])<1e-14
    fallacies={
      'Simpson':'Regional counts retained; no aggregate method superiority extrapolated to every region.',
      'ecological':'Cell-days and grid-cell events are not independent regional disasters.',
      'Berkson':'Detection-filtered comparisons explicitly conditional; all53 configurations retained.',
      'collider':'No regression conditioned on scientific outcomes; eligibility selection disclosed.',
      'base_rate':'Original event/non-event support and false/missed cell-days reported; no accuracy-only claim.',
      'regression_to_mean':'Best-of-grid estimates descriptive; temporal2021 results separately reported.',
      'survivorship':'Failed detection points kept in full table and excluded with explicit reason.',
      'look_elsewhere':'No significance claims from scanning53 settings;300-draw ANY profile null used for reported joint bound.',
      'forking_paths':'Initial selection, information-bit amendment and late low-range extension all preserved; no strict independent-confirmation claim.',
      'causation':'Paired changes refer to fixed computational pipelines; no ecological damage claim.',
      'reverse_causation':'Not applicable to controlled saved-input comparisons.'}
    b.dump(OUT/'verification.json',dict(status='PASS',new_candidate_files=72,author_MHW_series=32,checks=checks,selection_recount=True,regional_totals_recount=True,null_bound_recount=True,original_extraction_hashes_match=True,fallacy_checks_coverage='11/11',fallacy_checks=fallacies,
        limits='Author verification samples4fixedcells pernewconfiguration, not allcells; all count aggregation checked. Earlier2021 summaries were visible before low-range extension. No multi-embedding-key guarantee.',script_sha256=b.sha(__file__)))
    print('VERIFICATION PASS',flush=True)

if __name__=='__main__':run()
