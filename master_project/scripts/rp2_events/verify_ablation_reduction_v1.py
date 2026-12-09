"""Verify saved files, science, detection arithmetic and restricted edit bounds."""
import importlib.util
from datetime import date
import numpy as np
import ablation_reduction_v1 as a


def relaxed_one_tick_bound(year, case, target):
    """Exact minimum count when scientific constraints are removed.

For the fixed bit map each coordinate belongs to one bit, its best -1/+1
gain is independent, and the score is additive. Sorting these gains per bit
gives a lower bound for EVERY scientific constraint strategy in this edit
space. This is not a bound for larger edits or different detectors/carriers.
"""
    selected = a.n.YEARS == year
    key = a.case_key(case, year)
    bits, aux = a.n.w.ScalarMethod('QIM').prepare(a.n.PACK[selected].size,key)._maps
    x = np.ascontiguousarray(a.n.PACK[selected].T).ravel().astype(np.int64)
    err = np.ascontiguousarray(a.n.ERR[selected].T).ravel()
    truth = a.n.w.frame(bytes.fromhex(case['payload_hex']))[1]
    signs = 2*truth.astype(float)-1
    q = a.CFG['strength_C']; d = 2*q*aux
    original_scores = a.n.w.lattice_scores(x*a.n.Q,q,d)
    candidates = []
    for direction in (-1,1):
        codes = x+direction
        gain = (a.n.w.lattice_scores(codes*a.n.Q,q,d)-original_scores)*signs[bits]
        gain[(err<=1)|(codes < -300)|(codes>4500)] = -np.inf
        candidates.append(gain)
    best = np.maximum(np.maximum(*candidates),0)
    counts=np.bincount(bits,minlength=240)
    original_sum=np.bincount(bits,weights=original_scores*signs[bits],minlength=240)
    needed=np.asarray(target)*counts+1e-10-original_sum
    bound=[];shortfalls=[]
    for bit in range(240):
        if needed[bit]<=0:
            bound.append(0);shortfalls.append(0.);continue
        prefix=np.cumsum(np.sort(best[bits==bit])[::-1])
        ix=int(np.searchsorted(prefix,needed[bit],side='left'))
        if ix==len(prefix):raise AssertionError('Relaxed problem infeasible')
        bound.append(ix+1)
        shortfalls.append(float(needed[bit]-(prefix[ix-1] if ix else 0)))
    return dict(year=year,case=case['id'],minimum_changes_without_scientific_constraints=sum(bound),
                minimum_changes_per_bit=bound,minimum_shortfall_with_one_fewer_edit=float(min(shortfalls)),
                scope='fixed QIM maps and targets; each coordinate changes at most once by -1/+1 tick; Original err/range retained; no larger edits/different detectors covered')


def run():
    a.initialize()
    records=a.b.rows(a.OUT/'results.csv')
    start=a.b.read(a.OUT/'start.json')
    for path,digest in start['input_and_source_hashes'].items():
        assert a.b.sha(a.r.ROOT/path)==digest,path
    for source in a.b.read(a.OUT/'generation.json')['sources']:
        assert a.b.sha(a.r.ROOT/source['path'])==source['sha256']
    src=a.b.REF/'sources/marineHeatWaves_numpy25_compat.py'
    spec=importlib.util.spec_from_file_location('author_ablation_v1',src)
    author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    full_dates=np.load(a.b.REF/'dates.npy');full_x=np.load(a.b.REF/'original_packed.npy').astype(float)*a.n.Q
    td=np.array([date.fromisoformat(str(d)).toordinal() for d in a.n.DATES])
    tc=np.array([date.fromisoformat(str(d)).toordinal() for d in full_dates])
    cases={c['id']:c for c in a.CASES};checks=[];bounds=[]
    for year in a.CFG['years']:
        selected=a.n.YEARS==year
        for case in a.CASES:
            target=a.b.read(a.OUT/'targets'/str(year)/f"{case['id']}.json")['full_QIM_signed_scores']
            bound=relaxed_one_tick_bound(year,case,target)
            peers=[r for r in records if int(r['year'])==year and r['case']==case['id'] and r['group']=='reduction']
            bound['methods_attaining_bound']=[r['method'] for r in peers if int(r['changed'])==bound['minimum_changes_without_scientific_constraints'] and r['matched_bit_margin']=='True']
            bounds.append(bound)
    a.b.dump(a.OUT/'restricted_lower_bounds.json',bounds)
    for row in records:
        year=int(row['year']);selected=a.n.YEARS==year;case=cases[row['case']]
        path=a.r.ROOT/row['host_path'];assert a.b.sha(path)==row['host_sha256']
        z=a.n.PACK.copy();z[selected]=a.n.read_packed(path)
        delta=z.astype(np.int64)-a.n.PACK.astype(np.int64);changed=delta!=0
        assert int(changed.sum())==int(row['changed'])
        assert np.all(abs(delta[changed])==1)
        assert np.all(abs(delta[changed])<a.n.ERR[changed])
        key=a.case_key(case,year)
        dec=a.r.decode(z[selected],key,a.n.Q,a.CFG['strength_C'],a.FLOOR)
        assert dec==a.b.read(path.parent/'detection.json')
        metrics,_=a.r.scientific(z,a.REFERENCE,a.CL,a.DC,a.n.DATES,a.TROP,a.n.Q)
        for k,value in metrics.items():
            assert str(value)==row[k],(year,case,k,value,row[k])
        check=dict(year=year,case=case['id'],group=row['group'],method=row['method'],hash_and_count_replay=True)
        if row['group']=='reduction' and row['method']!='integer_no_task':
            y=z.astype(float)*a.n.Q
            _,_,events=a.r.science.mhw_events(a.n.DATES,y,a.CL['seasonal'],a.CL['threshold'])
            for region in range(4):
                ids=np.flatnonzero(a.n.C['region_id']==region);j=int(ids[len(ids)//2])
                ref,_=author.detect(td,y[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,full_x[:,j]])
                assert [(e['start_index'],e['end_index']) for e in events if e['cell']==j]==list(zip(ref['index_start'],ref['index_end']))
            _,values,levels,levels7=a.r.science.dhw_metrics(y,a.DC['mmm'])
            first,last=np.flatnonzero(selected)[[0,-1]]
            for t in np.unique(np.linspace(first,last+83,48).astype(int)):
                hot=np.maximum(y[t-83:t+1]-a.DC['mmm'],0)
                direct=np.where(hot>=1,hot,0).sum(axis=0)/7
                assert float(abs(direct-values[t]).max())<1e-9
                level=np.zeros(y.shape[1],int);today=hot[-1]
                level[(today>0)&(today<1)]=1
                level[today>=1]=2+(direct[today>=1,None]>=np.array([4,8,12,16,20])).sum(axis=1)
                np.testing.assert_array_equal(level,levels[t])
                np.testing.assert_array_equal(levels[t-6:t+1].max(axis=0),levels7[t])
            check.update(author_MHW_series=4,direct_DHW_windows=48)
        checks.append(check)
        print('verified',year,case['id'],row['group'],row['method'],flush=True)
    # Cross-check sparse-delta null scoring against full-file scoring, never truth.
    a.init_nulls();max_error=0.
    for family in [0,149,299]:
        sparse=a.null_family(family)
        root_key=a.hmac.new(a.n.ROOTKEY,a.CFG['wrong_key_domain'].format(index=family).encode(),a.hashlib.sha256).digest()
        for year in a.CFG['years']:
            key=a.n.hostkey(root_key,{'method':'QIM'},year)
            selected=a.n.YEARS==year
            maps=a.n.w.ScalarMethod('QIM').prepare(a.n.PACK[selected].size,key)._maps
            for row in records:
                if int(row['year'])!=year:continue
                z=a.n.read_packed(a.r.ROOT/row['host_path'])
                dec=a.r.decode(z,key,a.n.Q,a.CFG['strength_C'],a.FLOOR,maps)
                own=next(s for s in sparse if s['year']==year and s['group']==row['group'] and s['case']==row['case'] and s['method']==row['method'])
                max_error=max(max_error,abs(own['score']-dec['score']))
                assert own['accept']==dec['accept'] and own['crc_pass']==dec['crc_pass']
    assert max_error<1e-12
    a.b.dump(a.OUT/'verification.json',dict(status='PASS',saved_hosts=len(records),checks=checks,
        source_hashes_unchanged=True,scientific_counts_replayed=True,restricted_bound_checked=True,
        sparse_null_full_file_max_score_error=max_error,sparse_null_full_file_families=[0,149,299],
        verifier_sha256=a.b.sha(__file__),author_code_sha256=a.b.sha(src)))


if __name__=='__main__':run()
