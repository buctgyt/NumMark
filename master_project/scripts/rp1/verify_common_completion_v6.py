"""Independent scientific checks plus all-point completion/coverage verification."""
import common_evaluation_v6 as a
import evaluate_science_complete_v6 as science
import numpy as np
from datetime import date
import argparse
OUT=a.OUT/'science'

def synthetic():
    t=np.arange(120)/12;v=4+.02*t
    z=science.hac_trend(v,t);assert abs(z['slope_C_per_decade']-.2)<1e-12
    assert science.compare(v,v)['rms']==0
    assert abs(science.annual(4+.02*t+2*np.sin(2*np.pi*t)+1.5*np.cos(2*np.pi*t),t)-2.5)<1e-12
    lat=np.arange(89.5,-90,-1);ids=np.arange(64800);const=np.ones((2,64800))*12
    assert np.max(abs(science.gradients(const,ids,lat)))==0
    grid=np.broadcast_to(np.arange(360)[None,:]*.02,(180,360)).copy();g=science.gradients(grid.reshape(1,-1),ids,lat)
    expected=.02/(111.195*np.cos(np.deg2rad(lat)))*100
    np.testing.assert_allclose(g[0,30:150,5:350],np.broadcast_to(expected[30:150,None],(120,345)),atol=1e-12,rtol=0)
    np.testing.assert_allclose(science.smooth5(np.arange(20.)),np.arange(2.,18.))
    a.dump(a.OUT/'synthetic_verification.json',dict(status='PASS',linear_trend_exact=True,annual_amplitude_exact=True,constant_field_gradient_zero=True,physical_gradient_units_checked=True,TNI_five_month_centering_checked=True))
    print('Synthetic checks PASS',flush=True)

def verify():
    a.check_config();synthetic();done=a.read(OUT/'completion.json');assert done['points']==79
    for n,h in done['outputs'].items():assert a.c.b.sha(OUT/n)==h,n
    x,weeks,dates,coords,w,idx,sels,ds=a.load();points=a.catalog();T=np.arange(1253,1617);truth=x[T];ref=a.read(a.c.prior.OUT/'Original_reference.json');r0=a.read(OUT/'Original_reference.json');maps=np.load(OUT/'Original_maps.npz');support_ids=maps['front_ocean_flat_ids'];threshold=r0['front_threshold_C_per_100km'];selected={}
    for p in points:selected.setdefault(p['method'],p)
    pdo=dict(np.load(a.ROOT/'results/rp1_science_extensions_v5/Original_models_and_indices.npz'));months=np.array([s[:7] for s in dates]);um=np.unique(months);groups=[np.flatnonzero(months==m) for m in um];cal=np.array([int(v[5:])-1 for v in um]);train=(um>='1990-01')&(um<'2010-01');tv=(um>='1990-01')&(um<='2020-11');mt=np.arange(len(um))/12;design=np.column_stack([np.ones(tv.sum()),mt[tv]])
    latgrid=np.asarray(ds[1253]['lat']);checks=[]
    for p in selected.values():
        pid=p['point_id'];y=a.c.load_candidate(p,ds);delta=y-truth;saved=np.load(OUT/f'{pid}_maps_indices.npz');record=a.read(OUT/f'{pid}.json')
        # Recompute regional averages directly from the same candidate SST.
        for j,r in enumerate(a.c.prior.REGIONS):
            sel=sels[r['id']];ww=(w*sel)/(w*sel).sum();direct=delta@ww
            np.testing.assert_allclose(direct,saved['regional_weekly_delta'][T,j],atol=1e-12,rtol=0)
        # 3x3 mean by explicit nine neighbours (no uniform_filter in this check).
        samples=[0,100,363];z=science.grid(y[samples],idx);sm=sum(np.roll(np.roll(z,dy,1),dx,2) for dy in [-1,0,1] for dx in [-1,0,1])/9
        gx=(np.roll(sm,-1,2)-np.roll(sm,1,2))/(2*111.195*np.cos(np.deg2rad(latgrid))[None,:,None]);gy=(np.roll(sm,-1,1)-np.roll(sm,1,1))/(2*111.195);grad=np.sqrt(gx*gx+gy*gy).reshape(3,-1)[:,support_ids]*100
        unpack=np.unpackbits(saved['front_labels_packed'],axis=1)[:,:len(support_ids)].astype(bool);np.testing.assert_array_equal(grad>threshold,unpack[samples])
        np.testing.assert_array_equal(unpack.mean(0),saved['front_frequency'])
        # Worst 5x5 RMS from raw candidate-original values and recorded location.
        loc=record['local'];ti=list(dates[T]).index(loc['worst_date']);ilat=int(np.flatnonzero(latgrid==loc['worst_lat'])[0]);ilon=int(np.flatnonzero(ds[1253]['lon']==loc['worst_lon'])[0]);field=science.grid(delta[[ti]],idx)[0];patch=field[np.ix_(np.arange(ilat-2,ilat+3),(np.arange(ilon-2,ilon+3)%360))]
        assert abs(np.sqrt(np.mean(patch**2))-loc['worst_5x5_RMS_C'])<1e-11
        # Direct monthly delta projection, without the runner's weekly projection route.
        full=np.zeros_like(x);full[T]=delta;md=science.mean_months(full,groups);directpdo=md@pdo['pdo_projection']-float(pdo['pdo_global_factor'])*(md@w)/w.sum()
        np.testing.assert_allclose(saved['PDO']-pdo['pdo'][:len(um)],directpdo,atol=2e-12,rtol=0)
        # Long-record slope sensitivity using a separate least-squares solver.
        cells=np.linspace(0,len(idx)-1,31,dtype=int);slopes=np.linalg.lstsq(design,md[tv][:,cells],rcond=None)[0][1]*10
        np.testing.assert_allclose(slopes,saved['trend_delta_C_per_decade'][cells],atol=1e-12,rtol=0)
        # TNI independently recomputed from direct Original monthly regional means.
        regional=np.column_stack([x@((w*sels[k])/(w*sels[k]).sum()) for k in ['nino12','nino4']]);om=science.mean_months(regional,groups);cl=np.stack([om[train&(cal==j)].mean(0) for j in range(12)]);oa=om-cl[cal];std=oa[train].std(0)
        raw=oa[:,0]/std[0]-oa[:,1]/std[1];smooth=np.lib.stride_tricks.sliding_window_view(raw,5).mean(1);mid=um[2:-2];scale=smooth[(mid>='1990-03')&(mid<='2009-11')].std();dc=science.mean_months(saved['regional_weekly_delta'][:,[1,2]],groups);raw2=(oa[:,0]+dc[:,0])/std[0]-(oa[:,1]+dc[:,1])/std[1];ct=np.lib.stride_tricks.sliding_window_view(raw2,5).mean(1)/scale
        np.testing.assert_allclose(ct,saved['TNI'],atol=1e-10,rtol=0)
        checks.append(dict(point=pid,method=p['method'],regional_SST_recomputed=True,front_explicit_neighbour_check=True,local_patch_recomputed=True,PDO_monthly_recomputed=True,trend_lstsq_recomputed=True,TNI_direct_recomputed=True));print(pid,'independent science PASS',flush=True)
    # All 79 reports: coverage, exact count accounting, saved masks, finite summaries.
    for p in points:
        pid=p['point_id'];r=a.read(OUT/f'{pid}.json');z=np.load(OUT/f'{pid}_maps_indices.npz');assert len(r['indices'])==8 and len(r['seasons'])==7 and all(q['n_complete_seasons']==27 for q in r['seasons'])
        f=next(q for q in r['front'] if q['region']=='global');labels=np.unpackbits(z['front_labels_packed'],axis=1)[:,:len(support_ids)];assert f['label_changes']==f['false_front_cell_weeks']+f['missed_front_cell_weeks'];np.testing.assert_array_equal(labels.mean(0),z['front_frequency'])
        assert np.isfinite(z['monthly_indices']).all() and np.isfinite(z['TNI']).all() and np.isfinite(z['PDO']).all()
    a.dump(OUT/'independent_verification.json',dict(status='PASS',points=79,methods=13,independent_direct_checks=checks,all79_seasons_and_front_counts_checked=True,synthetic='PASS',source_hashes_match=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['synthetic','verify']);args=p.parse_args();synthetic() if args.mode=='synthetic' else verify()
