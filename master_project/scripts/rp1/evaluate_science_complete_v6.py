"""Common continuous science and explicit gradient-front adaptation for 79 candidates."""
import common_evaluation_v6 as a
import numpy as np
from scipy.ndimage import uniform_filter
from datetime import date
import science_extensions_v5 as temporal
OUT=a.OUT/'science'

def compare(o,z):
    d=np.asarray(z)-o
    return dict(n=int(d.size),mae=float(abs(d).mean()),rms=float(np.sqrt(np.mean(d*d))),bias=float(d.mean()),max_abs=float(abs(d).max()),correlation=float(np.corrcoef(np.ravel(o),np.ravel(z))[0,1]) if np.std(o)>0 and np.std(z)>0 else None,verdict='证据不足：未设用途容差')
def mean_months(v,groups):return np.stack([v[g].mean(axis=0) for g in groups])
def box(lat,lon,la,lo):return (lat>=la[0])&(lat<=la[1])&(((lon>=lo[0])&(lon<=lo[1])) if lo[0]<lo[1] else ((lon>=lo[0])|(lon<=lo[1])))
def smooth5(v):return np.convolve(v,np.ones(5)/5,mode='valid')
def annual(v,t):
    design=np.column_stack([np.ones(len(t)),t-t.mean(),np.sin(2*np.pi*t),np.cos(2*np.pi*t)])
    coef=np.linalg.lstsq(design,v,rcond=None)[0];return float(np.hypot(coef[2],coef[3]))
def hac_trend(v,t,lag=12):
    """OLS with intercept; Bartlett Newey-West SE, descriptive normal CI."""
    q=t-t.mean();weights=q/(q@q);slope=float(weights@v);res=v-v.mean()-slope*q;u=weights*res
    var=u@u
    for k in range(1,min(lag+1,len(v))):var+=2*(1-k/(lag+1))*(u[k:]@u[:-k])
    se=np.sqrt(max(0,var));return dict(slope_C_per_decade=slope*10,HAC12_se_C_per_decade=float(se*10),approx_95_low=float((slope-1.96*se)*10),approx_95_high=float((slope+1.96*se)*10))

def grid(v,idx):
    z=np.zeros((len(v),180*360));z[:,idx]=v;return z.reshape(-1,180,360)
def gradients(v,idx,latgrid):
    z=grid(v,idx);z=uniform_filter(z,size=(1,3,3),mode=('nearest','nearest','wrap'))
    gx=(np.roll(z,-1,2)-np.roll(z,1,2))/(2*111.195*np.cos(np.deg2rad(latgrid))[None,:,None]);gy=(np.roll(z,-1,1)-np.roll(z,1,1))/(2*111.195)
    return np.hypot(gx,gy)*100

def run():
    a.check_config();OUT.mkdir(parents=True,exist_ok=True);x,weeks,dates,coords,w,idx,selections,ds=a.load();points=a.catalog();T=np.arange(1253,1617);truth=x[T]
    lat,lon=coords.T;latgrid=ds[1253]['lat'];ref=a.read(a.c.prior.OUT/'Original_reference.json');reg=a.read(a.c.prior.REGISTRY)
    for item in ref['regions'].values():
        for key in ['series','anomaly']:item[key]=item[key][:len(dates)]
    rr=list(a.c.prior.REGIONS);names=[r['id'] for r in rr]
    masks={k:selections[k] for k in names};masks.update(global_mean=np.ones(len(idx),bool),atl3=box(lat,lon,[-3,3],[340,360]),mgi_north=box(lat,lon,[5,20],[300,330]),mgi_south=box(lat,lon,[-20,0],[330,10]),MDR=box(lat,lon,[9,21],[270,342]),trop30=abs(lat)<=30)
    W=np.column_stack([w*v/(w*v).sum() for v in masks.values()]);mn=list(masks);means=x@W
    months=np.array([v[:7] for v in dates]);um=np.unique(months);groups=[np.flatnonzero(months==m) for m in um];calendar=np.array([int(m[5:])-1 for m in um]);train=(um>='1990-01')&(um<'2010-01');valid=(um>='2014-02')&(um<='2020-11');trend_valid=(um>='1990-01')&(um<='2020-11')
    om=mean_months(means,groups);clim=np.stack([om[train&(calendar==j)].mean(axis=0) for j in range(12)]);oa=om-clim[calendar];month_time=np.arange(len(um))/12
    TNI12=mn.index('nino12');TNI4=mn.index('nino4');sd12=oa[train,TNI12].std();sd4=oa[train,TNI4].std();unscaled=smooth5(oa[:,TNI12]/sd12-oa[:,TNI4]/sd4);mid=um[2:-2];tni_train=(mid>='1990-03')&(mid<='2009-11');tni_sd=unscaled[tni_train].std();otni=unscaled/tni_sd;tni_valid=(mid>='2014-04')&(mid<='2020-09')
    assert tni_valid.sum()==78 and valid.sum()==82
    pdo=dict(np.load(a.ROOT/'results/rp1_science_extensions_v5/Original_models_and_indices.npz'));assert np.array_equal(pdo['months'][:len(um)],um);pdo['pdo']=pdo['pdo'][:len(um)]
    slope_t=month_time[trend_valid];q=slope_t-slope_t.mean();slope_w=q/(q@q)*10
    # Grid-scale trend change needs no repeated fitting: common climate cancels in delta.
    monthly_x=mean_months(x,groups);monthly_clim=np.stack([monthly_x[train&(calendar==j)].mean(axis=0) for j in range(12)]);original_trend=slope_w@(monthly_x-monthly_clim[calendar])[trend_valid]
    # Fixed full-ocean 5x5 support; poles excluded for meaningful physical dx.
    ocean=np.zeros((180,360),bool);ocean.ravel()[idx]=True
    support=np.ones_like(ocean)
    for dy in range(-2,3):
        for dx in range(-2,3):support &=np.roll(np.roll(ocean,dy,0),dx,1)
    support[:2]=False;support[-2:]=False;support &=abs(latgrid[:,None])<=65
    support_ids=np.flatnonzero(support.ravel());weights_grid=np.cos(np.deg2rad(np.repeat(latgrid[:,None],360,axis=1)))[support]
    # Threshold uses only pre-evaluation Original snapshots, every fourth training week.
    training_idx=a.task.TR[::4];gtrain=gradients(x[training_idx],idx,latgrid)[:,support];threshold=float(np.quantile(gtrain,.9));og=gradients(truth,idx,latgrid)[:,support];ol=og>threshold
    regional_front={k:selections[k][np.searchsorted(idx,support_ids)] for k in selections};assert np.all(idx[np.searchsorted(idx,support_ids)]==support_ids)
    original_frequency=ol.mean(axis=0)
    a.dump(OUT/'Original_reference.json',dict(front_threshold_C_per_100km=threshold,front_support_cells=len(support_ids),training_snapshots=len(training_idx),months=list(um[valid]),TNI_months=list(mid[tni_valid]),trend_months=[str(um[trend_valid][0]),str(um[trend_valid][-1])],trend_month_count=int(trend_valid.sum()),front_original_cell_weeks=int(ol.sum()),trend_scope='1990-2020 monthly sequence; watermark only in 2014-2020 segment. Not fully watermarked 31-year record.'))
    np.savez_compressed(OUT/'Original_maps.npz',front_ocean_flat_ids=support_ids,front_frequency=original_frequency,original_trend_C_per_decade=original_trend,ocean_flat_ids=idx)
    allrows=[];localrows=[];frontrows=[];trendrows=[];regionalrows=[];seasonrows=[];temporalrows=[]
    def indices(anom):
        V={n:anom[:,i] for i,n in enumerate(mn)}
        return {'ATL3':V['atl3'],'relative_ATL3':V['atl3']-V['global_mean'],'MGI':V['mgi_north']-V['mgi_south'],'MDR':V['MDR'],'relative_MDR':V['MDR']-V['trop30']}
    oi=indices(oa);odmi=np.array(ref['regions']['wtio']['anomaly'])-np.array(ref['regions']['setio']['anomaly'])
    tt=np.array([(date.fromisoformat(d)-date(1990,1,1)).days/365.2425 for d in dates[T]])
    for p in points:
        pid=p['point_id'];record=OUT/f'{pid}.json'
        if record.exists():z=a.read(record);assert z['config_sha256']==a.c.b.sha(a.REG)
        else:
            y=a.c.load_candidate(p,ds);delta=y-truth;full_delta=np.zeros_like(x);full_delta[T]=delta;dm=full_delta@W;ca=oa+mean_months(dm,groups);ci=indices(ca);meta=dict(point=pid,method=p['method']);rows=[];regions=[];seasons=[];temps=[];trends=[];fronts=[]
            # Original-reference identity is checked by the same operators in independent verification.
            for name in oi:rows.append(dict(**meta,metric=name,unit='C',**compare(oi[name][valid],ci[name][valid])))
            ctni=smooth5(ca[:,TNI12]/sd12-ca[:,TNI4]/sd4)/tni_sd;rows.append(dict(**meta,metric='TNI_adapted',unit='reference_sd',**compare(otni[tni_valid],ctni[tni_valid])))
            proj=full_delta@pdo['pdo_projection']-float(pdo['pdo_global_factor'])*(full_delta@w)/w.sum();cpdo=pdo['pdo']+mean_months(proj,groups);rows.append(dict(**meta,metric='PDO_fixed_projection',unit='training_PC_sd',**compare(pdo['pdo'][valid],cpdo[valid])))
            # Regional and complete-season statistics use the prior fixed reference and all 27 seasons.
            for j,r in enumerate(rr):
                old=ref['regions'][r['id']];series=np.array(old['series'])+dm[:,j];calc=a.c.prior.region_metrics(old,series,[date.fromisoformat(v) for v in dates],weeks+1,reg,r)
                regions.append(dict(**meta,region=r['id'],unit='C',**compare(np.array(old['anomaly'])[T],np.array(old['anomaly'])[T]+dm[T,j])))
                seasons.append(dict(**meta,region=r['id'],n_complete_seasons=calc['seasonal']['complete_season_count'],MAE_C=calc['seasonal']['seasonal_anomaly_mae'],bias_C=calc['seasonal']['seasonal_anomaly_bias'],max_abs_C=calc['seasonal']['max_abs_season_error_C'],legacy_study_status=calc['statuses']['seasonal']))
                ov=np.array(old['anomaly'])[T];cv=ov+dm[T,j]
                for metric,ovalue in temporal.temporal_diagnostics(ov).items():
                    cvalue=temporal.temporal_diagnostics(cv)[metric];temps.append(dict(**meta,region=r['id'],metric=metric,original=ovalue,candidate=cvalue,difference=None if ovalue is None or cvalue is None else cvalue-ovalue))
                aa=annual(np.array(old['series'])[T],tt);cc=annual(series[T],tt);temps.append(dict(**meta,region=r['id'],metric='annual_harmonic_amplitude_C',original=aa,candidate=cc,difference=cc-aa))
            cdmi=odmi+dm[:,mn.index('wtio')]-dm[:,mn.index('setio')];rows.append(dict(**meta,metric='DMI_weekly',unit='C',**compare(odmi[T],cdmi[T])))
            for j,name in enumerate(mn):
                o=hac_trend(oa[trend_valid,j],slope_t);cc=hac_trend(ca[trend_valid,j],slope_t);trends.append(dict(**meta,region=name,scenario='long_history_last7years_watermarked',original_slope_C_per_decade=o['slope_C_per_decade'],candidate_slope_C_per_decade=cc['slope_C_per_decade'],slope_change_C_per_decade=cc['slope_C_per_decade']-o['slope_C_per_decade'],original_HAC95_low=o['approx_95_low'],original_HAC95_high=o['approx_95_high'],candidate_HAC95_low=cc['approx_95_low'],candidate_HAC95_high=cc['approx_95_high'],verdict='证据不足：未设趋势用途容差'))
            trend_delta=slope_w@mean_months(full_delta,groups)[trend_valid]
            dg=gradients(y,idx,latgrid)[:,support];labels=dg>threshold
            for name,sel in regional_front.items():
                if not sel.any():continue
                o=ol[:,sel];zlabels=labels[:,sel];inter=int(np.sum(o&zlabels));union=int(np.sum(o|zlabels));ww=weights_grid[sel]/weights_grid[sel].sum()
                fronts.append(dict(**meta,region=name,cells=int(sel.sum()),samples=int(o.size),original_front_cell_weeks=int(o.sum()),label_changes=int(np.sum(o!=zlabels)),false_front_cell_weeks=int(np.sum(~o&zlabels)),missed_front_cell_weeks=int(np.sum(o&~zlabels)),Jaccard=inter/union if union else 1.,frequency_MAE=float(np.mean(abs(zlabels.mean(0)-o.mean(0)))),mean_area_fraction_change=float(np.mean((zlabels.astype(float)-o)@ww)),gradient_RMS_change_C_per_100km=float(np.sqrt(np.mean((dg[:,sel]-og[:,sel])**2))),label_status='满足' if np.array_equal(o,zlabels) else '不满足'))
            field=grid(delta,idx);local=uniform_filter(field*field,size=(1,5,5),mode=('nearest','nearest','wrap'));local[:,~support]=0;worst=np.unravel_index(np.argmax(local),local.shape);mod=delta!=0;quant=np.quantile(abs(delta),[.95,.99,.999]);loc=dict(**meta,field_RMS_C=float(np.sqrt(np.mean(delta**2))),field_max_C=float(abs(delta).max()),q95_C=float(quant[0]),q99_C=float(quant[1]),q999_C=float(quant[2]),modified_fraction=float(mod.mean()),modified_only_RMS_C=float(np.sqrt(np.mean(delta[mod]**2))) if mod.any() else 0.,worst_5x5_RMS_C=float(np.sqrt(local[worst])),worst_date=str(dates[T[worst[0]]]),worst_lat=float(latgrid[worst[1]]),worst_lon=float(ds[1253]['lon'][worst[2]]),trend_grid_RMS_change_C_per_decade=float(np.sqrt(np.mean(trend_delta**2))),trend_grid_max_change_C_per_decade=float(abs(trend_delta).max()))
            np.savez_compressed(OUT/f'{pid}_maps_indices.npz',front_labels_packed=np.packbits(labels,axis=1),front_frequency=labels.mean(0),trend_delta_C_per_decade=trend_delta,monthly_indices=ca,TNI=ctni,PDO=cpdo,monthly_axis=um,TNI_axis=mid,regional_weekly_delta=dm,source_dates=dates)
            z=dict(config_sha256=a.c.b.sha(a.REG),point=pid,method=p['method'],indices=rows,regional=regions,seasons=seasons,temporal=temps,trend=trends,front=fronts,local=loc);a.dump(record,z)
        allrows+=z['indices'];regionalrows+=z['regional'];seasonrows+=z['seasons'];temporalrows+=z['temporal'];trendrows+=z['trend'];frontrows+=z['front'];localrows.append(z['local']);print(pid,p['method'],'science complete',flush=True)
    for n,rows in [('indices',allrows),('regional',regionalrows),('seasons',seasonrows),('temporal',temporalrows),('trend',trendrows),('front',frontrows),('local',localrows)]:a.csvwrite(OUT/(n+'.csv'),rows)
    a.dump(OUT/'completion.json',dict(status='COMPLETE',points=79,methods=13,config_sha256=a.c.b.sha(a.REG),script_sha256=a.c.b.sha(__file__),outputs={n+'.csv':a.c.b.sha(OUT/(n+'.csv')) for n in ['indices','regional','seasons','temporal','trend','front','local']},limitations=['Front gradient diagnostic adaptation, not Cayula-Cornillon/Belkin original algorithm reproduction.','Long trend sequence watermarked only in 2014-2020, earlier history unchanged.','No new scientifically supported continuous tolerance: differences not blanket pass.']))
if __name__=='__main__':run()
