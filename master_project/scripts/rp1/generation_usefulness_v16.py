"""Join scientific distributions to exactly the v15 holdout native products.

All four methods and all 4712 holdout pairs are retained. Regeneration is data
retrieval checked by hashes, not a new embedding trial or detector calibration.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import time
import detection_audit_v15 as v
import numpy as np
from scipy.stats import wasserstein_distance

g, a = v.g, v.a
OUT = g.ROOT/'results/rp1_generation_usefulness_v16'
CFG = g.ROOT/'configs/rp1/generation_usefulness_v16/protocol.json'
METRICS = ['MHW_days','MHW_starts','MHW_complete_mean_duration_days','MHW_category_max',
    'MHW_cumulative_anomaly_C_days','MHW_censored_event_count','MHW_relevant_event_count',
    'DHW_ge4_days','DHW_ge8_days','DHW_max_C_weeks','DHW_mean_C_weeks',
    'SST_mean_C','SST_std_C','daily_change_RMS_C','residual_lag1_corr','invalid_value_fraction']
DAY_TOLERANCES = [0.,.5,1.,2.,5.,10.,20.,50.]
PEAK_TOLERANCES = [0.,.05,.1,.25,.5,1.,2.,4.]


def source_path(method,site,setting,index):
    return v.OUT/'runs'/method/f'site{site}'/setting/'test'/f'r{index:04d}'/'result.json'


def result_folder(method,site,setting,index):
    return OUT/'runs'/method/f'site{site}'/setting/f'r{index:04d}'


def freeze():
    if CFG.exists():
        raise FileExistsError(CFG)
    v.check_frozen()
    prior=g.read(v.OUT/'delivery_manifest.json')
    mismatches=[name for name,r in prior['files'].items() if g.sha(g.ROOT/name)!=r['sha256']]
    assert not mismatches,mismatches
    g.dump(OUT/'prior_delivery_before_update.json',dict(created_utc=g.base.now(),file_count=prior['file_count'],mismatches=mismatches,manifest_sha256=g.sha(v.OUT/'delivery_manifest.json')))
    selected=[]
    for method in ['MUSE','TableMark','TabWak','TimeWak']:
        for site,setting in v.strata(method):
            for index in range(64 if method=='TableMark' else 300):
                p=source_path(method,site,setting,index);r=g.read(p)
                selected.append(dict(method=method,site=site,setting=setting,index=index,
                    source_result=str(p.relative_to(g.ROOT)),source_result_sha256=g.sha(p),
                    unmarked_array_sha256=r['unmarked_array_sha256'],marked_array_sha256=r['marked_array_sha256']))
    assert len(selected)==4712
    g.dump(OUT/'selection.json',dict(rule='Census of all v15 test pairs;no selection by detection or science',records=selected))
    sources=[Path(__file__),Path(v.__file__),Path(a.__file__),Path(g.science.__file__),
        Path(__file__).with_name('latent_diffusion_v14.py'),Path(__file__).with_name('timewak_adapter_v14.py'),
        v.CFG,v.OUT/'delivery_manifest.json',v.OUT/'detection_intervals.csv',v.OUT/'capabilities.csv',
        OUT/'selection.json',g.core.REF/'original_packed.npy',g.core.REF/'dates.npy',g.core.REF/'coordinates.npz',
        g.core.REF/'extraction.json',g.core.REF/'mhw_climatology.npz',g.core.REF/'dhw_climatology.npz']
    sources += [g.OUT/'data'/f'daily_{y}'/name for y in [2024,2025,2026] for name in ['dates.npy','original.npy']]
    g.dump(CFG,dict(version=16,created_utc=g.base.now(),selection='All4712v15holdout pairs;calibration excluded;all22method/site/settings;detection failures retained.',
        identity='Retrospective science on existing independent-v15 draws,not new independent embeddings. Hashes join scientific results to the SAME detected native arrays.',
        data=dict(dates=[str(a.DATES[0]),str(a.DATES[-1])],year=2025,scored_days=365,preceding_days=84,following_days=31,
            single_site_rows=512,joint_TimeWak_rows=128,sites=a.site_ids(),DHW_sites=[2,3],site_pairs=6512),
        methods='Frozen v14 generative adaptations;v15 thresholds/registry variants unchanged;no fitting or threshold updates.',
        scientific_definitions=dict(MHW='Frozen Hobday-style seasonal90thpercentile,5days,merge gaps<=2days;1982-2011 climatology. Membership/intensity scored only within year. Event starts counted in year;complete durations include entire overlapping event;censoring and undefined durations explicit.',
            DHW='Frozen OISST-adapted MMM;HotSpot>=1C accumulated across84days dividedby7;4/8Cweeks state and annual maximum. Tropical sites2/3 only;not official CoralTemp or observed coral damage.',
            metrics=METRICS,day_normalization='Annual member/state days and cumulative intensity normalized to365days for historical leap years;actual durations unchanged.',
            quality='Annual SST mean/std;365 trailing daily differences (Jan1 usesDec31);lag1 correlation of fixed-climatology anomalies;monthly ensemble means;pre-existing -3..45C broad numeric screen,not scientific acceptance.'),
        comparison='Per-table marked-minus-unmarked means,empirical W1,KS distance,quantiles10/50/90/95;daily membership/state probability curve L1 in days. No shuffled synthetic row RMSE or observed-event identity-preservation claim.',
        requirements=dict(MHW_distribution='W1(annual member days) AND L1(daily membership probability) each<=chosen days tolerance',
            DHW_states='W1(days>=4),W1(days>=8),L1(daily probability>=4),L1(daily probability>=8) all<=chosen days tolerance',
            DHW_peak='W1(annual maximumDHW)<=chosen Cweeks tolerance',day_tolerances=DAY_TOLERANCES,peak_tolerances=PEAK_TOLERANCES,
            origin='Pre-analysis hypothetical research scenarios;not domain-authorized usability limits. Zero is exact empirical-distribution equality,not required faithful baseline reproduction.',
            joint='eligible identity AND positive detection AND no tested negative acceptance AND stated scientific scenario;configuration-level1%falseaccept evidence separately retained. No generator-quality or business acceptance invented.'),
        references=dict(historical_years=list(range(2012,2021)),current_year=2025,
            meaning='Nine actual annual sequences with complete context,after generator training/diagnostic validation;historically used project data,not unseen samples. Real2025 is a separate single realization. Climate drift/autocorrelation prevents interpreting historical differences as pure generator error or operational quality thresholds.'),
        statistics=dict(unit='One generated table per stratum;TimeWak four sites share a table ID and cannot multiply n;TableMark16/15variants share data.',
            bootstrap_repetitions=1000,seed=16041,rule='Paired table-difference bootstrap;TableMark resample4keys within each eligible identity then average identities;pointwise95%descriptive intervals,no simultaneous equivalence certification.',
            no_significance_filter=True,selection_history='v15detection already known;allscience included independent of those outcomes.'),
        retention='Do not duplicate native products. Load retained v15 arrays,otherwise deterministically regenerate and match both native hashes. Store compact per-sequence metrics/daily prevalence and per-table summaries. Case plots selected after analysis,explicitly illustrative.',
        sources=dict(MHW='https://www.marineheatwaves.org/mhw-overview.html',DHW='https://coralreefwatch.noaa.gov/product/5km/methodology.php'),
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in sources}))
    print('FROZEN4712pairs',flush=True)


def check_frozen():
    cfg=g.read(CFG)
    for name,h in cfg['source_sha256'].items():
        assert g.sha(g.ROOT/name)==h,name
    v.check_frozen()
    return cfg


@lru_cache(maxsize=4)
def context(site):
    m=a.model(site);cell=int(m['cell']);cl=np.load(g.core.REF/'mhw_climatology.npz')
    return dict(scale=float(m['scale']),mean=cl['seasonal'][:,cell],threshold=cl['threshold'][:,cell],
        mmm=float(np.load(g.core.REF/'dhw_climatology.npz')['mmm'][cell]),tropical=site in [2,3])


def science(q,site,dates=a.DATES,year=2025,ctx=None):
    """Sequence-level measurements; no pairing of synthetic row identities."""
    c=context(site) if ctx is None else ctx
    q=np.asarray(q);dates=np.asarray(dates,dtype='datetime64[D]')
    assert q.ndim==2 and q.shape[1]==len(dates) and q.dtype==np.int16
    years,months,doy=g.science.calendar(dates);score=years==year;ix=np.flatnonzero(score)
    assert ix[0]>=84 and len(dates)-ix[-1]-1>=31
    n=len(q);x=q.T.astype(float)*c['scale'];normalizer=365/score.sum()
    mu=np.broadcast_to(c['mean'][:,None],(366,n));th=np.broadcast_to(c['threshold'][:,None],(366,n))
    member,category,events=g.science.mhw_events(dates,x,mu,th)
    values=np.full((n,len(METRICS)),np.nan);cols={name:i for i,name in enumerate(METRICS)}
    put=lambda name,z:values.__setitem__((slice(None),cols[name]),z)
    put('MHW_days',member[score].sum(0)*normalizer)
    put('MHW_category_max',category[score].max(0))
    put('MHW_cumulative_anomaly_C_days',(member[score]*(x[score]-c['mean'][doy[score],None])).sum(0)*normalizer)
    starts=np.zeros(n);relevant=np.zeros(n);censored=np.zeros(n);duration=np.zeros(n);complete=np.zeros(n)
    for e in events:
        if e['end']<str(dates[ix[0]]) or e['start']>str(dates[ix[-1]]):
            continue
        j=e['cell'];relevant[j]+=1;starts[j]+=str(dates[ix[0]])<=e['start']<=str(dates[ix[-1]])
        if e['censored']:
            censored[j]+=1
        else:
            duration[j]+=e['duration_days'];complete[j]+=1
    put('MHW_starts',starts)
    put('MHW_relevant_event_count',relevant)
    put('MHW_censored_event_count',censored)
    put('MHW_complete_mean_duration_days',np.divide(duration,complete,out=np.full(n,np.nan),where=complete>0))
    curves=dict(MHW_probability=member[score].mean(1),monthly_SST_C=np.array([x[score&(months==month)].mean() for month in range(1,13)]))
    if c['tropical']:
        _,dhw,_,_=g.science.dhw_metrics(x,np.full(n,c['mmm']));dhw=dhw[score]
        assert np.isfinite(dhw).all()
        for cut in [4,8]:
            put(f'DHW_ge{cut}_days',(dhw>=cut).sum(0)*normalizer)
            curves[f'DHW_ge{cut}_probability']=(dhw>=cut).mean(1)
        put('DHW_max_C_weeks',dhw.max(0));put('DHW_mean_C_weeks',dhw.mean(0))
    annual=x[score]
    put('SST_mean_C',annual.mean(0));put('SST_std_C',annual.std(0))
    change=x[ix]-x[ix-1];put('daily_change_RMS_C',np.sqrt(np.mean(change*change,0)))
    prev=x[ix-1]-c['mean'][doy[ix-1],None];current=annual-c['mean'][doy[ix],None]
    prev-=prev.mean(0);current-=current.mean(0);den=np.sqrt(np.sum(prev*prev,0)*np.sum(current*current,0))
    put('residual_lag1_corr',np.divide(np.sum(prev*current,0),den,out=np.full(n,np.nan),where=den>0))
    invalid=(annual<-3)|(annual>45);put('invalid_value_fraction',invalid.mean(0))
    meta=dict(rows=n,score_days=int(score.sum()),invalid_temperature_values=int(invalid.sum()),
        complete_events=int(complete.sum()),censored_events=int(censored.sum()),relevant_events=int(relevant.sum()),
        undefined_duration_sequences=int(np.sum(complete==0)),DHW_applicable=c['tropical'])
    return values,curves,meta


def describe(x):
    y=np.asarray(x)[np.isfinite(x)]
    if not len(y):
        return dict(n=0,mean=None,q10=None,q50=None,q90=None,q95=None)
    return dict(n=len(y),mean=float(y.mean()),**{f'q{p}':float(np.quantile(y,p/100)) for p in [10,50,90,95]})


def distances(u,m):
    u=np.asarray(u);m=np.asarray(m);u=u[np.isfinite(u)];m=m[np.isfinite(m)]
    if not len(u) or not len(m):
        return dict(mean_change=None,W1=None,KS=None)
    points=np.unique(np.r_[u,m]);us=np.sort(u);ms=np.sort(m)
    return dict(mean_change=float(m.mean()-u.mean()),W1=float(wasserstein_distance(u,m)),
        KS=float(np.max(abs(np.searchsorted(us,points,side='right')/len(us)-np.searchsorted(ms,points,side='right')/len(ms)))))


def compare(uv,mv,uc,mc):
    ds={name:distances(uv[:,j],mv[:,j]) for j,name in enumerate(METRICS)}
    curves={name:float(np.sum(abs(mc[name]-u))) for name,u in uc.items() if name.endswith('probability')}
    curves['monthly_SST_RMS_change_C']=float(np.sqrt(np.mean((mc['monthly_SST_C']-uc['monthly_SST_C'])**2)))
    req=dict(MHW_distribution_days=max(ds['MHW_days']['W1'],curves['MHW_probability']))
    if 'DHW_ge4_probability' in curves:
        req['DHW_states_days']=max(ds['DHW_ge4_days']['W1'],ds['DHW_ge8_days']['W1'],curves['DHW_ge4_probability'],curves['DHW_ge8_probability'])
        req['DHW_peak_C_weeks']=ds['DHW_max_C_weeks']['W1']
    return dict(distribution=ds,curve_changes=curves,required_tolerances=req)


class Loader:
    def __init__(self,method,device):
        self.method=method;self.engine=v.Engine(method,device)

    def get(self,r):
        method,site,setting,index=r['method'],r['site'],r['setting'],r['index']
        p=source_path(method,site,setting,index);native=p.parent/'native.npz'
        if native.exists():
            assert g.sha(native)==r['native_file_sha256']
            with np.load(native) as f:
                u,m=f['unmarked'].copy(),f['marked'].copy()
            mode='read_retained'
        else:
            label=r['random_domain'];key=v.secret(label+'/key');model=self.engine.models[site] if site>=0 else None
            if method=='MUSE':
                k=int(setting[1:]);pool=a.draw(model,512*k,v.rng(label+'/pool')).reshape(512,k,480)
                m,_=a.muse(pool,key,v.rng(label+'/ties'));u=pool[:,0]
            elif method=='TableMark':
                pairs,book=a.template(model,key);initial=a.histogram(model['counts'],512)
                desired=a.marked_histogram(initial,pairs,book[index%16],int(setting[3:]))
                u,_=a.conditional_table(model,initial,v.rng(label+'/conditional'))
                m,_=a.conditional_table(model,desired,v.rng(label+'/conditional'))
            elif method=='TabWak':
                d=self.engine.module;e=self.engine
                u,_=d.generate(site,512,v.rng(label+'/noise'),e.net,e.alpha,e.device)
                m,_=d.generate(site,512,v.rng(label+'/noise'),e.net,e.alpha,e.device,key)
            else:
                e=self.engine;h=int(setting[1:]);noise=v.rng(label+'/noise').standard_normal((128,480,4))
                marked=e.module.marked_noise(128,key,v.rng(label+'/noise'),h)
                u,_=e.time_generate(noise);m,_=e.time_generate(marked)
            mode='regenerated_existing_pair'
        for name,q in [('unmarked',u),('marked',m)]:
            assert q.dtype==np.int16 and g.base.arrhash(q)==r[name+'_array_sha256'],(p,name)
        return u,m,mode


def detection(r):
    if r['method']=='TableMark':
        return dict(original16=dict(eligible=True,positive=r['positive'],negative=r['original_registry_negative_family'],
                    observed_gate=bool(r['positive'] and not r['original_registry_negative_family']),configuration_FPR1pct_supported=False),
            restricted15=dict(eligible=r['restricted_positive_eligible'],positive=r['restricted_positive'],negative=r['restricted_negative_family'],
                    observed_gate=bool(r['restricted_positive_eligible'] and r['restricted_positive'] and not r['restricted_negative_family']),configuration_FPR1pct_supported=False))
    interval=next(x for x in g.core.rows(v.OUT/'detection_intervals.csv') if x['method']==r['method'] and int(x['site'])==r['site'] and x['setting']==r['setting'] and x['version']=='new' and x['metric']=='negative_family')
    positive=r['positive_score']>=r['threshold'];negative=r['negative_family_score']>=r['threshold']
    return dict(standard=dict(eligible=True,positive=positive,negative=negative,observed_gate=bool(positive and not negative),
        configuration_FPR1pct_supported=float(interval['upper95_one_sided'])<.01))


def run(method,device,setting_filter=None):
    check_frozen();loader=Loader(method,device);selection=g.read(OUT/'selection.json')['records'];start=time.monotonic();done=0
    for record in selection:
        if record['method']!=method or (setting_filter and record['setting']!=setting_filter):
            continue
        site,setting,index=record['site'],record['setting'],record['index'];folder=result_folder(method,site,setting,index)
        if (folder/'metrics.json').exists():
            continue
        p=g.ROOT/record['source_result'];assert g.sha(p)==record['source_result_sha256'];r=g.read(p)
        u,m,mode=loader.get(r);payload={};sites={}
        for j in (range(4) if method=='TimeWak' else [site]):
            uq,mq=(u[:,:,j],m[:,:,j]) if method=='TimeWak' else (u,m)
            uv,uc,umeta=science(uq,j);mv,mc,mmeta=science(mq,j)
            sites[str(j)]=dict(unmarked={name:describe(uv[:,k]) for k,name in enumerate(METRICS)},
                marked={name:describe(mv[:,k]) for k,name in enumerate(METRICS)},unmarked_meta=umeta,marked_meta=mmeta,**compare(uv,mv,uc,mc))
            for kind,values,curves in [('unmarked',uv,uc),('marked',mv,mc)]:
                payload[f'site{j}_{kind}']=values
                payload.update({f'site{j}_{kind}_{key}':value for key,value in curves.items()})
        folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'science.npz',**payload)
        result=dict(**record,protocol_sha256=g.sha(CFG),retrieval=mode,buyer=r.get('buyer'),
            detection=detection(r),sites=sites,science_array_sha256=g.sha(folder/'science.npz'),new_embedding=False)
        g.dump(folder/'metrics.json',result);done+=1
        if done%50==0:
            print(method,setting,done,'science pairs',round(time.monotonic()-start,1),'seconds',flush=True)
    print('DONE',method,setting_filter,done,round(time.monotonic()-start,1),'seconds',flush=True)


def references():
    check_frozen();old_dates=np.load(g.core.REF/'dates.npy');old_q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r')
    new_dates=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'dates.npy') for y in [2024,2025,2026]])
    new_q=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'original.npy') for y in [2024,2025,2026]])
    rows=[];payload={}
    for site,cell in enumerate(a.site_ids()):
        for year in list(range(2012,2021))+[2025]:
            d,q=(new_dates,new_q) if year==2025 else (old_dates,old_q)
            start=np.datetime64(f'{year}-01-01')-np.timedelta64(84,'D');end=np.datetime64(f'{year+1}-01-01')+np.timedelta64(31,'D')
            keep=(d>=start)&(d<end);dates=d[keep];raw=np.asarray(q[keep,cell],np.int16)[None]
            assert dates[0]==start and dates[-1]==end-np.timedelta64(1,'D')
            val,curves,meta=science(raw,site,dates,year)
            payload[f'site{site}_y{year}']=val
            payload.update({f'site{site}_y{year}_{key}':value for key,value in curves.items()})
            rows.append(dict(site=site,year=year,cell=cell,raw_array_sha256=g.base.arrhash(raw),meta=meta,
                metrics={name:None if not np.isfinite(val[0,k]) else float(val[0,k]) for k,name in enumerate(METRICS)}))
    np.savez_compressed(OUT/'references.npz',**payload)
    g.dump(OUT/'references.json',dict(rows=rows,source_protocol_sha256=g.sha(CFG),array_file_sha256=g.sha(OUT/'references.npz'),interpretation='descriptive real annual records;not iid truth distribution or acceptance boundary'))
    print('REFERENCES',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run','references']);p.add_argument('--method');p.add_argument('--device',default='cuda:1');p.add_argument('--setting')
    args=p.parse_args()
    if args.stage=='freeze':freeze()
    elif args.stage=='references':references()
    else:run(args.method,args.device,args.setting)
