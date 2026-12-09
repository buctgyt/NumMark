"""Independent unmarked controls for all frozen v15/v16 validation artifacts."""
import argparse
from pathlib import Path
import tempfile
import time
import hashlib
import generation_usefulness_v16 as s
import numpy as np
g,a,v=s.g,s.a,s.v
OUT=g.ROOT/'results/rp1_generation_controls_v17'
CFG=g.ROOT/'configs/rp1/generation_controls_v17/protocol.json'
SUB_METRICS=['MHW_days','DHW_ge4_days','DHW_ge8_days','DHW_max_C_weeks']
RELATIONS=['UM_shared','UU_independent','MU_independent']


def domain(record):
    return f"RP1-v17/unmarked-control/{record['method']}/site{record['site']}/{record['setting']}/test/{record['index']}"


def rng(label):
    return v.rng('CONTROL-V17/'+label)


def folder(r):
    return OUT/'runs'/r['method']/f"site{r['site']}"/r['setting']/f"r{r['index']:04d}"


def freeze():
    assert not CFG.exists()
    s.check_frozen()
    prior=g.read(s.OUT/'delivery_manifest.json')
    changes=g.read(g.ROOT/'reports/system_design_20261020/change_record.json')['updated_navigation']
    nav=['README.md','docs/README.md','results/README.md','docs/Project_Architecture.md',
        'docs/RP1_Research_Overview.md','docs/RP1_Experimental_Results_Overview.md',
        'docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md','configs/project_layout.json','configs/rp1/rp1_current_baseline_scope.json']
    mismatches=[]
    for name,entry in prior['files'].items():
        actual=g.sha(g.ROOT/name)
        if actual!=entry['sha256']:
            assert name in nav,name
            mismatches.append(dict(path=name,current_sha256=actual,previous_sha256=entry['sha256'],
                matches_system_design_snapshot=name in changes and actual==changes[name]['after_sha256']))
    import shutil
    for name in nav:
        dest=OUT/'navigation_before'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(g.ROOT/name,dest)
    g.dump(OUT/'prior_integrity.json',dict(prior_files=prior['file_count'],preexisting_navigation_changes=mismatches,
        navigation_before_sha256={name:g.sha(g.ROOT/name) for name in nav},
        unchanged_scientific_assets=True,created_utc=g.base.now()))
    selected=g.read(s.OUT/'selection.json')['records']
    selection=[]
    for r in selected:
        p=s.result_folder(r['method'],r['site'],r['setting'],r['index'])/'metrics.json'
        record=dict(r,v16_result=str(p.relative_to(g.ROOT)),v16_result_sha256=g.sha(p),
            v16_science_sha256=g.sha(p.parent/'science.npz'),new_random_domain=domain(r))
        selection.append(record)
    assert len(selection)==4712
    g.dump(OUT/'selection.json',dict(rule='All v16 pairs, including every detection failure;no outcome filtering',records=selection))
    sources=[Path(__file__),Path(s.__file__),s.CFG,s.OUT/'delivery_manifest.json',OUT/'selection.json',
        g.ROOT/'reports/system_design_20261020/change_record.json']
    sources += [g.ROOT/'results/rp1_boundary_validation_v14'/n for n in [
        'main23_boundaries.csv','all_trials.csv','purpose_comparison.csv','reconstruction_all.csv','repeat_summary.csv',
        'controls_comparison.csv','mechanism_point_cases.csv','literature_progress.csv','new_reconstruction_tolerance.csv']]
    sources += [g.ROOT/'configs/rp1/grouped_budget_v13/protocol.json',
        v.OUT/'capabilities.csv',s.OUT/'use_comparison.csv',s.OUT/'quality_context.csv']
    assert all(p.exists() for p in sources)
    g.dump(CFG,dict(version=17,created_utc=g.base.now(),scope='New independent UNMARKED draws only;existing U/M/detection immutable;no training or new marked embedding.',
        design=dict(triplet='Existing paired U,M and new independently sampled unmarked C;U-C and M-C share the same independent reference C.',
            counts=4712,by_method={'MUSE':2400,'TableMark':512,'TabWak':1200,'TimeWak':600},
            conditional_models='Fixed v14 models;single neural training seed;original480days/2025score/nativeint16.',
            TableMark='C uses the SAME fixed unmarked cluster histogram and independent conditional RNG;not free-mixture C. Identity0 retained;15-ID restriction is a subset,not new experiment.',
            comparisons=RELATIONS,
            primary='Per-table difference D(M,C)-D(U,C) for frozen MHW/DHW required tolerances. Distances use identical sample sizes and independent couplings to C. Also keep original shared-randomness D(U,M).',
            warning='Not D(U,M)-D(U,C) as a causal correction;negative excess does not imply scientific benefit or equivalence. C does not create additional M-U signed-mean evidence.'),
        metrics=s.METRICS,science_protocol=str(s.CFG.relative_to(g.ROOT)),
        sample_size=dict(full_rows={'MUSE':512,'TableMark':512,'TabWak':512,'TimeWak':128},
            fractions=[1.,.25],rule='Native-table full metrics plus nested random quarter-row subsets of sequence-level annual metrics. Same row indices for U/M;independent indices for C;TimeWak same indices across sites.',
            metrics=SUB_METRICS,limits='Subtable sensitivity,not new generation at smaller n or new detector validation;TableMark subsets do not preserve full-table fixed histogram. No subset daily-prevalence claims.'),
        statistics=dict(repetition='One triplet per v15 primary table;TimeWak sites and TableMark registry variants not extra independent trials.',
            bootstrap=1000,seed=17041,method='Paired triplet bootstrap,TableMark stratified within identity (4 tables each);pointwise descriptive95%,no equivalence or simultaneous guarantee.',
            primary_outputs='Means,median/q95 distances,paired excess mean and interval;all strata retained;no significance filtering or threshold retuning.',
            sample_size_justification='Full census of available frozen holdout,one fresh C per pair balances three comparisons and avoids outcome selection;precision reported not preclaimed.'),
        tolerances=dict(days=s.DAY_TOLERANCES,peak=s.PEAK_TOLERANCES,identity='Existing hypothetical research scenarios;natural variation is not an authorized scientific tolerance.'),
        retention='Hash-readback all new C;retain first/last per original stratum44 native arrays,all compact science arrays and per-triplet stats;other C regenerate by frozen RNG/model.',
        literature_scope='No new source or cross-domain claim;all definitions/imported conclusions retain cited original protocols.',
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in sources}))
    print('FROZEN',len(selection),'triplets',flush=True)


def check():
    cfg=g.read(CFG)
    for name,h in cfg['source_sha256'].items():assert g.sha(g.ROOT/name)==h,name
    s.check_frozen()
    return cfg


class Control:
    def __init__(self,method,device):
        self.method=method;self.engine=v.Engine(method,device)

    def generate(self,record):
        r=rng(record['new_random_domain']+'/independent-unmarked');site=record['site'];e=self.engine
        if self.method=='MUSE':
            q=a.draw(e.models[site],512,r)
        elif self.method=='TableMark':
            m=e.models[site];q,_=a.conditional_table(m,a.histogram(m['counts'],512),r)
        elif self.method=='TabWak':
            q,_=e.module.generate(site,512,r,e.net,e.alpha,e.device)
        else:
            q,_=e.time_generate(r.standard_normal((128,480,4)))
        assert q.dtype==np.int16
        return q


def readback(q,dest,retain):
    (OUT/'tmp').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT/'tmp',prefix='native-') as temp:
        p=Path(temp)/'control.npy';np.save(p,q);read=np.load(p)
        np.testing.assert_array_equal(read,q)
    if retain:np.savez_compressed(dest/'native_control.npz',control=read)
    return read


def extract(stored,site,kind):
    prefix=f'site{site}_{kind}_'
    return stored[f'site{site}_{kind}'],{k[len(prefix):]:stored[k] for k in stored.files if k.startswith(prefix)}


def subcomparisons(uv,mv,cv,iu,ic,site):
    output={}
    for label,n in [('full',len(uv)),('quarter',len(iu))]:
        u,m,c=(uv,mv,cv) if label=='full' else (uv[iu],mv[iu],cv[ic])
        output[label]=dict(rows=n,metrics={})
        for metric in SUB_METRICS:
            if metric.startswith('DHW') and site not in [2,3]:continue
            j=s.METRICS.index(metric)
            output[label]['metrics'][metric]={rel:s.distances(left[:,j],right[:,j]) for rel,left,right in [
                ('UM_shared',u,m),('UU_independent',u,c),('MU_independent',c,m)]}
    return output


def evaluate(record,cq):
    oldpath=g.ROOT/record['v16_result'];old=g.read(oldpath)
    assert g.sha(oldpath)==record['v16_result_sha256']
    assert g.sha(oldpath.parent/'science.npz')==record['v16_science_sha256']
    n=cq.shape[0];iu=rng(record['new_random_domain']+'/subset/UM').choice(n,n//4,replace=False)
    ic=rng(record['new_random_domain']+'/subset/C').choice(n,n//4,replace=False)
    payload={};sites={}
    with np.load(oldpath.parent/'science.npz') as stored:
        for site in (range(4) if record['method']=='TimeWak' else [record['site']]):
            raw=cq[:,:,site] if cq.ndim==3 else cq
            cv,cc,meta=s.science(raw,site)
            uv,uc=extract(stored,site,'unmarked');mv,mc=extract(stored,site,'marked')
            assert len(uv)==len(cv)
            uu=s.compare(uv,cv,uc,cc);mu=s.compare(cv,mv,cc,mc)
            sites[str(site)]=dict(control={name:s.describe(cv[:,j]) for j,name in enumerate(s.METRICS)},
                control_meta=meta,UU_independent=uu,MU_independent=mu,
                subsets=subcomparisons(uv,mv,cv,iu,ic,site))
            payload[f'site{site}_control']=cv
            payload.update({f'site{site}_control_{name}':x for name,x in cc.items()})
    return dict(**record,protocol_sha256=g.sha(CFG),detection=old['detection'],buyer=old['buyer'],
        control_array_sha256=g.base.arrhash(cq),subset_UM_indices=iu.tolist(),subset_C_indices=ic.tolist(),
        sites=sites,new_marked_embedding=False),payload


def run(method,device):
    check();generator=Control(method,device);start=time.monotonic();done=0
    records=g.read(OUT/'selection.json')['records']
    for r in records:
        if r['method']!=method:continue
        dest=folder(r)
        if (dest/'metrics.json').exists():continue
        dest.mkdir(parents=True,exist_ok=True)
        q=generator.generate(r);retained=r['index'] in [0,63 if method=='TableMark' else 299]
        q=readback(q,dest,retained)
        result,payload=evaluate(r,q)
        np.savez_compressed(dest/'science.npz',**payload)
        result.update(science_file_sha256=g.sha(dest/'science.npz'),native_retained=retained,
            native_file_sha256=g.sha(dest/'native_control.npz') if retained else None)
        g.dump(dest/'metrics.json',result);done+=1
        if done%50==0:print(method,done,'controls',round(time.monotonic()-start,1),'seconds',flush=True)
    print('DONE',method,done,round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);p.add_argument('--method');p.add_argument('--device',default='cuda:1')
    args=p.parse_args()
    if args.stage=='freeze':freeze()
    else:run(args.method,args.device)
